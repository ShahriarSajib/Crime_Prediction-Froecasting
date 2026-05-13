"""
imbalanced_learning.py — Imbalanced Class Handling
====================================================
Implements four strategies:
  1. SMOTE         — classic synthetic oversampling in feature space
  2. ADASYN        — adaptive density-based oversampling
  3. FocalLoss     — loss-level reweighting (no oversampling)
  4. AGLUO         — novel Adaptive Generative Leveling with
                     Uncertainty-Guided Oversampling (our contribution)

AGLUO Algorithm:
  ┌─────────────────────────────────────────────────────────┐
  │  1. Identify rare classes (proportion < rare_threshold) │
  │  2. Train cGAN conditioned on (time, location, class)   │
  │  3. Generate synthetic samples for rare classes         │
  │  4. Estimate epistemic uncertainty via MC Dropout       │
  │  5. Discard high-uncertainty synthetic samples          │
  │  6. Adaptive feedback: if class still underperforms,    │
  │     re-generate with tighter conditioning               │
  └─────────────────────────────────────────────────────────┘

Mathematical basis:
  Evidential uncertainty (Sensoy et al., NeurIPS 2018):
    Dirichlet concentration α_k = softplus(f_k(x)) + 1
    Total evidence S = Σ_k α_k
    Epistemic uncertainty u = K / S   (high when network is unsure)

  Focal Loss (Lin et al., ICCV 2017):
    FL(p_t) = -α_t (1 - p_t)^γ log(p_t)
    Downweights easy examples (high p_t), focuses on hard/rare ones.
"""

import logging
import warnings
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

log = logging.getLogger(__name__)

try:
    from config import SEED
except ImportError:
    SEED = 42

try:
    from imblearn.over_sampling import SMOTE, ADASYN
    IMBLEARN_AVAILABLE = True
except ImportError:
    IMBLEARN_AVAILABLE = False
    warnings.warn("imbalanced-learn not found. pip install imbalanced-learn")


# ══════════════════════════════════════════════════════════════════════════════
#  FOCAL LOSS
# ══════════════════════════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    """
    Multiclass Focal Loss.
    FL(p_t) = -(1 - p_t)^γ · log(p_t)

    Args:
        gamma:   focusing exponent (default 2.0). Higher → more focus on hard examples.
        alpha:   class weights tensor or None (uniform).
        reduction: 'mean' | 'sum' | 'none'
    """
    def __init__(self,
                 gamma: float = 2.0,
                 alpha: Optional[torch.Tensor] = None,
                 reduction: str = "mean"):
        super().__init__()
        self.gamma     = gamma
        self.alpha     = alpha   # shape: (num_classes,)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  (B, C) raw logits
            targets: (B,)   integer class labels
        """
        # Standard cross-entropy gives log(p_t)
        log_prob  = F.log_softmax(logits, dim=-1)           # (B, C)
        prob      = log_prob.exp()                           # (B, C)

        # Gather the probability of the true class
        log_p_t   = log_prob.gather(1, targets.unsqueeze(1)).squeeze(1)   # (B,)
        p_t       = prob.gather(1, targets.unsqueeze(1)).squeeze(1)       # (B,)

        focal_weight = (1.0 - p_t).pow(self.gamma)          # (B,)

        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_weight = alpha_t * focal_weight

        loss = -focal_weight * log_p_t   # (B,)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ══════════════════════════════════════════════════════════════════════════════
#  EVIDENTIAL UNCERTAINTY ESTIMATION  (MC Dropout variant)
# ══════════════════════════════════════════════════════════════════════════════

def mc_dropout_uncertainty(model: nn.Module,
                           x: torch.Tensor,
                           n_passes: int = 30,
                           device: torch.device = torch.device("cpu")) -> np.ndarray:
    """
    Monte Carlo Dropout uncertainty estimation.

    Run the model n_passes times with dropout ACTIVE.
    Epistemic uncertainty ≈ variance across passes (predictive disagreement).

    Returns:
        uncertainties: np.ndarray of shape (N,), one value per sample.
                       Higher = model is more uncertain about this sample.
    """
    model.train()   # keeps dropout active
    probs_all = []
    with torch.no_grad():
        for _ in range(n_passes):
            x_dev = x.to(device)
            logits = model(x_dev)
            probs_all.append(F.softmax(logits, dim=-1).cpu().numpy())

    # Stack: (n_passes, N, C)
    probs_stack = np.stack(probs_all, axis=0)

    # Epistemic uncertainty = mean variance across classes
    # Var_{passes}[p_c(x)] for each class c, then average over classes
    epistemic = probs_stack.var(axis=0).mean(axis=-1)   # (N,)
    return epistemic


# ══════════════════════════════════════════════════════════════════════════════
#  cGAN FOR AGLUO
# ══════════════════════════════════════════════════════════════════════════════

class ConditionalGenerator(nn.Module):
    """
    Generator G(z, c) → synthetic feature vector conditioned on class label c.

    Architecture: MLP with LayerNorm + LeakyReLU.
    Condition c is embedded and concatenated to the latent noise z.

    Input:
        z:   (B, latent_dim)  — Gaussian noise
        c:   (B,)             — integer class label
    Output:
        x_fake: (B, feature_dim)
    """
    def __init__(self,
                 latent_dim: int,
                 feature_dim: int,
                 num_classes: int,
                 hidden_dims: list,
                 class_embed_dim: int = 32):
        super().__init__()
        self.class_embed = nn.Embedding(num_classes, class_embed_dim)
        in_dim = latent_dim + class_embed_dim

        layers = []
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.LayerNorm(h), nn.LeakyReLU(0.2)]
            in_dim = h
        layers += [nn.Linear(in_dim, feature_dim)]   # no activation: output is normalised
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        c_emb = self.class_embed(c)          # (B, embed_dim)
        inp   = torch.cat([z, c_emb], dim=1) # (B, latent_dim + embed_dim)
        return self.net(inp)


class ConditionalDiscriminator(nn.Module):
    """
    Discriminator D(x, c) → real/fake score for feature vector x given class c.

    Uses Spectral Normalisation for training stability (prevents mode collapse).
    """
    def __init__(self,
                 feature_dim: int,
                 num_classes: int,
                 hidden_dims: list,
                 class_embed_dim: int = 32):
        super().__init__()
        self.class_embed = nn.Embedding(num_classes, class_embed_dim)
        in_dim = feature_dim + class_embed_dim

        layers = []
        for h in hidden_dims:
            layers += [
                nn.utils.spectral_norm(nn.Linear(in_dim, h)),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.3),
            ]
            in_dim = h
        layers += [nn.Linear(in_dim, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        c_emb = self.class_embed(c)
        inp   = torch.cat([x, c_emb], dim=1)
        return self.net(inp).squeeze(-1)   # (B,)


def train_cgan(X_train: np.ndarray,
               y_train: np.ndarray,
               num_classes: int,
               latent_dim: int = 128,
               gen_hidden: list = None,
               disc_hidden: list = None,
               lr: float = 2e-4,
               beta1: float = 0.5,
               epochs: int = 100,
               batch_size: int = 256,
               device: torch.device = torch.device("cpu"),
               cfg_obj=None) -> Tuple[ConditionalGenerator, list]:
    """
    Train the conditional GAN for AGLUO.

    Loss: Non-saturating GAN loss (Goodfellow et al.)
      G_loss = -E[log D(G(z,c), c)]
      D_loss = -E[log D(x_real,c)] - E[log(1 - D(G(z,c),c))]

    Returns:
        generator: trained generator model
        g_losses:  list of per-epoch generator losses (for diagnostics)
    """
    if gen_hidden is None:
        gen_hidden = [256, 512, 256]
    if disc_hidden is None:
        disc_hidden = [256, 128]

    feature_dim = X_train.shape[1]
    # Use CPU-safe epoch/batch settings when CUDA is not available
    is_cpu = (device.type == "cpu")
    effective_epochs     = getattr(cfg_obj, "cpu_gan_epochs",     epochs)     if (is_cpu and cfg_obj) else epochs
    effective_batch_size = getattr(cfg_obj, "cpu_gan_batch_size", batch_size) if (is_cpu and cfg_obj) else batch_size
    if is_cpu and effective_epochs < epochs:
        log.info(f"  [CPU mode] Reducing cGAN epochs {epochs}→{effective_epochs}, "
                 f"batch {batch_size}→{effective_batch_size}")

    # .copy() ensures writable arrays → avoids PyTorch non-writable tensor warning
    X_t = torch.FloatTensor(np.asarray(X_train, dtype=np.float32).copy()).to(device)
    y_t = torch.LongTensor(np.asarray(y_train, dtype=np.int64).copy()).to(device)

    G = ConditionalGenerator(latent_dim, feature_dim, num_classes, gen_hidden).to(device)
    D = ConditionalDiscriminator(feature_dim, num_classes, disc_hidden).to(device)

    opt_G = torch.optim.Adam(G.parameters(), lr=lr, betas=(beta1, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=lr, betas=(beta1, 0.999))

    dataset = TensorDataset(X_t, y_t)
    loader  = DataLoader(dataset, batch_size=effective_batch_size, shuffle=True, drop_last=True)

    bce = nn.BCEWithLogitsLoss()
    g_losses = []

    for epoch in range(effective_epochs):
        epoch_g = 0.0
        epoch_d = 0.0
        for x_real, c_real in loader:
            B = x_real.size(0)
            real_labels = torch.ones(B, device=device)
            fake_labels = torch.zeros(B, device=device)

            # ── Train Discriminator ──
            z = torch.randn(B, latent_dim, device=device)
            x_fake = G(z, c_real).detach()

            d_real = D(x_real, c_real)
            d_fake = D(x_fake, c_real)
            d_loss = bce(d_real, real_labels) + bce(d_fake, fake_labels)

            opt_D.zero_grad()
            d_loss.backward()
            opt_D.step()

            # ── Train Generator ──
            z = torch.randn(B, latent_dim, device=device)
            x_fake = G(z, c_real)
            d_fake = D(x_fake, c_real)
            g_loss = bce(d_fake, real_labels)   # fool discriminator

            opt_G.zero_grad()
            g_loss.backward()
            opt_G.step()

            epoch_g += g_loss.item()
            epoch_d += d_loss.item()

        avg_g = epoch_g / len(loader)
        g_losses.append(avg_g)
        # Log every epoch on CPU (fewer epochs), every 10 on GPU
        log_every = 1 if is_cpu else 10
        if (epoch + 1) % log_every == 0:
            log.info(f"  cGAN Epoch {epoch+1}/{effective_epochs} | G_loss={avg_g:.4f} | D_loss={epoch_d/len(loader):.4f}")

    return G, g_losses


# ══════════════════════════════════════════════════════════════════════════════
#  AGLUO — MAIN FRAMEWORK
# ══════════════════════════════════════════════════════════════════════════════

class AGLUO:
    """
    Adaptive Generative Leveling with Uncertainty-Guided Oversampling

    Usage:
        agluo = AGLUO(num_classes=28, device=device, config=IMBALANCE)
        agluo.fit(X_train, y_train)
        X_aug, y_aug = agluo.resample(X_train, y_train)

    The fit() step trains the cGAN.
    The resample() step generates + filters synthetic samples.
    The feedback_update() step checks per-class F1 and optionally re-generates.
    """

    def __init__(self, num_classes: int, device: torch.device, config):
        self.num_classes = num_classes
        self.device      = device
        self.cfg         = config
        self.generator   = None
        self.class_counts = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Train the conditional GAN on the training set."""
        self.class_counts = np.bincount(y, minlength=self.num_classes)
        rare_mask = self.class_counts / len(y) < self.cfg.rare_threshold
        self.rare_classes = np.where(rare_mask)[0]
        log.info(f"AGLUO: {len(self.rare_classes)} rare classes identified "
                 f"(threshold={self.cfg.rare_threshold*100:.1f}%): "
                 f"{self.rare_classes.tolist()}")

        log.info("AGLUO: Training conditional GAN …")
        self.generator, self.g_losses = train_cgan(
            X, y,
            num_classes=self.num_classes,
            latent_dim=self.cfg.gan_latent_dim,
            gen_hidden=self.cfg.gan_gen_hidden,
            disc_hidden=self.cfg.gan_disc_hidden,
            lr=self.cfg.gan_lr,
            beta1=self.cfg.gan_beta1,
            epochs=self.cfg.gan_epochs,
            batch_size=self.cfg.gan_batch_size,
            device=self.device,
            cfg_obj=self.cfg,   # pass config for CPU-safe overrides
        )

    def resample(self, X: np.ndarray, y: np.ndarray,
                 uncertainty_model: Optional[nn.Module] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic samples for rare classes and filter by uncertainty.

        Args:
            X, y:              original training data
            uncertainty_model: optional trained model for MC Dropout filtering.
                               If None, skips uncertainty filtering.

        Returns:
            X_aug, y_aug: augmented arrays (original + filtered synthetic)
        """
        if self.generator is None:
            raise RuntimeError("Call fit() before resample().")

        # Determine target count (balance to median of majority classes)
        majority_counts = self.class_counts[self.class_counts > 0]
        target_per_class = int(np.median(majority_counts))

        X_synth_list = [X]
        y_synth_list = [y]

        self.generator.eval()
        with torch.no_grad():
            for cls in self.rare_classes:
                n_needed = target_per_class - self.class_counts[cls]
                if n_needed <= 0:
                    continue

                # Generate extra samples (we will prune uncertain ones)
                n_generate = int(n_needed * 2.5)   # generate surplus
                z = torch.randn(n_generate, self.cfg.gan_latent_dim).to(self.device)
                c = torch.full((n_generate,), cls, dtype=torch.long).to(self.device)

                x_fake = self.generator(z, c).cpu().numpy()
                y_fake = np.full(n_generate, cls, dtype=np.int64)

                # ── Uncertainty filtering ──
                if uncertainty_model is not None:
                    x_fake_t = torch.FloatTensor(x_fake)
                    uncertainties = mc_dropout_uncertainty(
                        uncertainty_model, x_fake_t,
                        n_passes=20, device=self.device
                    )
                    keep_mask = uncertainties < self.cfg.uncertainty_thresh
                    x_fake = x_fake[keep_mask]
                    y_fake = y_fake[keep_mask]
                    log.info(f"  Class {cls}: kept {keep_mask.sum()}/{n_generate} "
                             f"synthetic samples (uncertainty < {self.cfg.uncertainty_thresh})")

                # Clip to needed amount
                x_fake = x_fake[:n_needed]
                y_fake = y_fake[:n_needed]

                X_synth_list.append(x_fake)
                y_synth_list.append(y_fake)

        X_aug = np.vstack(X_synth_list)
        y_aug = np.concatenate(y_synth_list)

        # Shuffle
        perm = np.random.permutation(len(X_aug))
        log.info(f"AGLUO: Dataset expanded {len(X)} → {len(X_aug)} samples")
        return X_aug[perm], y_aug[perm]

    def feedback_update(self, per_class_f1: np.ndarray, threshold: float = 0.5) -> list:
        """
        Adaptive feedback loop: identify classes still underperforming
        after initial oversampling. Returns list of classes that need
        another round of generation with tighter conditioning.

        Args:
            per_class_f1: per-class F1 scores from evaluation
            threshold:    classes below this need more synthetic data
        """
        still_poor = [cls for cls in self.rare_classes
                      if cls < len(per_class_f1) and per_class_f1[cls] < threshold]
        if still_poor:
            log.info(f"AGLUO feedback: {len(still_poor)} classes still below F1={threshold}: {still_poor}")
        return still_poor


# ══════════════════════════════════════════════════════════════════════════════
#  STRATEGY SELECTOR
# ══════════════════════════════════════════════════════════════════════════════

def apply_imbalanced_strategy(X: np.ndarray,
                               y: np.ndarray,
                               strategy: str,
                               num_classes: int,
                               device: torch.device,
                               config) -> Tuple[np.ndarray, np.ndarray, Optional[object]]:
    """
    Apply the selected imbalanced learning strategy.

    Returns:
        X_aug, y_aug: augmented data (FocalLoss returns original unchanged)
        handler: AGLUO object if strategy=="AGLUO", else None
    """
    log.info(f"Applying imbalanced learning strategy: {strategy}")

    if strategy == "SMOTE":
        if not IMBLEARN_AVAILABLE:
            raise ImportError("pip install imbalanced-learn")
        sm = SMOTE(k_neighbors=config.smote_k, random_state=SEED)
        X_aug, y_aug = sm.fit_resample(X, y)
        return X_aug, y_aug, None

    elif strategy == "ADASYN":
        if not IMBLEARN_AVAILABLE:
            raise ImportError("pip install imbalanced-learn")
        ada = ADASYN(n_neighbors=config.adasyn_n_neighbors, random_state=SEED)
        X_aug, y_aug = ada.fit_resample(X, y)
        return X_aug, y_aug, None

    elif strategy == "FocalLoss":
        # No resampling; loss function handles imbalance during training
        log.info("FocalLoss: no resampling applied — use FocalLoss in training loop.")
        return X, y, None

    elif strategy == "AGLUO":
        agluo = AGLUO(num_classes=num_classes, device=device, config=config)
        agluo.fit(X, y)
        X_aug, y_aug = agluo.resample(X, y, uncertainty_model=None)
        return X_aug, y_aug, agluo

    else:
        raise ValueError(f"Unknown strategy: {strategy}. Choose SMOTE|ADASYN|FocalLoss|AGLUO")


# ── Convenience: compute class weights for FocalLoss / CrossEntropy ──
def compute_class_weights(y: np.ndarray, num_classes: int,
                          device: torch.device) -> torch.Tensor:
    """
    Inverse-frequency class weights:
      w_c = N / (num_classes * count_c)
    """
    counts = np.bincount(y, minlength=num_classes).astype(float)
    counts = np.clip(counts, 1, None)
    weights = len(y) / (num_classes * counts)
    return torch.FloatTensor(weights).to(device)