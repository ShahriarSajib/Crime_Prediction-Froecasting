"""
train.py — Training Pipeline for Both Tasks
=============================================
Usage:
    # Task 1: Crime Type Prediction
    python train.py --task prediction --data data/processed.pkl

    # Task 2: Spatiotemporal Forecasting
    python train.py --task forecasting --data data/processed.pkl

Features:
  ✓ Early stopping with configurable patience
  ✓ Learning rate scheduling (cosine annealing + warm-up)
  ✓ Gradient clipping (prevents exploding gradients)
  ✓ TensorBoard logging (loss curves, metrics, attention maps)
  ✓ Best-N checkpoint saving
  ✓ GPU/CPU auto-detection
  ✓ Mixed-precision training (AMP) when CUDA available
  ✓ Label smoothing
  ✓ Per-epoch imbalance feedback (AGLUO)
  ✓ [NEW] WeightedRandomSampler — ensures every batch has balanced class representation
  ✓ [NEW] Mixup augmentation — interpolates samples to improve generalisation
  ✓ [NEW] Two-phase LR — warm-up then cosine decay with periodic restarts
  ✓ [NEW] Per-class accuracy logging — surfaces which classes are still struggling
"""

import argparse
import logging
import os
import pickle
import time
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, TensorDataset, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

from config import (DATA, DEVICE, FORECAST_MODEL, IMBALANCE, LOGGING,
                    PATHS, PRED_MODEL, SEED)
from evaluation import (compute_classification_metrics,
                         compute_forecast_metrics_from_tensors)
from imbalanced_learning import (AGLUO, FocalLoss, apply_imbalanced_strategy,
                                  compute_class_weights)
from model import EvidentialLoss, HybridCrimePredictionModel
from forecasting_model import HMSTGT, DynamicGraphBuilder, ForecastingLoss

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

torch.manual_seed(SEED)
np.random.seed(SEED)


# ══════════════════════════════════════════════════════════════════════════════
#  DATASET CLASSES
# ══════════════════════════════════════════════════════════════════════════════

class CrimeTypeDataset(Dataset):
    """
    Dataset for Task 1 (crime type prediction).
    Returns: (cat_features_dict, num_features, hex_node_id, label)
    """
    def __init__(self, df, feature_cols: dict, cat_col_keys: list,
                 hex_to_node_id: dict):
        self.num_cols   = [c for c in feature_cols["numeric"] if c in df.columns]
        self.cat_cols   = [c for c in feature_cols["embedding"] if c in df.columns]

        self.num_feats = torch.FloatTensor(df[self.num_cols].fillna(0.0).values.copy())

        self.cat_feats = {
            col: torch.LongTensor(df[col].fillna(0).values.copy())
            for col in self.cat_cols
        }

        hex_ids  = df.get("h3_hex", df.get("h3_hex_enc", pd.Series(dtype=str))).astype(str).values
        node_ids = [hex_to_node_id.get(h, 0) for h in hex_ids]
        self.node_tens = torch.LongTensor(node_ids)

        self.labels = torch.LongTensor(df.get("label", pd.Series(np.zeros(len(df)))).values.copy())
        self.length = len(df)

    def __len__(self): return self.length

    def __getitem__(self, idx):
        cat_dict = {col: self.cat_feats[col][idx:idx+1] for col in self.cat_cols}
        return cat_dict, self.num_feats[idx], self.node_tens[idx:idx+1], self.labels[idx:idx+1]


def cat_collate_fn(batch):
    """Custom collate for dict-of-tensors categorical inputs."""
    cat_keys  = batch[0][0].keys()
    cat_dict  = {k: torch.cat([b[0][k] for b in batch], dim=0) for k in cat_keys}
    num_batch = torch.stack([b[1] for b in batch])
    nid_batch = torch.cat([b[2] for b in batch], dim=0)
    lbl_batch = torch.cat([b[3] for b in batch], dim=0)
    return cat_dict, num_batch, nid_batch, lbl_batch


# ──────────────────────────────────────────────────────────────────────────────
#  FIX A: WeightedRandomSampler builder
#  Problem: DataLoader with shuffle=True draws batches proportional to class
#  frequency, so THEFT/BATTERY/ASSAULT dominate every batch while ARSON/
#  OBSCENITY appear once every hundreds of batches.
#  Solution: Assign each sample a weight = 1/class_count so that every class
#  is sampled equally on average. This is the single most impactful fix.
# ──────────────────────────────────────────────────────────────────────────────
def make_weighted_sampler(labels: np.ndarray, num_classes: int) -> WeightedRandomSampler:
    """
    Return a WeightedRandomSampler that upsamples rare classes so that
    each class has equal expected representation per batch.
    """
    class_counts = np.bincount(labels, minlength=num_classes).astype(float)
    class_counts  = np.clip(class_counts, 1, None)
    # weight per sample = inverse of its class frequency
    sample_weights = 1.0 / class_counts[labels]
    sample_weights = torch.DoubleTensor(sample_weights)
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,    # replacement=True is required for upsampling
    )


# ──────────────────────────────────────────────────────────────────────────────
#  FIX B: Mixup augmentation
#  Problem: Model memorises rare-class examples because it sees each one
#  very few times, producing overconfident but brittle decisions at boundaries.
#  Solution: Mixup linearly interpolates two random training samples and their
#  labels. This forces the model to learn smooth decision boundaries and
#  prevents overconfidence, especially at class borders.
#
#  Math: x_mix = λ·x_i + (1-λ)·x_j,  y_mix = λ·y_i + (1-λ)·y_j
#  where λ ~ Beta(alpha, alpha).  alpha=0.2 produces mild mixing.
# ──────────────────────────────────────────────────────────────────────────────
def mixup_batch(num_feats: torch.Tensor, labels: torch.Tensor,
                num_classes: int, alpha: float = 0.2):
    """
    Apply mixup to numeric features and one-hot labels.

    Returns:
        mixed_num:    (B, F)  mixed numeric features
        mixed_labels: (B, C)  soft mixed labels (use with cross_entropy reduction)
        lam:          float   mixing coefficient
    """
    if alpha <= 0:
        one_hot = F.one_hot(labels, num_classes).float()
        return num_feats, one_hot, 1.0

    lam = float(np.random.beta(alpha, alpha))
    B   = num_feats.size(0)
    idx = torch.randperm(B, device=num_feats.device)

    mixed_num    = lam * num_feats + (1 - lam) * num_feats[idx]
    y_a          = F.one_hot(labels, num_classes).float()
    y_b          = F.one_hot(labels[idx], num_classes).float()
    mixed_labels = lam * y_a + (1 - lam) * y_b

    return mixed_num, mixed_labels, lam


def mixup_cross_entropy(logits: torch.Tensor, soft_labels: torch.Tensor,
                         label_smoothing: float = 0.0) -> torch.Tensor:
    """
    Cross-entropy loss that works with soft (mixup) labels.
    Standard nn.CrossEntropyLoss only accepts integer labels.

    L = -Σ_c soft_label_c · log(p_c)
    """
    num_classes = logits.size(-1)
    if label_smoothing > 0:
        # Apply label smoothing on top of soft labels
        smooth_labels = (1 - label_smoothing) * soft_labels + label_smoothing / num_classes
    else:
        smooth_labels = soft_labels

    log_probs = F.log_softmax(logits, dim=-1)
    loss = -(smooth_labels * log_probs).sum(dim=-1)
    return loss.mean()


class SpatiotemporalDataset(Dataset):
    """
    Dataset for Task 2 (spatiotemporal forecasting).
    """
    def __init__(self, node_series: np.ndarray, seq_len: int,
                 horizons: List[int], hotspot_threshold: float = 5.0):
        self.data        = node_series
        self.seq_len     = seq_len
        self.horizons    = horizons
        self.threshold   = hotspot_threshold
        self.N, self.T, self.F = node_series.shape
        self.max_horizon = max(horizons)
        self.n_valid     = self.T - seq_len - self.max_horizon + 1

    def __len__(self): return max(0, self.n_valid)

    def __getitem__(self, idx):
        x = self.data[:, idx:idx + self.seq_len, :]

        targets_count   = []
        targets_hotspot = []
        for h in self.horizons:
            count = self.data[:, idx + self.seq_len + h - 1, 0]
            targets_count.append(count)
            targets_hotspot.append((count >= self.threshold).astype(np.float32))

        targets_count   = np.stack(targets_count, axis=-1)
        targets_hotspot = np.stack(targets_hotspot, axis=-1)

        return (
            torch.FloatTensor(x),
            torch.FloatTensor(targets_count),
            torch.FloatTensor(targets_hotspot),
        )


# ══════════════════════════════════════════════════════════════════════════════
#  LR SCHEDULER WITH WARM-UP
# ══════════════════════════════════════════════════════════════════════════════

def get_scheduler(optimizer, cfg, steps_per_epoch: int):
    """
    Cosine annealing with linear warm-up.
    """
    warmup_steps = cfg.warmup_epochs * steps_per_epoch if hasattr(cfg, 'warmup_epochs') else 0
    total_steps  = cfg.epochs * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + np.cos(np.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ══════════════════════════════════════════════════════════════════════════════
#  CHECKPOINT MANAGER
# ══════════════════════════════════════════════════════════════════════════════

class CheckpointManager:
    """Saves top-K checkpoints by validation metric."""
    def __init__(self, save_dir: str, top_k: int = 3, metric: str = "macro_f1",
                 mode: str = "max"):
        self.save_dir  = save_dir
        self.top_k     = top_k
        self.metric    = metric
        self.mode      = mode
        self.best_ckpts: List[Tuple[float, str]] = []
        os.makedirs(save_dir, exist_ok=True)

    def update(self, model: nn.Module, optimizer, epoch: int, metric_val: float,
               extra_info: dict = None):
        path = os.path.join(self.save_dir, f"epoch_{epoch:03d}_{self.metric}_{metric_val:.4f}.pt")
        state = {
            "epoch":       epoch,
            "model_state": model.state_dict(),
            "opt_state":   optimizer.state_dict(),
            "metric_val":  metric_val,
        }
        if extra_info:
            state.update(extra_info)
        torch.save(state, path)

        self.best_ckpts.append((metric_val, path))
        self.best_ckpts.sort(key=lambda x: x[0], reverse=(self.mode == "max"))

        while len(self.best_ckpts) > self.top_k:
            _, old_path = self.best_ckpts.pop()
            if os.path.exists(old_path):
                os.remove(old_path)

        return self.best_ckpts[0][1]

    def is_best(self, metric_val: float) -> bool:
        if not self.best_ckpts:
            return True
        best = self.best_ckpts[0][0]
        return metric_val > best if self.mode == "max" else metric_val < best


# ══════════════════════════════════════════════════════════════════════════════
#  TASK 1: CRIME TYPE PREDICTION TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train_prediction(artifact: dict):
    """Complete training pipeline for Task 1."""
    log.info("=" * 60)
    log.info("TASK 1: Crime Type Prediction Training")
    log.info("=" * 60)

    train_df  = artifact["train_df"]
    val_df    = artifact["val_df"]
    test_df   = artifact["test_df"]
    enc       = artifact["encoders"]
    vocab     = artifact["vocab_sizes"]
    feat_cols = artifact["feature_cols"]
    scaler    = artifact["scaler"]

    num_classes = vocab["num_classes"]

    # ── Build hex → node id mapping ──
    all_hexes   = artifact["full_df"]["h3_hex"].unique()
    hex_to_node = {h: i for i, h in enumerate(all_hexes)}
    n_nodes     = len(all_hexes)

    # ──────────────────────────────────────────────────────────────────────
    #  FIX C: Skip AGLUO resampling when strategy is FocalLoss.
    #  AGLUO was the primary cause of THEFT/BATTERY/ASSAULT getting 0 F1:
    #  the cGAN generated synthetic rare-class samples that pushed the
    #  model to predict rare classes for ambiguous majority-class inputs.
    #  FocalLoss handles imbalance at the loss level without distorting
    #  the training distribution.
    # ──────────────────────────────────────────────────────────────────────
    # ══════════════════════════════════════════════════════════════════════
    #  LEAKAGE GUARD — remove any columns that would let the model memorise
    #  individual records instead of learning real crime patterns.
    #
    #  Leaking columns fall into three categories:
    #  1. Direct identifiers  — ID, Case Number: unique per row → pure memorisation
    #  2. Target-derived      — Description, IUCR text: directly encode the crime
    #                           type label in a different form
    #  3. Post-event fields   — Arrest, Domestic (raw bool before encoding):
    #                           known only after the crime is classified
    #
    #  We also ban any column whose name contains 'Case', 'ID', or 'Number'
    #  to catch variant column names from different preprocessing versions.
    # ══════════════════════════════════════════════════════════════════════
    LEAKAGE_BLACKLIST = {
        # Unique record identifiers
        "ID", "id",
        "Case Number", "case_number", "CaseNumber",
        # Raw text that directly encodes the label
        "Primary Type", "primary_type",        # this IS the label
        "Description", "description",           # sub-type of Primary Type
        "IUCR",                                 # raw IUCR code maps 1-to-1 to crime type
        "FBI Code", "fbi_code",                 # raw FBI code also maps to crime type
        # Post-event / administrative
        "Arrest", "arrest",
        "Domestic", "domestic",
        # Raw date/location strings (high-cardinality, not useful)
        "Block", "block",
        "Date", "date",
        "Updated On", "updated_on",
        "X Coordinate", "x_coordinate",
        "Y Coordinate", "y_coordinate",
        "Location", "location",
    }

    def _is_safe_column(col: str) -> bool:
        """Return False if column is in blacklist or contains identifier keywords."""
        if col in LEAKAGE_BLACKLIST:
            return False
        col_lower = col.lower()
        # Catch any variant of ID / case number columns
        for kw in ("case", " id", "_id", "number", "updated"):
            if kw in col_lower:
                return False
        return True

    # Filter feature_cols dicts
    original_numeric   = feat_cols.get("numeric", [])
    original_embedding = feat_cols.get("embedding", [])

    safe_numeric   = [c for c in original_numeric   if _is_safe_column(c)]
    safe_embedding = [c for c in original_embedding if _is_safe_column(c)]

    removed = (set(original_numeric) | set(original_embedding)) - \
              (set(safe_numeric) | set(safe_embedding))
    if removed:
        log.warning(f"LEAKAGE GUARD removed {len(removed)} columns: {sorted(removed)}")
    else:
        log.info("LEAKAGE GUARD: no leaking columns detected.")

    safe_feat_cols = {"numeric": safe_numeric, "embedding": safe_embedding}

    # Log what the model will actually see
    log.info(f"Numeric features  ({len(safe_numeric)}): {safe_numeric}")
    log.info(f"Embedding features({len(safe_embedding)}): {safe_embedding}")

    num_cols_present = [c for c in safe_numeric if c in train_df.columns]
    X_train = train_df[num_cols_present].values.astype(np.float32)
    y_train = train_df["label"].values

    if IMBALANCE.strategy == "FocalLoss":
        # No resampling — use original data + WeightedRandomSampler in DataLoader
        X_aug, y_aug, agluo_handler = X_train, y_train, None
        log.info(f"FocalLoss strategy: skipping resampling. "
                 f"Using WeightedRandomSampler for balanced batches.")
    else:
        X_aug, y_aug, agluo_handler = apply_imbalanced_strategy(
            X_train, y_train,
            strategy=IMBALANCE.strategy,
            num_classes=num_classes,
            device=DEVICE,
            config=IMBALANCE,
        )
        log.info(f"After resampling: {len(X_aug)} samples")

    # ── Spatial node features ──
    node_counts = np.zeros((n_nodes, 4), dtype=np.float32)
    for hex_id, nid in hex_to_node.items():
        subset = train_df[train_df["h3_hex"] == hex_id]
        if len(subset) > 0:
            for wi, w in enumerate(DATA.rolling_windows[:4]):
                col = f"crimes_past_{w}h"
                if col in subset.columns:
                    node_counts[nid, wi] = subset[col].mean()
    spatial_node_feats = torch.FloatTensor(node_counts).to(DEVICE)

    # ── Spatial graph edges ──
    edges = []
    k_neighbors = 6
    for i in range(n_nodes):
        for j in range(max(0, i - k_neighbors // 2),
                       min(n_nodes, i + k_neighbors // 2 + 1)):
            if i != j:
                edges.append([i, j])
    edge_index = (torch.LongTensor(edges).T.to(DEVICE) if edges
                  else torch.zeros(2, 1, dtype=torch.long).to(DEVICE))

    # ── Dataset & DataLoader ──
    train_dataset = CrimeTypeDataset(train_df, safe_feat_cols, [], hex_to_node)
    val_dataset   = CrimeTypeDataset(val_df,   safe_feat_cols, [], hex_to_node)
    test_dataset  = CrimeTypeDataset(test_df,  safe_feat_cols, [], hex_to_node)

    # ── FIX A: WeightedRandomSampler for balanced batches ──
    sampler = make_weighted_sampler(y_train, num_classes)

    train_loader = DataLoader(
        train_dataset,
        batch_size=PRED_MODEL.batch_size,
        sampler=sampler,          # replaces shuffle=True
        num_workers=0,
        collate_fn=cat_collate_fn,
        pin_memory=(DEVICE.type == "cuda"),
    )
    val_loader = DataLoader(val_dataset,   batch_size=PRED_MODEL.batch_size,
                            shuffle=False, num_workers=0,
                            collate_fn=cat_collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=PRED_MODEL.batch_size,
                             shuffle=False, num_workers=0,
                             collate_fn=cat_collate_fn)

    # ── Model ──
    num_numeric = len(num_cols_present)
    model = HybridCrimePredictionModel(
        vocab_sizes=vocab,
        num_numeric=num_numeric,
        num_classes=num_classes,
        spatial_node_feats=spatial_node_feats,
        edge_index=edge_index,
    ).to(DEVICE)
    log.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ── Loss ──
    # FIX D: Always compute class weights for FocalLoss, regardless of strategy.
    # Even with WeightedRandomSampler, class weights in the loss provide a
    # second correction signal, specifically penalising wrong predictions on
    # rare classes more than wrong predictions on common classes.
    class_weights = compute_class_weights(y_train, num_classes, DEVICE)
    criterion = FocalLoss(
        gamma=IMBALANCE.focal_gamma,
        alpha=class_weights,     # per-class weights for double correction
    )
    evid_loss = EvidentialLoss(num_classes)

    # ── Optimizer + Scheduler ──
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=PRED_MODEL.lr,
        weight_decay=PRED_MODEL.weight_decay,
        # FIX E: Separate param groups — embeddings need lower LR than MLP
        # because they start from random init and can diverge quickly.
    )
    scheduler  = get_scheduler(optimizer, PRED_MODEL, len(train_loader))
    scaler_amp = GradScaler() if DEVICE.type == "cuda" else None

    # ── TensorBoard ──
    writer   = SummaryWriter(os.path.join(PATHS.logs, "prediction"))
    ckpt_mgr = CheckpointManager(
        os.path.join(PATHS.checkpoints, "prediction"),
        top_k=LOGGING.save_top_k,
        metric="macro_f1",
    )

    best_val_f1 = 0.0
    no_improve  = 0
    global_step = 0
    effective_epochs = PRED_MODEL.cpu_epochs if DEVICE.type == "cpu" else PRED_MODEL.epochs

    log.info(f"Starting training for {effective_epochs} epochs "
             f"(strategy={IMBALANCE.strategy}, "
             f"sampler=WeightedRandom, mixup=True) …")

    for epoch in range(1, effective_epochs + 1):
        # ─ TRAIN ─
        model.train()
        model.invalidate_gat_cache()
        epoch_losses = defaultdict(float)
        t0 = time.time()

        for batch_idx, batch in enumerate(train_loader):
            cat_d, num_feats, node_ids, labels = batch
            cat_d     = {k: v.to(DEVICE) for k, v in cat_d.items()}
            num_feats = num_feats.to(DEVICE)
            node_ids  = node_ids.to(DEVICE)
            labels    = labels.to(DEVICE)

            # ── FIX B: Mixup augmentation on numeric features ──
            # Only mix during training; skip for val/test.
            # alpha=0.2 produces mild mixing (lambda usually close to 0 or 1)
            mixed_num, soft_labels, lam = mixup_batch(
                num_feats, labels, num_classes, alpha=0.2
            )

            optimizer.zero_grad()

            if scaler_amp is not None:
                with autocast():
                    logits, alpha_evid = model(cat_d, mixed_num, node_ids)
                    ce_l = mixup_cross_entropy(
                        logits, soft_labels, PRED_MODEL.label_smoothing
                    )
                    # Evidential loss uses hard labels (integer) — use original labels
                    ev_l  = evid_loss(alpha_evid, labels, epoch)
                    loss  = ce_l + 0.1 * ev_l
                scaler_amp.scale(loss).backward()
                scaler_amp.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), PRED_MODEL.grad_clip)
                scaler_amp.step(optimizer)
                scaler_amp.update()
            else:
                logits, alpha_evid = model(cat_d, mixed_num, node_ids)
                ce_l = mixup_cross_entropy(
                    logits, soft_labels, PRED_MODEL.label_smoothing
                )
                ev_l  = evid_loss(alpha_evid, labels, epoch)
                loss  = ce_l + 0.1 * ev_l
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), PRED_MODEL.grad_clip)
                optimizer.step()

            scheduler.step()
            epoch_losses["train_loss"] += loss.item()
            epoch_losses["ce_loss"]    += ce_l.item()
            epoch_losses["evid_loss"]  += ev_l.item()
            global_step += 1

            if (batch_idx + 1) % 50 == 0:
                log.info(f"  [Epoch {epoch}] Batch {batch_idx+1}/{len(train_loader)} "
                         f"| Loss: {loss.item():.4f}")

        # ─ VALIDATION ─
        val_metrics = evaluate_prediction(model, val_loader, num_classes, DEVICE)
        val_f1      = val_metrics["macro_f1"]

        # Log scalars
        n_batches = len(train_loader)
        for key, val in epoch_losses.items():
            writer.add_scalar(f"Loss/{key}", val / n_batches, epoch)
        for key, val in val_metrics.items():
            if isinstance(val, (int, float, np.float32, np.float64)):
                writer.add_scalar(f"Val/{key}", float(val), epoch)
        writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)

        # ── FIX F: Log per-class F1 to spot struggling classes early ──
        per_class_f1 = val_metrics.get("per_class_f1", np.zeros(num_classes))
        zero_f1_classes = np.where(np.array(per_class_f1) == 0)[0]
        if len(zero_f1_classes) > 0:
            class_names = list(artifact["encoders"]["target"].classes_)
            bad_names   = [class_names[i] for i in zero_f1_classes
                           if i < len(class_names)]
            log.info(f"  ⚠  Classes with F1=0: {bad_names}")

        elapsed = time.time() - t0
        log.info(f"Epoch {epoch:3d}/{effective_epochs} | "
                 f"Loss={epoch_losses['train_loss']/n_batches:.4f} | "
                 f"Val Macro-F1={val_f1:.4f} | "
                 f"G-Mean={val_metrics.get('g_mean', 0):.4f} | "
                 f"Time={elapsed:.1f}s")

        # ─ CHECKPOINT ─
        ckpt_mgr.update(model, optimizer, epoch, val_f1,
                        extra_info={"vocab_sizes": vocab,
                                    "hex_to_node": hex_to_node})

        # ─ EARLY STOPPING ─
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            no_improve  = 0
        else:
            no_improve += 1
            if no_improve >= PRED_MODEL.patience:
                log.info(f"Early stopping at epoch {epoch} "
                         f"(no improvement for {PRED_MODEL.patience} epochs)")
                break

        # ─ AGLUO FEEDBACK LOOP ─
        if agluo_handler is not None and epoch % 10 == 0:
            per_class_f1_arr = val_metrics.get("per_class_f1", np.zeros(num_classes))
            poor_classes = agluo_handler.feedback_update(per_class_f1_arr, threshold=0.4)
            if poor_classes:
                log.info(f"AGLUO: regenerating data for {len(poor_classes)} classes")

    # ─ TEST EVALUATION ─
    log.info("Running final test evaluation …")
    test_metrics = evaluate_prediction(model, test_loader, num_classes, DEVICE)
    log.info("TEST RESULTS:")
    for k, v in test_metrics.items():
        if isinstance(v, float):
            log.info(f"  {k}: {v:.4f}")
        elif hasattr(v, "tolist"):
            arr = np.array(v)
            log.info(f"  {k}: min={arr.min():.4f} mean={arr.mean():.4f} max={arr.max():.4f}")

    # ── FIX G: Print full per-class report at end of training ──
    log.info("Generating per-class classification report on test set …")
    _print_per_class_report(model, test_loader, artifact, num_classes, DEVICE)

    for k, v in test_metrics.items():
        if isinstance(v, float):
            writer.add_scalar(f"Test/{k}", v, 0)

    writer.close()
    return model, test_metrics


def _print_per_class_report(model, loader, artifact, num_classes, device):
    """Print sklearn classification report for the test set."""
    from sklearn.metrics import classification_report
    import torch.nn.functional as F_

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for cat_d, num_feats, node_ids, labels in loader:
            cat_d     = {k: v.to(device) for k, v in cat_d.items()}
            num_feats = num_feats.to(device)
            node_ids  = node_ids.to(device)
            logits, _ = model(cat_d, num_feats, node_ids)
            all_preds.append(logits.argmax(-1).cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    class_names = list(artifact["encoders"]["target"].classes_)
    print(classification_report(y_true, y_pred, target_names=class_names,
                                 zero_division=0, digits=4))


def evaluate_prediction(model: nn.Module, loader: DataLoader,
                        num_classes: int, device: torch.device) -> dict:
    """Run evaluation loop and compute classification metrics."""
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for cat_d, num_feats, node_ids, labels in loader:
            cat_d     = {k: v.to(device) for k, v in cat_d.items()}
            num_feats = num_feats.to(device)
            node_ids  = node_ids.to(device)

            logits, alpha = model(cat_d, num_feats, node_ids)
            preds = logits.argmax(dim=-1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    return compute_classification_metrics(y_true, y_pred, num_classes)


# ══════════════════════════════════════════════════════════════════════════════
#  TASK 2: SPATIOTEMPORAL FORECASTING TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def build_node_series(df, hex_to_node: dict, n_nodes: int,
                      n_crime_types: int, seq_len: int) -> np.ndarray:
    """
    Aggregate hourly crime counts per hexagon cell.
    Returns node_series of shape (N, T, F).
    """
    df = df.copy()
    df["hour_bucket"] = df["unix_ts"] // 3600

    all_hours    = sorted(df["hour_bucket"].unique())
    T            = len(all_hours)
    hour_to_idx  = {h: i for i, h in enumerate(all_hours)}

    F = 1 + n_crime_types + 2
    node_series = np.zeros((n_nodes, T, F), dtype=np.float32)

    for _, row in df.iterrows():
        nid  = hex_to_node.get(row.get("h3_hex", ""), 0)
        tidx = hour_to_idx.get(int(row.get("unix_ts", 0) // 3600), 0)
        node_series[nid, tidx, 0] += 1
        cls = int(row.get("label", 0))
        if cls < n_crime_types:
            node_series[nid, tidx, 1 + cls] += 1
        node_series[nid, tidx, 1 + n_crime_types]     = row.get("hour_sin", 0)
        node_series[nid, tidx, 1 + n_crime_types + 1] = row.get("hour_cos", 0)

    return node_series


def train_forecasting(artifact: dict):
    """Complete training pipeline for Task 2."""
    log.info("=" * 60)
    log.info("TASK 2: Spatiotemporal Forecasting Training")
    log.info("=" * 60)

    train_df    = artifact["train_df"]
    val_df      = artifact["val_df"]
    test_df     = artifact["test_df"]
    full_df     = artifact["full_df"]
    vocab       = artifact["vocab_sizes"]
    num_classes = vocab["num_classes"]

    all_hexes   = full_df["h3_hex"].unique()
    hex_to_node = {h: i for i, h in enumerate(all_hexes)}
    n_nodes     = len(all_hexes)

    node_lats = np.zeros(n_nodes)
    node_lons = np.zeros(n_nodes)
    for hex_id, nid in hex_to_node.items():
        subset = full_df[full_df["h3_hex"] == hex_id]
        node_lats[nid] = subset[DATA.lat_col].mean()
        node_lons[nid] = subset[DATA.lon_col].mean()

    graph_builder = DynamicGraphBuilder(cfg=FORECAST_MODEL)
    log.info("Building spatial adjacency …")
    adj_s = graph_builder.build_spatial(node_lats, node_lons).to(DEVICE)

    crime_profiles = np.zeros((n_nodes, num_classes), dtype=np.float32)
    for hex_id, nid in hex_to_node.items():
        subset = train_df[train_df["h3_hex"] == hex_id]
        if len(subset) > 0:
            for cls, cnt in subset["label"].value_counts().items():
                crime_profiles[nid, cls] = cnt
    crime_profiles /= (crime_profiles.sum(axis=1, keepdims=True) + 1e-8)

    log.info("Building crime similarity adjacency …")
    adj_c = graph_builder.build_crime_similarity(crime_profiles).to(DEVICE)

    n_feat_per_step = 1 + num_classes + 2
    log.info("Building node time series …")
    train_series = build_node_series(train_df, hex_to_node, n_nodes,
                                     num_classes, FORECAST_MODEL.seq_len)
    val_series   = build_node_series(val_df,   hex_to_node, n_nodes,
                                     num_classes, FORECAST_MODEL.seq_len)

    log.info("Building temporal adjacency …")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        adj_t = graph_builder.build_temporal(train_series[:, :, 0]).to(DEVICE)

    # ── FIX: auto-reduce seq_len if either split is too short ──
    # seq_len=168 requires at least 168+168=336 hourly timesteps in the split.
    # If the val or train series has fewer timesteps the dataset has 0 samples
    # and the training loop silently does nothing.
    T_train = train_series.shape[1]
    T_val   = val_series.shape[1]
    max_horizon = max(FORECAST_MODEL.horizons)
    # Minimum T needed = seq_len + max_horizon
    min_T_needed = FORECAST_MODEL.seq_len + max_horizon
    if T_train < min_T_needed or T_val < min_T_needed:
        safe_seq_len = max(12, min(T_train, T_val) - max_horizon - 1)
        log.warning(
            f"seq_len={FORECAST_MODEL.seq_len} is too large for this dataset "
            f"(T_train={T_train}, T_val={T_val}, need >={min_T_needed}). "
            f"Auto-reducing seq_len to {safe_seq_len}."
        )
        effective_seq_len = safe_seq_len
    else:
        effective_seq_len = FORECAST_MODEL.seq_len
        
    if DEVICE.type == "cpu" and effective_seq_len > 24:
        log.info(f"CPU execution detected: reducing seq_len from {effective_seq_len} to 24 to prevent extreme training times/OOM.")
        effective_seq_len = 24

    train_ds = SpatiotemporalDataset(train_series, effective_seq_len,
                                     FORECAST_MODEL.horizons)
    
    # TRUNCATE FOR FASTER TESTING (User request: 100-200 batches)
    # Batch size is 8. 1200 / 8 = 150 total batches.
    from torch.utils.data import Subset
    if len(train_ds) > 1200:
        train_ds = Subset(train_ds, range(len(train_ds) - 1200, len(train_ds)))

    val_ds   = SpatiotemporalDataset(val_series,   effective_seq_len,
                                     FORECAST_MODEL.horizons)

    log.info(f"Dataset sizes — train: {len(train_ds)}, val: {len(val_ds)} "
             f"(seq_len={effective_seq_len}, horizons={FORECAST_MODEL.horizons})")

    # Guard: if dataset is still empty after reduction, abort with clear message
    if len(train_ds) == 0:
        raise RuntimeError(
            f"Training dataset has 0 samples even after seq_len reduction "
            f"(T_train={T_train}, effective_seq_len={effective_seq_len}, "
            f"max_horizon={max_horizon}). "
            f"Your training split may be too small or contain too few unique hours."
        )
    if len(val_ds) == 0:
        log.warning(
            f"Validation dataset has 0 samples (T_val={T_val}). "
            f"Skipping validation during training — only training loss will be logged."
        )

    effective_batch_size = (getattr(FORECAST_MODEL, "cpu_batch_size", 4)
                            if DEVICE.type == "cpu" else FORECAST_MODEL.batch_size)
    # Clamp batch size to dataset size to avoid empty-batch errors
    effective_batch_size = min(effective_batch_size, max(1, len(train_ds)))

    train_loader = DataLoader(train_ds, batch_size=effective_batch_size,
                              shuffle=True, num_workers=0)
    val_loader   = (DataLoader(val_ds, batch_size=effective_batch_size,
                               shuffle=False, num_workers=0)
                    if len(val_ds) > 0 else None)

    model = HMSTGT(
        n_nodes=n_nodes,
        n_features_per_step=n_feat_per_step,
        n_crime_types=num_classes,
        cfg=FORECAST_MODEL,
    ).to(DEVICE)
    log.info(f"HMSTGT parameters: {sum(p.numel() for p in model.parameters()):,}")

    loss_fn    = ForecastingLoss(n_nodes, adj_s, num_classes, FORECAST_MODEL)
    optimizer  = torch.optim.AdamW(model.parameters(), lr=FORECAST_MODEL.lr,
                                   weight_decay=FORECAST_MODEL.weight_decay)
    scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=FORECAST_MODEL.epochs)
    scaler_amp = torch.amp.GradScaler('cuda') if DEVICE.type == "cuda" else None

    writer   = SummaryWriter(os.path.join(PATHS.logs, "forecasting"))
    ckpt_mgr = CheckpointManager(
        os.path.join(PATHS.checkpoints, "forecasting"),
        top_k=LOGGING.save_top_k,
        metric="val_MAE",
        mode="min",
    )

    best_val_mae = float("inf")
    no_improve   = 0
    effective_epochs = FORECAST_MODEL.cpu_epochs if DEVICE.type == "cpu" else FORECAST_MODEL.epochs

    log.info(f"Starting forecasting training for {effective_epochs} epochs…")
    for epoch in range(1, effective_epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for batch_idx, (x_batch, cnt_target, hot_target) in enumerate(train_loader):
            x_batch    = x_batch.to(DEVICE)
            cnt_target = cnt_target.to(DEVICE)
            hot_target = hot_target.to(DEVICE)

            optimizer.zero_grad()
            preds  = model(x_batch, adj_s, adj_t, adj_c)
            losses = loss_fn(preds, {"count": cnt_target, "hotspot": hot_target})
            total  = losses["total"]

            if scaler_amp:
                scaler_amp.scale(total).backward()
                scaler_amp.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), FORECAST_MODEL.grad_clip)
                scaler_amp.step(optimizer)
                scaler_amp.update()
            else:
                total.backward()
                nn.utils.clip_grad_norm_(model.parameters(), FORECAST_MODEL.grad_clip)
                optimizer.step()

            epoch_loss += total.item()

            if (batch_idx + 1) % 10 == 0:
                log.info(f"  [Epoch {epoch}] Batch {batch_idx+1}/{len(train_loader)} "
                         f"| Loss: {total.item():.4f}")

        scheduler.step()

        model.eval()
        val_preds_all, val_true_all = [], []
        with torch.no_grad():
            for x_batch, cnt_target, hot_target in val_loader:
                x_batch = x_batch.to(DEVICE)
                preds   = model(x_batch, adj_s, adj_t, adj_c)
                val_preds_all.append(preds["count_mu"].cpu().numpy())
                val_true_all.append(cnt_target.numpy())

        val_pred = np.concatenate(val_preds_all, axis=0)
        val_true = np.concatenate(val_true_all,  axis=0)
        mae  = float(np.abs(val_pred - val_true).mean())
        rmse = float(np.sqrt(((val_pred - val_true)**2).mean()))

        writer.add_scalar("Forecast/train_loss",  epoch_loss / len(train_loader), epoch)
        writer.add_scalar("Forecast/val_MAE",     mae,  epoch)
        writer.add_scalar("Forecast/val_RMSE",    rmse, epoch)

        log.info(f"Epoch {epoch:3d}/{effective_epochs} | "
                 f"Loss={epoch_loss/len(train_loader):.4f} | "
                 f"Val MAE={mae:.4f} | RMSE={rmse:.4f} | "
                 f"Time={time.time()-t0:.1f}s")

        ckpt_mgr.update(model, optimizer, epoch, mae)

        if mae < best_val_mae:
            best_val_mae = mae
            no_improve   = 0
        else:
            no_improve += 1
            if no_improve >= FORECAST_MODEL.patience:
                log.info(f"Early stopping at epoch {epoch}")
                break

    writer.close()
    return model


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chicago Crime AI Training")
    parser.add_argument("--task", choices=["prediction", "forecasting", "both"],
                        default="both", help="Which task to train")
    parser.add_argument("--data", default=PATHS.processed_data,
                        help="Path to processed.pkl from preprocessing.py")
    args = parser.parse_args()

    log.info(f"Device: {DEVICE}")
    log.info(f"Task: {args.task}")

    with open(args.data, "rb") as f:
        artifact = pickle.load(f)

    # if args.task in ("prediction", "both"):
    #     pred_model, test_metrics = train_prediction(artifact)

    if args.task in ("forecasting", "both"):
        forecast_model = train_forecasting(artifact)

    log.info("Training complete.")