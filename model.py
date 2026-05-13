"""
model.py — Hybrid Crime Type Prediction Model (Task 1)
=======================================================
Architecture (bottom-up):

  ┌──────────────────────────────────────────────────────────────────┐
  │   INPUT LAYER                                                    │
  │   ├─ Categorical features → Embedding Tables                    │
  │   └─ Numerical features   → Linear projection                   │
  │                                 ↓                               │
  │   TRANSFORMER ENCODER (temporal context)                        │
  │   Treats each crime record's feature sequence as a token.       │
  │   Multi-head self-attention captures inter-feature dependencies. │
  │                                 ↓                               │
  │   GRAPH ATTENTION NETWORK (spatial context)                     │
  │   Nodes = hexagon cells; edges = spatial adjacency.             │
  │   GAT aggregates neighbourhood crime statistics.                │
  │                                 ↓                               │
  │   MULTI-MODAL FUSION                                            │
  │   Concat (transformer_out, GAT_out, numeric_out) → MLP          │
  │                                 ↓                               │
  │   CLASSIFICATION HEAD → Softmax over crime types                │
  └──────────────────────────────────────────────────────────────────┘

Mathematical highlights:
  Transformer attention:
    Attention(Q,K,V) = softmax(QK^T / √d_k) V

  GAT attention (Veličković et al. 2018):
    e_ij = LeakyReLU(a^T [Wh_i || Wh_j])
    α_ij = softmax_j(e_ij)
    h'_i = σ(Σ_j α_ij W h_j)

  Evidential classification head (optional):
    Dirichlet parameters α = softplus(logits) + 1
    Expected probability = α / S   (S = Σα)
    Uncertainty = K/S
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# PyTorch Geometric for GAT
try:
    from torch_geometric.nn import GATConv, global_mean_pool
    from torch_geometric.data import Data, Batch
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False
    # Fallback: simple graph conv using adjacency matrix
    print("Warning: torch_geometric not found. Using fallback spatial encoder.")

from config import PRED_MODEL, DEVICE


# ══════════════════════════════════════════════════════════════════════════════
#  EMBEDDING MODULE
# ══════════════════════════════════════════════════════════════════════════════

class CrimeEmbeddingModule(nn.Module):
    """
    Learnable embedding tables for all categorical features.
    Each category gets its own embedding dim (see config PRED_MODEL.embed_dims).

    Output: concatenation of all embeddings → dense representation.
    """
    def __init__(self, vocab_sizes: Dict[str, int], embed_dims: Dict[str, int]):
        super().__init__()
        self.embeddings = nn.ModuleDict()
        self.output_dim = 0

        # Map column names to keys used in config
        col_to_key = {
            "District_enc":         "district",
            "Community Area_enc":   "community_area",
            "Beat_enc":             "beat",
            "Ward_enc":             "ward",
            "IUCR_enc":             "iucr",
            "Location Description_enc": "location_desc",
            "FBI Code_enc":         "fbi_code",
            "h3_hex_enc":           "h3_hex",
            "season_enc":           "district",    # reuse small dim
            "time_of_day_enc":      "district",
        }

        for col, vocab_key in col_to_key.items():
            vocab_size = vocab_sizes.get(col.replace("_enc", ""), 50)
            embed_dim  = embed_dims.get(vocab_key, 16)
            self.embeddings[col] = nn.Embedding(vocab_size + 1, embed_dim, padding_idx=0)
            self.output_dim += embed_dim

    def forward(self, cat_inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            cat_inputs: {col_name: (B,) int tensor}
        Returns:
            (B, total_embed_dim)
        """
        parts = []
        for col, emb_layer in self.embeddings.items():
            if col in cat_inputs:
                parts.append(emb_layer(cat_inputs[col]))
        return torch.cat(parts, dim=-1)   # (B, output_dim)


# ══════════════════════════════════════════════════════════════════════════════
#  POSITIONAL ENCODING  (for Transformer)
# ══════════════════════════════════════════════════════════════════════════════

class SinusoidalPositionalEncoding(nn.Module):
    """
    Classic fixed sinusoidal PE (Vaswani et al. 2017).
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)   # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, d_model)"""
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ══════════════════════════════════════════════════════════════════════════════
#  TRANSFORMER ENCODER  (temporal + feature interaction)
# ══════════════════════════════════════════════════════════════════════════════

class CrimeTransformerEncoder(nn.Module):
    """
    Standard Transformer encoder (encoder-only, no decoder).

    Treats each crime record's feature tokens (embedded) as a sequence
    of length L = number of feature groups.

    This captures cross-feature dependencies:
      e.g., "how does hour interact with district for this crime type?"
    """
    def __init__(self,
                 input_dim: int,
                 d_model: int,
                 nhead: int,
                 num_layers: int,
                 ff_dim: int,
                 dropout: float):
        super().__init__()
        # Project input features to d_model
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc    = SinusoidalPositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,   # (B, L, d_model)
            norm_first=True,    # Pre-LN for stability
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm     = nn.LayerNorm(d_model)
        self.d_model  = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, input_dim) — single feature vector per sample
        Returns:
            (B, d_model)
        """
        # Unsqueeze to sequence of length 1 for Transformer
        # (In a sequence model you'd have L > 1; here we use it as a feature mixer)
        x = self.input_proj(x).unsqueeze(1)    # (B, 1, d_model)
        x = self.pos_enc(x)
        x = self.encoder(x)                    # (B, 1, d_model)
        x = self.norm(x.squeeze(1))            # (B, d_model)
        return x


# ══════════════════════════════════════════════════════════════════════════════
#  GRAPH ATTENTION NETWORK  (spatial encoder)
# ══════════════════════════════════════════════════════════════════════════════

if PYG_AVAILABLE:
    class SpatialGATEncoder(nn.Module):
        """
        Multi-layer Graph Attention Network for spatial feature aggregation.

        Graph construction (done in graph_builder.py):
          Nodes  = unique H3 hexagon cells
          Edges  = cells within spatial_radius_km of each other
          Node features = crime count statistics per cell

        Here, GAT propagates neighbourhood information:
          h'_v = σ(Σ_{u ∈ N(v)} α_{vu} W h_u)
        where α_{vu} are learned attention weights.
        """
        def __init__(self,
                     in_channels: int,
                     hidden: int,
                     out_channels: int,
                     heads: int,
                     layers: int,
                     dropout: float):
            super().__init__()
            self.convs = nn.ModuleList()
            self.norms = nn.ModuleList()

            # First layer
            self.convs.append(GATConv(in_channels, hidden, heads=heads,
                                      dropout=dropout, concat=True))
            self.norms.append(nn.LayerNorm(hidden * heads))

            # Middle layers
            for _ in range(layers - 2):
                self.convs.append(GATConv(hidden * heads, hidden, heads=heads,
                                          dropout=dropout, concat=True))
                self.norms.append(nn.LayerNorm(hidden * heads))

            # Last layer: single head, no concat
            self.convs.append(GATConv(hidden * heads, out_channels, heads=1,
                                      dropout=dropout, concat=False))
            self.norms.append(nn.LayerNorm(out_channels))

            self.dropout = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            """
            Args:
                x:          (N_nodes, in_channels)
                edge_index: (2, E) COO edge list
            Returns:
                (N_nodes, out_channels)
            """
            for i, conv in enumerate(self.convs):
                x = conv(x, edge_index)
                x = self.norms[i](x)
                x = F.gelu(x)
                x = self.dropout(x)
            return x

else:
    # Fallback: simple 2-layer GCN using dense adjacency matrix
    class SpatialGATEncoder(nn.Module):
        def __init__(self, in_channels, hidden, out_channels, heads, layers, dropout):
            super().__init__()
            self.fc1 = nn.Linear(in_channels, hidden)
            self.fc2 = nn.Linear(hidden, out_channels)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x, adj):
            # Simple message passing: x' = ReLU(A_norm · x · W)
            # adj: (N, N) normalised adjacency
            h = self.dropout(F.gelu(adj @ self.fc1(x)))
            return adj @ self.fc2(h)


# ══════════════════════════════════════════════════════════════════════════════
#  MULTI-MODAL FUSION LAYER
# ══════════════════════════════════════════════════════════════════════════════

class FusionMLP(nn.Module):
    """
    Fuse transformer output, spatial GAT embedding, and raw numeric features.

    Uses gated fusion to dynamically weight each modality:
      gate = sigmoid(W [t || s || n])
      fused = gate ⊙ [t || s || n]
    Then passes through MLP → classification head.
    """
    def __init__(self,
                 transformer_dim: int,
                 spatial_dim: int,
                 numeric_dim: int,
                 hidden_dims: List[int],
                 num_classes: int,
                 dropout: float):
        super().__init__()
        total_dim = transformer_dim + spatial_dim + numeric_dim

        # Gating mechanism
        self.gate = nn.Sequential(
            nn.Linear(total_dim, total_dim),
            nn.Sigmoid()
        )

        # MLP layers
        layers = []
        in_d = total_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(in_d, h),
                nn.LayerNorm(h),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
            in_d = h
        self.mlp = nn.Sequential(*layers)

        # Classification head
        self.classifier = nn.Linear(in_d, num_classes)

        # Optional: evidential output layer
        self.evidential_head = nn.Linear(in_d, num_classes)

    def forward(self, t_feat: torch.Tensor,
                s_feat: torch.Tensor,
                n_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            t_feat: (B, transformer_dim) — transformer output
            s_feat: (B, spatial_dim)     — GAT output for each sample's hex cell
            n_feat: (B, numeric_dim)     — normalised numeric features
        Returns:
            logits:     (B, num_classes)
            alpha:      (B, num_classes) Dirichlet params for evidential uncertainty
        """
        x = torch.cat([t_feat, s_feat, n_feat], dim=-1)   # (B, total)
        g = self.gate(x)
        x = g * x   # gated
        x = self.mlp(x)

        logits = self.classifier(x)
        alpha  = F.softplus(self.evidential_head(x)) + 1.0   # Dirichlet params ≥ 1
        return logits, alpha


# ══════════════════════════════════════════════════════════════════════════════
#  COMPLETE HYBRID MODEL
# ══════════════════════════════════════════════════════════════════════════════

class HybridCrimePredictionModel(nn.Module):
    """
    Full hybrid architecture for crime type prediction (Task 1).

    Forward pass:
      1. Embed categorical features
      2. Concat embeddings + numerics → Transformer encoder
      3. Look up GAT node embedding for the sample's hex cell
      4. Fuse all → classification

    Args:
        vocab_sizes:   {feature_name: vocab_size} from preprocessing
        num_numeric:   number of normalised numeric features
        num_classes:   number of crime type classes
        spatial_feats: (N_nodes, gat_in_channels) pre-computed node features tensor
        edge_index:    (2, E) graph edges for GAT (torch_geometric)
        cfg:           PredictionModelConfig
    """
    def __init__(self,
                 vocab_sizes: Dict[str, int],
                 num_numeric: int,
                 num_classes: int,
                 spatial_node_feats: torch.Tensor,
                 edge_index: torch.Tensor,
                 cfg=PRED_MODEL):
        super().__init__()
        self.cfg = cfg

        # ── Embedding Module ──
        self.embed_module = CrimeEmbeddingModule(vocab_sizes, cfg.embed_dims)
        embed_dim = self.embed_module.output_dim

        # ── Transformer Encoder ──
        transformer_input_dim = embed_dim + num_numeric
        self.transformer = CrimeTransformerEncoder(
            input_dim=transformer_input_dim,
            d_model=cfg.transformer_d_model,
            nhead=cfg.transformer_nhead,
            num_layers=cfg.transformer_layers,
            ff_dim=cfg.transformer_ff_dim,
            dropout=cfg.transformer_dropout,
        )

        # ── Spatial GAT ──
        gat_in_channels = spatial_node_feats.shape[1] if spatial_node_feats is not None else num_numeric
        self.spatial_gat = SpatialGATEncoder(
            in_channels=gat_in_channels,
            hidden=cfg.gat_hidden,
            out_channels=cfg.gat_hidden,
            heads=cfg.gat_heads,
            layers=cfg.gat_layers,
            dropout=cfg.gat_dropout,
        )
        self.register_buffer("spatial_node_feats", spatial_node_feats)
        self.register_buffer("edge_index", edge_index)
        self._gat_node_embeddings = None   # cached after first pass

        # ── Numeric projection (residual branch) ──
        self.numeric_proj = nn.Sequential(
            nn.Linear(num_numeric, 64),
            nn.GELU(),
            nn.Linear(64, 64),
        )

        # ── Fusion + Classifier ──
        self.fusion = FusionMLP(
            transformer_dim=cfg.transformer_d_model,
            spatial_dim=cfg.gat_hidden,
            numeric_dim=64,
            hidden_dims=cfg.fusion_hidden,
            num_classes=num_classes,
            dropout=cfg.fusion_dropout,
        )

        self._init_weights()

    def _init_weights(self):
        """Xavier uniform init for linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.01)

    def _get_gat_embeddings(self) -> torch.Tensor:
        """
        Compute (or retrieve cached) GAT node embeddings.
        N_nodes × gat_hidden

        Caching avoids re-running GAT on every forward pass when the
        graph structure is static (which it is for crime type prediction).
        """
        # We cannot cache during training because backward() frees the computation graph.
        # If we return a cached tensor from a previous batch, the next backward() will fail.
        if self.training or self._gat_node_embeddings is None:
            if PYG_AVAILABLE:
                emb = self.spatial_gat(self.spatial_node_feats, self.edge_index)
            else:
                # Fallback with dense adjacency
                emb = self.spatial_gat(self.spatial_node_feats, self.edge_index)
            
            if self.training:
                return emb
            self._gat_node_embeddings = emb

        return self._gat_node_embeddings

    def forward(self,
                cat_inputs: Dict[str, torch.Tensor],
                num_inputs: torch.Tensor,
                hex_node_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            cat_inputs:   {col_enc: (B,) int}  — encoded categorical features
            num_inputs:   (B, num_numeric)      — normalised numerics
            hex_node_ids: (B,)                  — node index in the graph for each sample

        Returns:
            logits: (B, num_classes)
            alpha:  (B, num_classes) Dirichlet params for uncertainty
        """
        # 1. Embedding
        cat_emb = self.embed_module(cat_inputs)               # (B, embed_dim)

        # 2. Transformer on concatenated features
        x = torch.cat([cat_emb, num_inputs], dim=-1)         # (B, embed+numeric)
        t_out = self.transformer(x)                           # (B, d_model)

        # 3. GAT spatial embedding for each sample's hex cell
        node_embs = self._get_gat_embeddings()                # (N_nodes, gat_hidden)
        s_out = node_embs[hex_node_ids]                       # (B, gat_hidden)

        # 4. Numeric residual
        n_out = self.numeric_proj(num_inputs)                 # (B, 64)

        # 5. Fusion + classify
        logits, alpha = self.fusion(t_out, s_out, n_out)
        return logits, alpha

    def invalidate_gat_cache(self):
        """Call when node features change (e.g. during spatiotemporal forecasting)."""
        self._gat_node_embeddings = None


# ══════════════════════════════════════════════════════════════════════════════
#  EVIDENTIAL UNCERTAINTY LOSS  (Sensoy et al., NeurIPS 2018)
# ══════════════════════════════════════════════════════════════════════════════

class EvidentialLoss(nn.Module):
    """
    Uncertainty-aware loss for the Dirichlet output head.

    Theory:
      Model outputs Dirichlet parameters α = (α_1, ..., α_K) for each sample.
      S = Σ_k α_k  (total evidence)
      p_hat_k = α_k / S  (expected class probability)

      MSE term:  Σ_k (y_k - p_hat_k)²   ← fit the one-hot target
      Variance term: Σ_k p_hat_k(1-p_hat_k)/S   ← penalise diffuse distributions
      KL regulariser: KL[Dir(ã) || Dir(1)]   ← pull non-evidence toward uniform

    annealing_step controls the weight of the KL term (increases over training).
    """
    def __init__(self, num_classes: int, annealing_step: int = 10):
        super().__init__()
        self.K = num_classes
        self.annealing_step = annealing_step

    def forward(self, alpha: torch.Tensor, targets: torch.Tensor,
                epoch: int) -> torch.Tensor:
        """
        alpha:   (B, K) Dirichlet params ≥ 1
        targets: (B,)   integer labels
        """
        K = self.K
        y = F.one_hot(targets, K).float()   # (B, K)
        S = alpha.sum(dim=-1, keepdim=True) # (B, 1)

        # MSE loss
        err = (y - alpha / S).pow(2)
        var = alpha / S * (1 - alpha / S) / (S + 1)
        mse_loss = (err + var).sum(dim=-1).mean()

        # KL regularisation (annealed)
        annealing_coef = min(1.0, epoch / self.annealing_step)
        alpha_tilde = y + (1 - y) * alpha   # remove evidence for correct class
        ones = torch.ones_like(alpha_tilde)
        kl = self._kl_dirichlet(alpha_tilde, ones)
        return mse_loss + annealing_coef * kl.mean()

    @staticmethod
    def _kl_dirichlet(alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        """KL divergence between Dir(alpha) and Dir(beta) for each sample."""
        sum_a = alpha.sum(-1)
        sum_b = beta.sum(-1)
        kl = (
            torch.lgamma(sum_a) - torch.lgamma(sum_b)
            - (torch.lgamma(alpha) - torch.lgamma(beta)).sum(-1)
            + ((alpha - beta) * (torch.digamma(alpha) - torch.digamma(sum_a.unsqueeze(-1)))).sum(-1)
        )
        return kl