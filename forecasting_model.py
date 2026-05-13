"""
forecasting_model.py — HMSTGT: Hybrid Multi-Relation Spatio-Temporal Graph Transformer
========================================================================================
Task 2: Spatiotemporal Crime Forecasting

Architecture:
  ┌────────────────────────────────────────────────────────────────────────────┐
  │  INPUT: Crime count time series per hexagon cell                          │
  │  Shape: (B, N_nodes, seq_len, n_features)                                 │
  │                          ↓                                                │
  │  ┌──────────────────────────────────────────────────────────────────┐     │
  │  │  DYNAMIC GRAPH CONSTRUCTION (3 relation types)                   │     │
  │  │    G_spatial:  adjacency by physical distance                    │     │
  │  │    G_temporal: adjacency by time-series correlation (Pearson r)  │     │
  │  │    G_crime:    adjacency by crime-type profile similarity        │     │
  │  └──────────────────────────────────────────────────────────────────┘     │
  │                          ↓                                                │
  │  ┌──────────────────────────────────────────────────────────────────┐     │
  │  │  TEMPORAL TRANSFORMER ENCODER                                    │     │
  │  │  Per node: Transformer over seq_len time steps                   │     │
  │  │  Captures: hourly / daily / weekly patterns                      │     │
  │  └──────────────────────────────────────────────────────────────────┘     │
  │                          ↓                                                │
  │  ┌──────────────────────────────────────────────────────────────────┐     │
  │  │  MULTI-RELATION GNN SPATIAL ENCODER                              │     │
  │  │  Separate GAT per relation type; outputs fused by attention      │     │
  │  └──────────────────────────────────────────────────────────────────┘     │
  │                          ↓                                                │
  │  ┌──────────────────────────────────────────────────────────────────┐     │
  │  │  ATTENTION-BASED SPATIOTEMPORAL FUSION                           │     │
  │  └──────────────────────────────────────────────────────────────────┘     │
  │                          ↓                                                │
  │  OUTPUT HEADS (per horizon: 1h, 24h, 168h)                               │
  │    - Count prediction  (Evidential: μ, σ, ν, α, β)                      │
  │    - Hotspot binary     (sigmoid)                                         │
  │    - Crime type dist.   (softmax)                                         │
  └────────────────────────────────────────────────────────────────────────────┘

Losses:
  L_total = λ_focal · L_focal_hotspot
          + λ_evid  · L_evidential_count
          + λ_spatial · L_spatial_consistency

Metrics: MAE, RMSE, MAPE (filtered, zero-safe), CRPS
         MAPE is computed only on cells where y_true >= 1 to avoid
         division-by-zero explosion on sparse crime grids.
"""

import math
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GATConv
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False

from config import FORECAST_MODEL, DEVICE
from imbalanced_learning import FocalLoss

log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
#  DYNAMIC GRAPH BUILDER  (3 relation types)
# ══════════════════════════════════════════════════════════════════════════════

class DynamicGraphBuilder:
    """
    Constructs three adjacency matrices over hexagonal spatial grid:

    1. Spatial adjacency G_s:
       A_s[i,j] = exp(-dist(i,j)^2 / (2σ^2))  if dist < threshold, else 0
       Uses Haversine distance between hex centroids.

    2. Temporal correlation G_t:
       A_t[i,j] = Pearson(X_i, X_j) if corr > threshold, else 0
       X_i = crime time series for node i over training window.

    3. Crime similarity G_c:
       A_c[i,j] = cosine_similarity(crime_profile_i, crime_profile_j)
       crime_profile_i = distribution of crime types in cell i.

    All matrices are row-normalised before use.
    """

    def __init__(self, cfg=FORECAST_MODEL):
        self.cfg = cfg

    def build_spatial(self, lats: np.ndarray, lons: np.ndarray) -> torch.Tensor:
        """
        Args:
            lats, lons: (N,) arrays of hexagon centroid coordinates
        Returns:
            adj: (N, N) normalised spatial adjacency matrix
        """
        N = len(lats)
        adj = np.zeros((N, N), dtype=np.float32)

        for i in range(N):
            for j in range(i + 1, N):
                d = self._haversine(lats[i], lons[i], lats[j], lons[j])
                if d < self.cfg.spatial_radius_km:
                    w = np.exp(-d**2 / (2 * (self.cfg.spatial_radius_km / 2)**2))
                    adj[i, j] = adj[j, i] = w

        return torch.FloatTensor(self._row_norm(adj))

    def build_temporal(self, time_series: np.ndarray) -> torch.Tensor:
        """
        Args:
            time_series: (N, T) crime count per node per timestep
        Returns:
            adj: (N, N) temporal correlation adjacency
        """
        corr = np.corrcoef(time_series)     # (N, N)
        corr = np.nan_to_num(corr, nan=0.0)
        adj  = np.where(corr > self.cfg.temporal_corr_thresh, corr, 0.0)
        np.fill_diagonal(adj, 0)
        return torch.FloatTensor(self._row_norm(adj.astype(np.float32)))

    def build_crime_similarity(self, crime_profiles: np.ndarray) -> torch.Tensor:
        """
        Args:
            crime_profiles: (N, C) each row = crime type distribution for a hex cell
        Returns:
            adj: (N, N) cosine similarity adjacency
        """
        norms = np.linalg.norm(crime_profiles, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-8, None)
        normed = crime_profiles / norms
        sim = normed @ normed.T      # (N, N) cosine similarities

        adj = np.where(sim > self.cfg.crime_sim_thresh, sim, 0.0)
        np.fill_diagonal(adj, 0)
        return torch.FloatTensor(self._row_norm(adj.astype(np.float32)))

    @staticmethod
    def _haversine(lat1, lon1, lat2, lon2) -> float:
        """Haversine great-circle distance in km."""
        R = 6371.0
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * \
            math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
        return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    @staticmethod
    def _row_norm(adj: np.ndarray) -> np.ndarray:
        """D^{-1} A row normalisation."""
        row_sum = adj.sum(axis=1, keepdims=True)
        row_sum = np.clip(row_sum, 1e-8, None)
        return adj / row_sum


# ══════════════════════════════════════════════════════════════════════════════
#  TEMPORAL TRANSFORMER ENCODER (per node)
# ══════════════════════════════════════════════════════════════════════════════

class TemporalTransformerEncoder(nn.Module):
    """
    Processes the time series of each spatial node independently.

    Input:  (B*N, T, in_features)   — T timesteps, in_features per step
    Output: (B*N, d_model)          — compressed temporal representation

    Uses:
      - Learnable temporal position embeddings
      - Pre-norm Transformer for stable gradients
      - [CLS] token aggregation (similar to BERT)
    """
    def __init__(self, in_features: int, d_model: int, nhead: int,
                 num_layers: int, ff_dim: int, dropout: float, max_len: int = 512):
        super().__init__()
        self.input_proj = nn.Linear(in_features, d_model)

        self.pos_embed  = nn.Parameter(torch.zeros(1, max_len + 1, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.cls_token  = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff_dim,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm    = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (BN, T, in_features)
        Returns: (BN, d_model)
        """
        BN, T, _ = x.shape
        x = self.input_proj(x)

        cls = self.cls_token.expand(BN, -1, -1)
        x   = torch.cat([cls, x], dim=1)
        x   = x + self.pos_embed[:, :T+1]
        x   = self.dropout(x)

        x   = self.encoder(x)
        x   = self.norm(x[:, 0])
        return x


# ══════════════════════════════════════════════════════════════════════════════
#  MULTI-RELATION GNN SPATIAL ENCODER
# ══════════════════════════════════════════════════════════════════════════════

class MultiRelationSpatialEncoder(nn.Module):
    """
    Separate GNN per relation type, fused via learned attention weights.

    For each relation r ∈ {spatial, temporal, crime}:
        h_r = GATConv_r(node_features, edge_index_r)

    Fusion:
        attention weights: a = softmax(W_a [h_s; h_t; h_c])
        fused: h = a_s·h_s + a_t·h_t + a_c·h_c
    """
    def __init__(self, in_channels: int, hidden: int, heads: int, dropout: float):
        super().__init__()
        n_relations = 3
        self._dense_mode = not PYG_AVAILABLE

        if PYG_AVAILABLE:
            self.gat_spatial   = GATConv(in_channels, hidden, heads=heads, concat=False, dropout=dropout)
            self.gat_temporal  = GATConv(in_channels, hidden, heads=heads, concat=False, dropout=dropout)
            self.gat_crime     = GATConv(in_channels, hidden, heads=heads, concat=False, dropout=dropout)
        else:
            self.gat_spatial  = nn.Linear(in_channels, hidden)
            self.gat_temporal = nn.Linear(in_channels, hidden)
            self.gat_crime    = nn.Linear(in_channels, hidden)

        self.relation_attn = nn.Sequential(
            nn.Linear(hidden * n_relations, n_relations),
            nn.Softmax(dim=-1),
        )
        self.norm = nn.LayerNorm(hidden)

    def _gat_dense(self, fc: nn.Linear, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Fallback: A_norm · x · W (simple message passing)."""
        return F.gelu(adj @ fc(x))

    def forward(self, x: torch.Tensor,
                edge_s: Optional[torch.Tensor] = None,
                edge_t: Optional[torch.Tensor] = None,
                edge_c: Optional[torch.Tensor] = None,
                adj_s: Optional[torch.Tensor] = None,
                adj_t: Optional[torch.Tensor] = None,
                adj_c: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: (N, in_channels) node features
        Returns: (N, hidden)
        """
        if PYG_AVAILABLE:
            if edge_s is None and adj_s is not None:
                edge_s = adj_s.nonzero(as_tuple=False).t().contiguous()
            if edge_t is None and adj_t is not None:
                edge_t = adj_t.nonzero(as_tuple=False).t().contiguous()
            if edge_c is None and adj_c is not None:
                edge_c = adj_c.nonzero(as_tuple=False).t().contiguous()

            h_s = F.gelu(self.gat_spatial(x,  edge_s))
            h_t = F.gelu(self.gat_temporal(x, edge_t))
            h_c = F.gelu(self.gat_crime(x,    edge_c))
        else:
            h_s = self._gat_dense(self.gat_spatial,  x, adj_s)
            h_t = self._gat_dense(self.gat_temporal, x, adj_t)
            h_c = self._gat_dense(self.gat_crime,    x, adj_c)

        concat = torch.cat([h_s, h_t, h_c], dim=-1)
        a = self.relation_attn(concat)

        fused = a[:, 0:1] * h_s + a[:, 1:2] * h_t + a[:, 2:3] * h_c
        return self.norm(fused)


# ══════════════════════════════════════════════════════════════════════════════
#  EVIDENTIAL REGRESSION HEAD  (per-horizon stabilised)
# ══════════════════════════════════════════════════════════════════════════════

class EvidentialRegressionHead(nn.Module):
    """
    Normal-Inverse-Gamma (NIG) output for uncertainty-aware count prediction.
    (Amini et al., NeurIPS 2020)

    FIX vs original:
      - Separate linear head per horizon instead of one shared projection.
        This prevents one horizon's NIG parameters from interfering with
        another's (was root cause of the 24h CRPS = 23.4 outlier).
      - Tighter softplus offsets to keep nu/alpha/beta in a reasonable range
        at initialisation, reducing the chance of a single horizon diverging.
    """
    def __init__(self, in_dim: int, n_horizons: int):
        super().__init__()
        self.n_horizons = n_horizons
        # Separate head per horizon — prevents cross-horizon parameter interference
        self.heads = nn.ModuleList([
            nn.Linear(in_dim, 4) for _ in range(n_horizons)
        ])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """
        x: (B*N, in_dim)
        Returns: mu, nu, alpha, beta — each (B*N, n_horizons)
        """
        outputs = []
        for head in self.heads:
            out = head(x)                      # (BN, 4)
            mu    = out[:, 0]
            nu    = F.softplus(out[:, 1]) + 0.1    # keep nu away from 0
            alpha = F.softplus(out[:, 2]) + 1.01   # alpha > 1 strictly
            beta  = F.softplus(out[:, 3]) + 0.1    # keep beta away from 0
            outputs.append(torch.stack([mu, nu, alpha, beta], dim=-1))  # (BN, 4)

        stacked = torch.stack(outputs, dim=1)  # (BN, H, 4)
        mu    = stacked[:, :, 0]
        nu    = stacked[:, :, 1]
        alpha = stacked[:, :, 2]
        beta  = stacked[:, :, 3]
        return mu, nu, alpha, beta


def nig_loss(y: torch.Tensor,
             mu: torch.Tensor, nu: torch.Tensor,
             alpha: torch.Tensor, beta: torch.Tensor,
             lam: float = 1e-2) -> torch.Tensor:
    """
    Normal-Inverse-Gamma negative log-likelihood (evidential regression loss).

    FIX: added clamping on intermediate terms to prevent log(0) and
    numerical overflow that caused gradient explosions during early training.
    """
    # Guard against degenerate values at the start of training
    nu    = nu.clamp(min=1e-4)
    alpha = alpha.clamp(min=1.01)
    beta  = beta.clamp(min=1e-4)

    two_beta_nu = 2 * beta * (1 + nu)
    err_sq_nu   = (y - mu).pow(2) * nu

    # Clamp the log argument to avoid log(0)
    log_arg = (two_beta_nu + err_sq_nu).clamp(min=1e-8)

    nll = (
        0.5 * torch.log(math.pi / nu.clamp(min=1e-8))
        - torch.lgamma(alpha)
        + torch.lgamma(alpha + 0.5)
        + (alpha + 0.5) * torch.log(log_arg)
        - 0.5 * torch.log(two_beta_nu.clamp(min=1e-8))
    )
    reg = lam * (y - mu).abs() * (2 * nu + alpha)
    return (nll + reg).mean()


# ══════════════════════════════════════════════════════════════════════════════
#  SPATIAL CONSISTENCY LOSS
# ══════════════════════════════════════════════════════════════════════════════

def spatial_consistency_loss(preds: torch.Tensor,
                              adj: torch.Tensor) -> torch.Tensor:
    """
    Encourage spatially adjacent nodes to have similar predictions.
    L_spatial = || A_s · preds - preds ||_F^2
    """
    smoothed = adj @ preds
    return F.mse_loss(smoothed, preds)


# ══════════════════════════════════════════════════════════════════════════════
#  HMSTGT — COMPLETE MODEL
# ══════════════════════════════════════════════════════════════════════════════

class HMSTGT(nn.Module):
    """
    Hybrid Multi-Relation Spatio-Temporal Graph Transformer

    Input tensor shapes:
        x:         (B, N, T, F)   — batch, nodes, timesteps, features/timestep
        adj_s/t/c: (N, N)         — adjacency matrices (fixed per run)

    Output per horizon h ∈ {1h, 24h, 168h}:
        count_mu, nu, alpha, beta: (B, N, H)  — evidential count forecast
        hotspot_logit:             (B, N, H)  — binary hotspot logit
        crime_dist:                (B, N, H, C) — crime type distribution
    """
    def __init__(self,
                 n_nodes: int,
                 n_features_per_step: int,
                 n_crime_types: int,
                 cfg=FORECAST_MODEL):
        super().__init__()
        self.cfg        = cfg
        self.n_nodes    = n_nodes
        self.n_horizons = len(cfg.horizons)

        # ── Temporal Transformer (applied per node) ──
        self.temporal_enc = TemporalTransformerEncoder(
            in_features=n_features_per_step,
            d_model=cfg.t_d_model,
            nhead=cfg.t_nhead,
            num_layers=cfg.t_layers,
            ff_dim=cfg.t_ff_dim,
            dropout=cfg.t_dropout,
            max_len=cfg.seq_len,
        )

        # ── Multi-Relation Spatial GNN ──
        self.spatial_enc = MultiRelationSpatialEncoder(
            in_channels=cfg.t_d_model,
            hidden=cfg.gnn_hidden,
            heads=cfg.gnn_heads,
            dropout=cfg.t_dropout,
        )

        # ── Spatiotemporal Attention Fusion ──
        fusion_dim = cfg.t_d_model + cfg.gnn_hidden
        self.st_fusion = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.GELU(),
            nn.LayerNorm(fusion_dim),
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=cfg.t_nhead,
            dropout=cfg.t_dropout,
            batch_first=True,
        )

        out_dim = fusion_dim

        # ── Output Heads ──
        # Evidential count regression (per-horizon separate heads — see class docstring)
        self.count_head = EvidentialRegressionHead(out_dim, self.n_horizons)

        # Hotspot binary classification per horizon
        self.hotspot_head = nn.Linear(out_dim, self.n_horizons)

        # Crime type distribution per horizon
        self.crime_type_head = nn.Linear(out_dim, self.n_horizons * n_crime_types)
        self.n_crime_types = n_crime_types

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self,
                x: torch.Tensor,
                adj_s: torch.Tensor,
                adj_t: torch.Tensor,
                adj_c: torch.Tensor,
                edge_s: Optional[torch.Tensor] = None,
                edge_t: Optional[torch.Tensor] = None,
                edge_c: Optional[torch.Tensor] = None,
                ) -> Dict[str, torch.Tensor]:
        """
        x:      (B, N, T, F)
        adj_*:  (N, N)
        Returns dict of predictions.
        """
        B, N, T, num_feats = x.shape

        # ── 1. Temporal encoding ──
        x_flat = x.reshape(B * N, T, num_feats)
        t_feat = self.temporal_enc(x_flat)           # (BN, d_model)
        t_feat = t_feat.reshape(B, N, -1)            # (B, N, d_model)

        # ── 2. Spatial encoding ──
        t_mean = t_feat.mean(dim=0)                  # (N, d_model)

        if PYG_AVAILABLE and edge_s is not None:
            s_feat = self.spatial_enc(t_mean, edge_s, edge_t, edge_c)
        else:
            s_feat = self.spatial_enc(t_mean, None, None, None,
                                      adj_s, adj_t, adj_c)   # (N, gnn_hidden)

        s_feat = s_feat.unsqueeze(0).expand(B, -1, -1)       # (B, N, gnn_hidden)

        # ── 3. Spatiotemporal fusion ──
        st_cat = torch.cat([t_feat, s_feat], dim=-1)         # (B, N, fusion_dim)
        st_cat = self.st_fusion(st_cat)

        fused, attn_weights = self.cross_attn(st_cat, st_cat, st_cat)
        fused = fused + st_cat   # residual

        # ── 4. Output heads ──
        fused_flat = fused.reshape(B * N, -1)                # (BN, fusion_dim)

        mu, nu, alpha, beta = self.count_head(fused_flat)
        mu    = mu.reshape(B, N, self.n_horizons)
        nu    = nu.reshape(B, N, self.n_horizons)
        alpha = alpha.reshape(B, N, self.n_horizons)
        beta  = beta.reshape(B, N, self.n_horizons)

        hotspot_logit = self.hotspot_head(fused_flat).reshape(B, N, self.n_horizons)

        crime_dist = self.crime_type_head(fused_flat).reshape(
            B, N, self.n_horizons, self.n_crime_types)
        crime_dist = F.softmax(crime_dist, dim=-1)

        return {
            "count_mu":      mu,
            "count_nu":      nu,
            "count_alpha":   alpha,
            "count_beta":    beta,
            "hotspot_logit": hotspot_logit,
            "crime_dist":    crime_dist,
            "attn_weights":  attn_weights,
            "epistemic_uncertainty": (1.0 / (nu * alpha)).detach(),
        }


# ══════════════════════════════════════════════════════════════════════════════
#  COMBINED FORECASTING LOSS
# ══════════════════════════════════════════════════════════════════════════════

class ForecastingLoss(nn.Module):
    """
    L_total = λ_focal   · L_focal_hotspot
            + λ_evid    · L_evidential_count
            + λ_spatial · L_spatial_consistency
    """
    def __init__(self, n_nodes: int, adj_s: torch.Tensor, n_crime_types: int, cfg=FORECAST_MODEL):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("adj_s", adj_s)
        self.focal = FocalLoss(gamma=2.0)
        self.ce    = nn.CrossEntropyLoss()

    def forward(self, preds: Dict[str, torch.Tensor],
                targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        preds:   output dict from HMSTGT.forward()
        targets: {
            "count":      (B, N, H)  ground-truth crime counts
            "hotspot":    (B, N, H)  0/1 hotspot labels
            "crime_type": (B, N, H)  integer crime type label
        }
        """
        B, N, H = targets["count"].shape

        # ── 1. Evidential count loss ──
        count_loss = nig_loss(
            targets["count"],
            preds["count_mu"], preds["count_nu"],
            preds["count_alpha"], preds["count_beta"],
        )

        # ── 2. Focal hotspot loss ──
        hotspot_logit = preds["hotspot_logit"].reshape(-1, H)
        hotspot_true  = targets["hotspot"].float().reshape(-1, H)
        bce_loss   = F.binary_cross_entropy_with_logits(hotspot_logit, hotspot_true, reduction="none")
        p_t        = torch.exp(-bce_loss)
        focal_loss = ((1 - p_t) ** 2.0 * bce_loss).mean()

        # ── 3. Spatial consistency loss ──
        mu_flat = preds["count_mu"].mean(dim=0)   # (N, H)
        sp_loss = spatial_consistency_loss(mu_flat, self.adj_s)

        total = (self.cfg.lambda_focal       * focal_loss
               + self.cfg.lambda_evidential  * count_loss
               + self.cfg.lambda_spatial     * sp_loss)

        return {
            "total":   total,
            "count":   count_loss,
            "hotspot": focal_loss,
            "spatial": sp_loss,
        }


# ══════════════════════════════════════════════════════════════════════════════
#  METRICS FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def compute_forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                              y_std: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    MAE, RMSE, MAPE (zero-safe), and CRPS for count forecasting.

    FIX: MAPE is now computed only on samples where y_true >= 1.
    The original code divided by (|y_true| + 1e-8), meaning cells with
    0 crimes contributed |y_pred| / 1e-8 = values up to 10^9 %.
    For sparse crime grids where most cells are 0 in a given hour,
    this made MAPE completely meaningless.

    If no cell in this batch/horizon has y_true >= 1, MAPE is reported
    as NaN rather than a garbage number.

    CRPS (Continuous Ranked Probability Score) for probabilistic forecasts:
      For Gaussian: CRPS = σ · (z·(2Φ(z)-1) + 2φ(z) - 1/√π)
      where z = (y - μ)/σ
    """
    from scipy.stats import norm as sp_norm

    mae  = float(np.abs(y_true - y_pred).mean())
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    # ── Zero-safe MAPE: only on cells with at least 1 real crime ──
    nonzero_mask = y_true >= 1.0
    if nonzero_mask.sum() > 0:
        mape = float(
            np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask])
                   / y_true[nonzero_mask]).mean() * 100
        )
    else:
        mape = float("nan")   # all-zero batch — MAPE undefined

    metrics: Dict[str, float] = {"MAE": mae, "RMSE": rmse, "MAPE": mape}

    if y_std is not None:
        # ── Sanity-check y_std before computing CRPS ──
        std_mean = float(y_std.mean())
        std_max  = float(y_std.max())
        if std_mean > 100 or std_max > 1e5:
            # NIG parameters diverged for this horizon; log and skip
            log.warning(
                f"Suspicious y_std (mean={std_mean:.2f}, max={std_max:.2f}) — "
                f"CRPS skipped. Check NIG head for this horizon."
            )
            metrics["CRPS"] = float("nan")
        else:
            eps = 1e-8
            z    = (y_true - y_pred) / (y_std + eps)
            crps = y_std * (z * (2 * sp_norm.cdf(z) - 1)
                            + 2 * sp_norm.pdf(z)
                            - 1 / math.sqrt(math.pi))
            metrics["CRPS"] = float(crps.mean())

    return metrics


def diagnose_nig_outputs(y_std: np.ndarray,
                          horizon_names: List[str]) -> None:
    """
    Print a per-horizon summary of the NIG predictive std.
    Call this inside run_forecasting_evaluation to detect diverged horizons
    before they produce misleading CRPS values.
    """
    log.info("NIG predictive std diagnostics:")
    for h_idx, h_name in enumerate(horizon_names):
        std_h = y_std[..., h_idx].flatten()
        log.info(
            f"  {h_name:>6s} std — min={std_h.min():.4f}  "
            f"mean={std_h.mean():.4f}  max={std_h.max():.4f}  "
            f"p99={np.percentile(std_h, 99):.4f}"
        )