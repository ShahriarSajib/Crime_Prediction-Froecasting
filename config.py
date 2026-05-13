"""
config.py — Central Configuration for Chicago Crime AI System
=============================================================
All hyperparameters, paths, and settings live here.
Modify this file to tune the system without touching model code.
"""

import os
import torch
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# ─────────────────────────────────────────────
# DEVICE
# ─────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 4 if torch.cuda.is_available() else 0
SEED = 42


# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
@dataclass
class PathConfig:
    raw_data:          str = "data/Chicago.csv"
    processed_data:    str = "data/processed.pkl"
    graph_data:        str = "data/graph.pt"
    checkpoints:       str = "checkpoints/"
    logs:              str = "logs/"
    results:           str = "results/"
    figures:           str = "results/figures/"
    shap_dir:          str = "results/shap/"

PATHS = PathConfig()
for p in [PATHS.checkpoints, PATHS.logs, PATHS.results, PATHS.figures, PATHS.shap_dir]:
    os.makedirs(p, exist_ok=True)


# ─────────────────────────────────────────────
# DATA CONFIG
# ─────────────────────────────────────────────
@dataclass
class DataConfig:
    # Column names
    target_col:         str   = "Primary Type"
    datetime_col:       str   = "Date"
    lat_col:            str   = "Latitude"
    lon_col:            str   = "Longitude"
    block_col:          str   = "Block"
    district_col:       str   = "District"
    community_col:      str   = "Community Area"
    beat_col:           str   = "Beat"
    ward_col:           str   = "Ward"
    iucr_col:           str   = "IUCR"
    location_desc_col:  str   = "Location Description"
    arrest_col:         str   = "Arrest"
    domestic_col:       str   = "Domestic"
    fbi_code_col:       str   = "FBI Code"

    # H3 spatial grid resolution (7 ≈ 1.2 km² hexagons; 8 ≈ 0.4 km²)
    h3_resolution:      int   = 8

    # Rolling window sizes (hours) for historical crime features
    rolling_windows:    List[int] = field(default_factory=lambda: [6, 24, 72, 168])

    # Train / val / test split ratios
    train_ratio:        float = 0.70
    val_ratio:          float = 0.15
    # test_ratio is implied: 1 - train - val

    # Minimum samples per class to keep in dataset
    min_class_samples:  int   = 20

    # Rare class threshold (fraction) for AGLUO
    rare_threshold:     float = 0.02

DATA = DataConfig()


# ─────────────────────────────────────────────
# IMBALANCED LEARNING CONFIG
# ─────────────────────────────────────────────
# FIX 1: Switch from AGLUO to FocalLoss.
# AGLUO's cGAN generates synthetic samples that confuse the model on
# majority classes (THEFT, BATTERY, ASSAULT). FocalLoss directly
# addresses imbalance at the loss level without distorting the
# feature distribution, and handles majority classes correctly.
@dataclass
class ImbalanceConfig:
    strategy:           str   = "FocalLoss"  # CHANGED: was "AGLUO"
    rare_threshold:     float = 0.02
    smote_k:            int   = 5
    adasyn_n_neighbors: int   = 5

    # cGAN (AGLUO) settings — kept for reference if switching back
    gan_latent_dim:     int   = 128
    gan_gen_hidden:     List[int] = field(default_factory=lambda: [256, 512, 256])
    gan_disc_hidden:    List[int] = field(default_factory=lambda: [256, 128])
    gan_lr:             float = 2e-4
    gan_beta1:          float = 0.5
    gan_epochs:         int   = 100
    gan_batch_size:     int   = 256
    cpu_gan_epochs:     int   = 10
    cpu_gan_batch_size: int   = 512
    uncertainty_thresh: float = 0.3

    # FIX 2: Increase focal gamma from 2.0 to 3.0.
    # gamma=2 was not penalising easy majority-class examples enough,
    # causing the model to memorise rare classes while ignoring common ones.
    # gamma=3 shifts more gradient weight onto hard/misclassified samples.
    focal_gamma:        float = 3.0          # CHANGED: was 2.0
    focal_alpha:        Optional[float] = None

IMBALANCE = ImbalanceConfig()


# ─────────────────────────────────────────────
# CRIME TYPE PREDICTION MODEL CONFIG (Task 1)
# ─────────────────────────────────────────────
@dataclass
class PredictionModelConfig:
    # Embedding dims for each categorical feature
    embed_dims: dict = field(default_factory=lambda: {
        "district":       16,
        "community_area": 32,
        "beat":           16,
        "ward":           16,
        "iucr":           64,   # CHANGED: was 32 — IUCR is the strongest predictor
        "location_desc":  48,   # CHANGED: was 32
        "fbi_code":       32,   # CHANGED: was 16 — FBI code groups crime types
        "h3_hex":         64,
    })

    # FIX 3: Larger transformer — the original d_model=256 with 4 layers was
    # underfitting given 26 crime classes with complex feature interactions.
    transformer_d_model:    int   = 384    # CHANGED: was 256
    transformer_nhead:      int   = 8
    transformer_layers:     int   = 6      # CHANGED: was 4
    transformer_ff_dim:     int   = 768    # CHANGED: was 512
    transformer_dropout:    float = 0.1

    # Spatial GAT — slightly larger hidden
    gat_hidden:             int   = 192    # CHANGED: was 128
    gat_heads:              int   = 4
    gat_layers:             int   = 3      # CHANGED: was 2
    gat_dropout:            float = 0.15   # CHANGED: was 0.2 (slight reduction)

    # FIX 4: Deeper fusion MLP with three hidden layers.
    # Two layers were not enough to disentangle 26 overlapping crime
    # type distributions from the fused spatiotemporal representation.
    fusion_hidden:          List[int] = field(default_factory=lambda: [768, 512, 256])  # CHANGED: was [512, 256]
    fusion_dropout:         float = 0.25   # CHANGED: was 0.3 (slight reduction to reduce underfitting)

    # FIX 5: More epochs and smaller LR.
    # 2 CPU epochs / 80 GPU epochs was insufficient.
    # The model stopped improving early because LR was too high —
    # it overshot the loss minimum for majority classes.
    batch_size:             int   = 256    # CHANGED: was 512 — smaller batches = better gradient signal for rare classes
    epochs:                 int   = 150    # CHANGED: was 80
    cpu_epochs:             int   = 5      # CHANGED: was 2
    lr:                     float = 3e-4   # CHANGED: was 1e-3 — lower LR for stable convergence
    weight_decay:           float = 2e-4   # CHANGED: was 1e-4 — more regularisation
    patience:               int   = 20     # CHANGED: was 10 — give more time before early stopping
    lr_scheduler:           str   = "cosine"
    warmup_epochs:          int   = 8      # CHANGED: was 5 — longer warmup for larger model
    grad_clip:              float = 0.5    # CHANGED: was 1.0 — tighter clipping for stability

    # FIX 6: Reduce label smoothing.
    # 0.1 was spreading probability mass onto wrong classes, making it
    # harder to distinguish between similar crime types.
    label_smoothing:        float = 0.05   # CHANGED: was 0.1

PRED_MODEL = PredictionModelConfig()


# ─────────────────────────────────────────────
# SPATIOTEMPORAL FORECASTING CONFIG (Task 2)
# ─────────────────────────────────────────────
@dataclass
class ForecastModelConfig:
    # Graph construction thresholds
    spatial_radius_km:      float = 2.0
    temporal_corr_thresh:   float = 0.6
    crime_sim_thresh:       float = 0.5

    # Prediction horizons in hours
    horizons:               List[int] = field(default_factory=lambda: [1, 24, 168])

    # Input sequence length (hours of history)
    seq_len:                int   = 24

    # Temporal Transformer
    t_d_model:              int   = 128
    t_nhead:                int   = 4
    t_layers:               int   = 3
    t_ff_dim:               int   = 256
    t_dropout:              float = 0.1

    # GNN spatial encoder
    gnn_hidden:             int   = 128
    gnn_layers:             int   = 3
    gnn_heads:              int   = 4

    evidential:             bool  = True

    # Training
    batch_size:             int   = 8
    cpu_batch_size:         int   = 1
    epochs:                 int   = 2
    cpu_epochs:             int   = 2
    lr:                     float = 5e-4
    weight_decay:           float = 1e-4
    patience:               int   = 8
    grad_clip:              float = 1.0

    # Loss weights
    lambda_focal:           float = 1.0
    lambda_evidential:      float = 0.5
    lambda_spatial:         float = 0.3

FORECAST_MODEL = ForecastModelConfig()


# ─────────────────────────────────────────────
# EXPLAINABILITY CONFIG
# ─────────────────────────────────────────────
@dataclass
class ExplainConfig:
    shap_background_samples: int = 200
    shap_explain_samples:    int = 500
    attention_layers:        List[str] = field(default_factory=lambda: ["transformer", "gat", "fusion"])

EXPLAIN = ExplainConfig()


# ─────────────────────────────────────────────
# LOGGING / TENSORBOARD
# ─────────────────────────────────────────────
@dataclass
class LogConfig:
    use_tensorboard:    bool = True
    log_every_n_steps:  int  = 10
    save_top_k:         int  = 3

LOGGING = LogConfig()