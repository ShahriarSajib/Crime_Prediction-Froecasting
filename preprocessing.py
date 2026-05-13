"""
preprocessing.py — Complete Data Preprocessing Pipeline
========================================================
Steps:
  1. Load & clean raw CSV
  2. Parse datetime → temporal features
  3. Encode categoricals (LabelEncoder + vocabs for embeddings)
  4. Normalise numerics
  5. Build H3 hexagon grid (spatial bins)
  6. Create rolling historical crime features
  7. Stratified time-aware train/val/test split
  8. Serialize processed artefacts

Run standalone:
    python preprocessing.py --raw data/raw_crimes.csv --out data/processed.pkl
"""

import argparse
import logging
import os
import pickle
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# Optional: h3 for hexagonal spatial binning
try:
    import h3
    H3_AVAILABLE = True
except ImportError:
    H3_AVAILABLE = False
    warnings.warn("h3 library not found. pip install h3. Falling back to grid binning.")

from config import DATA, PATHS, SEED

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
#  1. LOAD & BASIC CLEANING
# ══════════════════════════════════════════════════════════════════════════════

def load_and_clean(path: str) -> pd.DataFrame:
    """
    Load CSV, drop critical-missing rows, fix dtypes.
    """
    log.info(f"Loading data from {path}")
    df = pd.read_csv(path, low_memory=False)
    log.info(f"Raw shape: {df.shape}")

    # ── Drop rows missing essential coordinates or target ──
    essential = [DATA.lat_col, DATA.lon_col, DATA.target_col, DATA.datetime_col]
    before = len(df)
    df.dropna(subset=essential, inplace=True)
    log.info(f"Dropped {before - len(df)} rows missing essential columns")

    # ── Boolean columns ──
    for col in [DATA.arrest_col, DATA.domestic_col]:
        df[col] = df[col].map({"true": 1, "false": 0, True: 1, False: 0}).fillna(0).astype(int)

    # ── Cast coordinates to float ──
    df[DATA.lat_col] = pd.to_numeric(df[DATA.lat_col], errors="coerce")
    df[DATA.lon_col] = pd.to_numeric(df[DATA.lon_col], errors="coerce")
    df.dropna(subset=[DATA.lat_col, DATA.lon_col], inplace=True)

    # ── Remove invalid coordinates (Chicago approx. bounds) ──
    df = df[
        (df[DATA.lat_col].between(41.6, 42.1)) &
        (df[DATA.lon_col].between(-87.95, -87.5))
    ]

    # ── Drop rare primary types ──
    type_counts = df[DATA.target_col].value_counts()
    valid_types = type_counts[type_counts >= DATA.min_class_samples].index
    before = len(df)
    df = df[df[DATA.target_col].isin(valid_types)]
    log.info(f"Removed {before - len(df)} rows from rare crime types. Classes remaining: {len(valid_types)}")

    # ── Fill remaining categoricals ──
    cat_cols = [DATA.district_col, DATA.community_col, DATA.beat_col,
                DATA.ward_col, DATA.iucr_col, DATA.location_desc_col, DATA.fbi_code_col]
    for c in cat_cols:
        if c in df.columns:
            df[c] = df[c].fillna("UNKNOWN").astype(str)

    df.reset_index(drop=True, inplace=True)
    log.info(f"Cleaned shape: {df.shape}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  2. TEMPORAL FEATURES
# ══════════════════════════════════════════════════════════════════════════════

SEASON_MAP = {12: "winter", 1: "winter", 2: "winter",
              3: "spring",  4: "spring",  5: "spring",
              6: "summer",  7: "summer",  8: "summer",
              9: "fall",   10: "fall",   11: "fall"}

def extract_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse datetime column and derive rich temporal features.

    Features created:
      - hour, minute (raw)
      - weekday (0=Monday … 6=Sunday)
      - month, year, day_of_year
      - is_weekend (bool)
      - season (categorical: winter/spring/summer/fall)
      - hour_sin, hour_cos  ← cyclic encoding to capture periodicity
      - weekday_sin, weekday_cos
      - month_sin, month_cos
      - time_of_day bucket (night/morning/afternoon/evening)
      - unix_timestamp (for ordering)
    """
    log.info("Extracting temporal features …")
    dt = pd.to_datetime(df[DATA.datetime_col], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    df["_dt"] = dt
    df.dropna(subset=["_dt"], inplace=True)

    df["hour"]         = dt.dt.hour
    df["minute"]       = dt.dt.minute
    df["weekday"]      = dt.dt.weekday
    df["month"]        = dt.dt.month
    df["year"]         = dt.dt.year
    df["day_of_year"]  = dt.dt.dayofyear

    df["is_weekend"]   = (df["weekday"] >= 5).astype(int)
    df["season"]       = df["month"].map(SEASON_MAP)

    # ── Cyclic encoding preserves continuity at boundaries ──
    # sin/cos of hour: hour 23 and hour 0 are adjacent in the cycle
    df["hour_sin"]     = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"]     = np.cos(2 * np.pi * df["hour"] / 24)
    df["weekday_sin"]  = np.sin(2 * np.pi * df["weekday"] / 7)
    df["weekday_cos"]  = np.cos(2 * np.pi * df["weekday"] / 7)
    df["month_sin"]    = np.sin(2 * np.pi * (df["month"] - 1) / 12)
    df["month_cos"]    = np.cos(2 * np.pi * (df["month"] - 1) / 12)

    # ── Time of day bucket ──
    def _tod(h):
        if 0 <= h < 6:   return "night"
        if 6 <= h < 12:  return "morning"
        if 12 <= h < 18: return "afternoon"
        return "evening"
    df["time_of_day"]  = df["hour"].apply(_tod)

    df["unix_ts"]      = (dt - pd.Timestamp("1970-01-01")).dt.total_seconds().astype(np.int64)  # seconds since epoch

    df.sort_values("unix_ts", inplace=True)
    df.reset_index(drop=True, inplace=True)
    log.info("Temporal features extracted.")
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  3. H3 HEXAGONAL SPATIAL BINNING
# ══════════════════════════════════════════════════════════════════════════════

def add_h3_features(df: pd.DataFrame, resolution: int = DATA.h3_resolution) -> pd.DataFrame:
    """
    Assign each crime to an H3 hexagon cell at the given resolution.
    Resolution 8 ≈ 0.74 km² per cell — good urban granularity.

    If h3 is not installed, falls back to a lat/lon grid bin.
    """
    log.info("Computing H3 spatial hexagons …")

    if H3_AVAILABLE:
        # h3-py v4 renamed geo_to_h3 → latlng_to_cell; fall back to old name for v3
        _h3_fn = getattr(h3, "latlng_to_cell", None) or h3.geo_to_h3
        df["h3_hex"] = df.apply(
            lambda r: _h3_fn(r[DATA.lat_col], r[DATA.lon_col], resolution),
            axis=1
        )
    else:
        # Fallback: discretise lat/lon into 0.01° bins (~1 km)
        lat_bins = (df[DATA.lat_col] * 100).round().astype(int)
        lon_bins = (df[DATA.lon_col] * 100).round().astype(int)
        df["h3_hex"] = lat_bins.astype(str) + "_" + lon_bins.astype(str)

    n_cells = df["h3_hex"].nunique()
    log.info(f"Spatial grid: {n_cells} unique hexagon cells at H3 resolution {resolution}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  4. ROLLING HISTORICAL CRIME FEATURES
# ══════════════════════════════════════════════════════════════════════════════

def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each crime record, count how many crimes occurred in the same
    hexagon cell within the previous W hours (for each window W).

    This gives the model a local crime density signal per spatio-temporal context.

    Algorithm (efficient using sorted timestamps):
      - Sort by unix_ts
      - For each row i and window W:
          count incidents in same hex where ts ∈ (ts_i - W*3600, ts_i)
    """
    log.info("Computing rolling crime count features …")

    df = df.sort_values("unix_ts").reset_index(drop=True)
    ts_arr  = df["unix_ts"].values
    hex_arr = df["h3_hex"].values

    for window_hours in DATA.rolling_windows:
        col_name = f"crimes_past_{window_hours}h"
        window_sec = window_hours * 3600
        counts = np.zeros(len(df), dtype=np.int32)

        # Build index by hex → sorted ts indices for fast lookup
        from collections import defaultdict
        hex_to_indices = defaultdict(list)
        for idx, hex_id in enumerate(hex_arr):
            hex_to_indices[hex_id].append(idx)

        import bisect
        for hex_id, indices in hex_to_indices.items():
            ts_sub = ts_arr[indices]   # already sorted since df is sorted
            for pos, orig_idx in enumerate(indices):
                t = ts_sub[pos]
                lo = bisect.bisect_left(ts_sub, t - window_sec)
                # Exclude self (the current crime at exactly t)
                count = pos - lo   # crimes strictly before t in window
                counts[orig_idx] = count

        df[col_name] = counts
        log.info(f"  Window {window_hours}h: mean={counts.mean():.2f}, max={counts.max()}")

    return df


# ══════════════════════════════════════════════════════════════════════════════
#  5. CATEGORICAL ENCODING
# ══════════════════════════════════════════════════════════════════════════════

def encode_categoricals(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    Label-encode every categorical feature used in embedding layers.
    Returns df with integer codes + vocab sizes for embedding table init.

    We use integer codes (0-indexed) so PyTorch nn.Embedding can index them.
    Unknown values at inference get mapped to 0 (reserved UNK token).
    """
    log.info("Encoding categorical features …")
    encoders: Dict[str, LabelEncoder] = {}
    vocab_sizes: Dict[str, int] = {}

    cat_features = [
        DATA.district_col,
        DATA.community_col,
        DATA.beat_col,
        DATA.ward_col,
        DATA.iucr_col,
        DATA.location_desc_col,
        DATA.fbi_code_col,
        "h3_hex",
        "season",
        "time_of_day",
    ]

    for col in cat_features:
        if col not in df.columns:
            continue
        le = LabelEncoder()
        # Reserve 0 for UNK: shift encoded values by 1
        df[col + "_enc"] = le.fit_transform(df[col].astype(str)) + 1
        encoders[col] = le
        vocab_sizes[col] = len(le.classes_) + 1   # +1 for UNK at index 0
        log.info(f"  {col}: {vocab_sizes[col]} unique values")

    # ── Target label encoding ──
    target_le = LabelEncoder()
    df["label"] = target_le.fit_transform(df[DATA.target_col])
    encoders["target"] = target_le
    vocab_sizes["num_classes"] = len(target_le.classes_)
    log.info(f"  Target (crime type): {vocab_sizes['num_classes']} classes")

    return df, {"encoders": encoders, "vocab_sizes": vocab_sizes}


# ══════════════════════════════════════════════════════════════════════════════
#  6. NUMERIC NORMALISATION
# ══════════════════════════════════════════════════════════════════════════════

def normalise_numerics(df: pd.DataFrame) -> Tuple[pd.DataFrame, StandardScaler]:
    """
    Standardise (zero-mean, unit-variance) all continuous numerical features.
    """
    numeric_cols = (
        [DATA.lat_col, DATA.lon_col,
         "hour_sin", "hour_cos",
         "weekday_sin", "weekday_cos",
         "month_sin", "month_cos",
         DATA.arrest_col, DATA.domestic_col,
         "is_weekend"]
        + [f"crimes_past_{w}h" for w in DATA.rolling_windows]
    )
    numeric_cols = [c for c in numeric_cols if c in df.columns]

    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    log.info(f"Normalised {len(numeric_cols)} numeric features.")
    return df, scaler


# ══════════════════════════════════════════════════════════════════════════════
#  7. TRAIN / VAL / TEST SPLIT (time-aware)
# ══════════════════════════════════════════════════════════════════════════════

def temporal_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split by time to prevent data leakage:
      - Train: earliest 70% of timeline
      - Val:   next 15%
      - Test:  final 15%
    This mirrors real deployment: the model is trained on past data and
    evaluated on future data it has never seen.
    """
    n = len(df)
    train_end = int(n * DATA.train_ratio)
    val_end   = int(n * (DATA.train_ratio + DATA.val_ratio))

    train = df.iloc[:train_end].copy()
    val   = df.iloc[train_end:val_end].copy()
    test  = df.iloc[val_end:].copy()

    log.info(f"Split → Train: {len(train):,}  Val: {len(val):,}  Test: {len(test):,}")
    return train, val, test


# ══════════════════════════════════════════════════════════════════════════════
#  8. FEATURE COLUMNS REGISTRY
# ══════════════════════════════════════════════════════════════════════════════

def get_feature_cols() -> Dict[str, List[str]]:
    """
    Returns the lists of feature columns used by each model component.
    """
    embedding_cols = [
        DATA.district_col + "_enc",
        DATA.community_col + "_enc",
        DATA.beat_col + "_enc",
        DATA.ward_col + "_enc",
        DATA.iucr_col + "_enc",
        DATA.location_desc_col + "_enc",
        DATA.fbi_code_col + "_enc",
        "h3_hex_enc",
        "season_enc",
        "time_of_day_enc",
    ]

    numeric_cols = (
        [DATA.lat_col, DATA.lon_col,
         "hour_sin", "hour_cos",
         "weekday_sin", "weekday_cos",
         "month_sin", "month_cos",
         DATA.arrest_col, DATA.domestic_col,
         "is_weekend"]
        + [f"crimes_past_{w}h" for w in DATA.rolling_windows]
    )

    return {"embedding": embedding_cols, "numeric": numeric_cols}


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_preprocessing(raw_path: str, out_path: str) -> Dict:
    """
    Full preprocessing pipeline. Returns and serialises a dict with:
      - train_df, val_df, test_df
      - encoders, vocab_sizes
      - scaler
      - feature_cols
    """
    df = load_and_clean(raw_path)
    df = extract_temporal_features(df)
    df = add_h3_features(df)
    df = add_rolling_features(df)
    df, enc_info = encode_categoricals(df)
    df, scaler   = normalise_numerics(df)
    train, val, test = temporal_split(df)
    feat_cols = get_feature_cols()

    artifact = {
        "train_df":    train,
        "val_df":      val,
        "test_df":     test,
        "encoders":    enc_info["encoders"],
        "vocab_sizes": enc_info["vocab_sizes"],
        "scaler":      scaler,
        "feature_cols": feat_cols,
        "full_df":     df,
    }

    with open(out_path, "wb") as f:
        pickle.dump(artifact, f)
    log.info(f"Saved processed artefacts → {out_path}")
    return artifact


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=PATHS.raw_data)
    parser.add_argument("--out", default=PATHS.processed_data)
    args = parser.parse_args()
    run_preprocessing(args.raw, args.out)