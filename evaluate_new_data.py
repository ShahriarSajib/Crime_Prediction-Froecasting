
import os
import pickle
import logging
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from config import DEVICE, PATHS, DATA
from preprocessing import load_and_clean, extract_temporal_features, add_h3_features, add_rolling_features
from model import HybridCrimePredictionModel
from train import CrimeTypeDataset, cat_collate_fn
from evaluation import run_full_evaluation, _pick_best_checkpoint

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

def apply_existing_encoders(df, encoders):
    log.info("Applying existing categorical encoders...")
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
        le = encoders[col]
        # Create a mapping dictionary for speed
        mapping = {cls: idx + 1 for idx, cls in enumerate(le.classes_)}
        df[col + "_enc"] = df[col].astype(str).map(mapping).fillna(0).astype(int)
        log.info(f"  {col} encoded.")

    # Target encoding
    target_le = encoders["target"]
    target_mapping = {cls: idx for idx, cls in enumerate(target_le.classes_)}
    df["label"] = df[DATA.target_col].map(target_mapping).fillna(-1).astype(int)
    return df

def main():
    new_data_path = r"D:\Chicago Crime\data\Crimes_-_2001_to_Present_20260513.csv"
    artifact_path = PATHS.processed_data # data/processed.pkl
    
    log.info(f"Loading artifact from {artifact_path}...")
    with open(artifact_path, "rb") as f:
        artifact = pickle.load(f)
    
    encoders = artifact["encoders"]
    scaler = artifact["scaler"]
    feat_cols = artifact["feature_cols"]
    vocab = artifact["vocab_sizes"]
    
    # Load and clean new data
    df = load_and_clean(new_data_path)
    df = extract_temporal_features(df)
    df = add_h3_features(df)
    df = add_rolling_features(df)
    
    # Apply encoders
    df = apply_existing_encoders(df, encoders)
    
    # Remove rows where target was not in training set
    before = len(df)
    df = df[df["label"] != -1].reset_index(drop=True)
    log.info(f"Filtered {before - len(df)} rows with unknown crime types.")
    
    # Apply scaler
    log.info("Applying numeric scaling...")
    numeric_cols = feat_cols["numeric"]
    df[numeric_cols] = scaler.transform(df[numeric_cols])
    
    # Setup for Evaluation
    all_hexes = artifact["full_df"]["h3_hex"].unique()
    hex_to_node = {h: i for i, h in enumerate(all_hexes)}
    n_nodes = len(all_hexes)
    
    # Prepare spatial feats (reuse from artifact or recompute)
    # Recomputing based on train_df in artifact as done in evaluation.py
    train_df = artifact["train_df"]
    node_counts = torch.zeros(n_nodes, 4)
    for hex_id, nid in hex_to_node.items():
        subset = train_df[train_df["h3_hex"] == hex_id]
        if len(subset) > 0:
            for wi, w in enumerate(DATA.rolling_windows[:4]):
                col = f"crimes_past_{w}h"
                if col in subset.columns:
                    node_counts[nid, wi] = float(subset[col].mean())
    spatial_node_feats = node_counts.to(DEVICE)

    k_neighbors = 6
    edges = []
    for i in range(n_nodes):
        for j in range(max(0, i - k_neighbors // 2),
                       min(n_nodes, i + k_neighbors // 2 + 1)):
            if i != j:
                edges.append([i, j])
    edge_index = (torch.LongTensor(edges).T.to(DEVICE)
                  if edges else torch.zeros(2, 1, dtype=torch.long).to(DEVICE))

    # Feature column selection (avoiding leakage as in evaluation.py)
    LEAKAGE_BLACKLIST = {
        "ID", "id", "Case Number", "case_number", "CaseNumber",
        "Primary Type", "primary_type", "Description", "description",
        "IUCR", "FBI Code", "fbi_code",
        "Arrest", "arrest", "Domestic", "domestic",
        "Block", "block", "Date", "date",
        "Updated On", "updated_on", "X Coordinate", "x_coordinate",
        "Y Coordinate", "y_coordinate", "Location", "location",
    }
    def _is_safe_column(col: str) -> bool:
        if col in LEAKAGE_BLACKLIST: return False
        col_lower = col.lower()
        for kw in ("case", " id", "_id", "number", "updated"):
            if kw in col_lower: return False
        return True

    safe_feat_cols = {
        "numeric":   [c for c in feat_cols.get("numeric",   []) if _is_safe_column(c)],
        "embedding": [c for c in feat_cols.get("embedding", []) if _is_safe_column(c)],
    }

    # Model and Dataloader
    test_dataset = CrimeTypeDataset(df, safe_feat_cols, [], hex_to_node)
    test_loader = DataLoader(
        test_dataset,
        batch_size=512,
        shuffle=False,
        num_workers=0,
        collate_fn=cat_collate_fn,
    )

    num_numeric = len([c for c in safe_feat_cols["numeric"] if c in df.columns])
    model = HybridCrimePredictionModel(
        vocab_sizes=vocab,
        num_numeric=num_numeric,
        num_classes=vocab["num_classes"],
        spatial_node_feats=spatial_node_feats,
        edge_index=edge_index,
    ).to(DEVICE)

    ckpt_path = _pick_best_checkpoint(
        os.path.join(PATHS.checkpoints, "prediction"),
        metric_tag="macro_f1",
        mode="max",
    )
    log.info(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    
    # Run Evaluation
    results_dir = os.path.join(PATHS.results, "evaluation_new_dataset")
    metrics = run_full_evaluation(
        model=model,
        test_loader=test_loader,
        artifact=artifact,
        results_dir=results_dir,
        device=DEVICE,
    )
    
    print("\n" + "=" * 60)
    print("NEW DATASET EVALUATION RESULTS SUMMARY")
    print("=" * 60)
    for key, val in metrics.items():
        if isinstance(val, float):
            print(f"  {key:<20}: {val:.4f}")
        elif hasattr(val, "tolist"):
            arr = np.array(val)
            print(f"  {key:<20}: min={arr.min():.4f}  mean={arr.mean():.4f}  max={arr.max():.4f}")
    print(f"\n  Outputs saved to: {results_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()
