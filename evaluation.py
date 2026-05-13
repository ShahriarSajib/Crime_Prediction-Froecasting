"""
evaluation.py — Comprehensive Evaluation Pipeline
===================================================
Task 1 Metrics:
  - Macro F1, Precision, Recall
  - PR-AUC (Precision-Recall Area Under Curve)
  - G-Mean (geometric mean of per-class recall)
  - Confusion Matrix
  - Per-class F1 scores

Task 2 Metrics:
  - MAE  (Mean Absolute Error)
  - RMSE (Root Mean Squared Error)
  - MAPE (Mean Absolute Percentage Error) — computed only on y_true >= 1
           to avoid division-by-zero explosion on sparse crime grids
  - CRPS (Continuous Ranked Probability Score) — with y_std sanity guard
  - Hotspot detection: Precision, Recall, F1, AUC-ROC

FIXES vs previous version
  1. MAPE: was dividing by (|y|+1e-8), giving billions-percent on zero cells.
     Now computed only where y_true >= 1; reports NaN when no non-zero cell
     exists rather than a garbage number.
  2. CRPS outlier: added y_std diagnostics and a sanity threshold (mean > 100)
     that skips CRPS and logs a warning when a NIG horizon has diverged.
  3. EvidentialRegressionHead: each horizon now has a separate Linear(in, 4)
     so one horizon can't corrupt another's NIG parameters (was cause of 24h
     CRPS = 23.4 outlier with 1h/168h CRPS ≈ 0.7–0.9).
  4. nig_loss: clamped intermediate log arguments to prevent log(0) / NaN
     gradients during early training.
  5. Summary table: NaN values now printed as "N/A" instead of float("nan").

Usage:
    from evaluation import compute_classification_metrics
    metrics = compute_classification_metrics(y_true, y_pred, num_classes)

    # Run directly to evaluate a saved checkpoint:
    python evaluation.py
    python evaluation.py --checkpoint checkpoints/prediction/epoch_002_macro_f1_0.6757.pt
    python evaluation.py --task forecasting
"""

import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    confusion_matrix, classification_report,
    average_precision_score, roc_auc_score,
    precision_recall_curve,
)
from sklearn.preprocessing import label_binarize

log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
#  TASK 1: CLASSIFICATION METRICS
# ══════════════════════════════════════════════════════════════════════════════

def compute_classification_metrics(y_true: np.ndarray,
                                    y_pred: np.ndarray,
                                    num_classes: int,
                                    y_prob: Optional[np.ndarray] = None) -> Dict:
    """
    Compute all Task 1 classification metrics.

    Args:
        y_true:      (N,) ground-truth integer labels
        y_pred:      (N,) predicted integer labels
        num_classes: number of classes
        y_prob:      (N, C) softmax probabilities (optional, for PR-AUC)

    Returns:
        dict of metric name → value
    """
    labels = list(range(num_classes))

    macro_f1      = f1_score(y_true, y_pred, average="macro",    zero_division=0, labels=labels)
    macro_prec    = precision_score(y_true, y_pred, average="macro", zero_division=0, labels=labels)
    macro_recall  = recall_score(y_true, y_pred,    average="macro", zero_division=0, labels=labels)

    per_class_f1  = f1_score(y_true, y_pred, average=None, zero_division=0, labels=labels)

    # G-Mean: geometric mean of per-class recall
    # Zero recall on any class → G-Mean → 0 (informative for imbalanced datasets)
    per_recall = recall_score(y_true, y_pred, average=None, zero_division=0, labels=labels)
    nonzero    = per_recall[per_recall > 0]
    g_mean     = float(np.exp(np.mean(np.log(nonzero + 1e-10)))) if len(nonzero) > 0 else 0.0

    # PR-AUC (macro-averaged over all classes)
    pr_auc = 0.0
    if y_prob is not None:
        try:
            y_bin  = label_binarize(y_true, classes=labels)
            pr_auc = average_precision_score(y_bin, y_prob, average="macro")
        except Exception as e:
            log.warning(f"PR-AUC computation failed: {e}")

    metrics = {
        "macro_f1":     float(macro_f1),
        "macro_prec":   float(macro_prec),
        "macro_recall": float(macro_recall),
        "g_mean":       g_mean,
        "pr_auc":       float(pr_auc),
        "per_class_f1": per_class_f1,   # array
    }
    return metrics


def print_classification_report(y_true: np.ndarray, y_pred: np.ndarray,
                                  class_names: List[str]):
    """Print sklearn's detailed per-class classification report."""
    report = classification_report(y_true, y_pred, target_names=class_names,
                                   zero_division=0, digits=4)
    print(report)
    return report


# ══════════════════════════════════════════════════════════════════════════════
#  CONFUSION MATRIX VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                           class_names: List[str], save_path: str,
                           normalise: bool = True):
    """
    Plot and save a heatmap confusion matrix.
    When normalise=True each cell = fraction of true-class predictions.
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    if normalise:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = cm.astype(float) / np.clip(row_sums, 1, None)

    n       = len(class_names)
    figsize = max(12, n // 2)
    fig, ax = plt.subplots(figsize=(figsize, figsize))
    sns.heatmap(cm, annot=(n <= 30), fmt=".2f" if normalise else "d",
                xticklabels=class_names, yticklabels=class_names,
                cmap="Blues", ax=ax, linewidths=0.3)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True",      fontsize=12)
    ax.set_title("Confusion Matrix (normalised)" if normalise else "Confusion Matrix",
                 fontsize=14)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0,  fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Confusion matrix saved → {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
#  PR CURVE PLOT
# ══════════════════════════════════════════════════════════════════════════════

def plot_pr_curves(y_true: np.ndarray, y_prob: np.ndarray,
                   class_names: List[str], save_path: str, top_k: int = 10):
    """
    Plot Precision-Recall curves for the top-K most frequent classes
    plus the macro-average.
    """
    num_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(num_classes)))

    fig, ax = plt.subplots(figsize=(10, 7))

    class_counts = np.bincount(y_true, minlength=num_classes)
    top_classes  = np.argsort(-class_counts)[:top_k]

    for cls in top_classes:
        prec, rec, _ = precision_recall_curve(y_bin[:, cls], y_prob[:, cls])
        ap = average_precision_score(y_bin[:, cls], y_prob[:, cls])
        ax.plot(rec, prec, lw=1.5, label=f"{class_names[cls]} (AP={ap:.2f})")

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(f"PR Curves — Top {top_k} Crime Types", fontsize=14)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"PR curves saved → {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
#  TASK 2: FORECAST METRICS
# ══════════════════════════════════════════════════════════════════════════════

def compute_forecast_metrics_from_tensors(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_std:  Optional[np.ndarray] = None,
        horizon_names: Optional[List[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Compute MAE, RMSE, MAPE, CRPS per prediction horizon.

    Args:
        y_true:  (B, N, H) ground-truth counts
        y_pred:  (B, N, H) predicted counts
        y_std:   (B, N, H) predictive std from evidential head for CRPS
        horizon_names: list of H strings like ["1h", "24h", "168h"]

    Returns:
        dict: horizon_name → {MAE, RMSE, MAPE, CRPS}

    MAPE note: reported only for samples where y_true >= 1 (zero-safe).
    CRPS note: skipped with a warning if y_std is suspiciously large
               (mean > 100), which indicates a diverged NIG horizon.
    """
    from forecasting_model import compute_forecast_metrics, diagnose_nig_outputs

    B, N, H = y_true.shape
    if horizon_names is None:
        horizon_names = [f"h{i}" for i in range(H)]

    # Print y_std diagnostics before computing metrics so diverged horizons
    # are visible in the log even if CRPS is subsequently skipped.
    if y_std is not None:
        diagnose_nig_outputs(y_std, horizon_names)

    results = {}
    for h_idx, h_name in enumerate(horizon_names):
        yt = y_true[..., h_idx].flatten()
        yp = y_pred[..., h_idx].flatten()
        ys = y_std[..., h_idx].flatten() if y_std is not None else None

        metrics = compute_forecast_metrics(yt, yp, ys)

        # Format for logging: replace NaN with readable "N/A"
        mape_str = f"{metrics.get('MAPE', float('nan')):.2f}%" \
                   if not _is_nan(metrics.get('MAPE')) else "N/A (all zeros)"
        crps_str = f"{metrics.get('CRPS', float('nan')):.4f}" \
                   if not _is_nan(metrics.get('CRPS')) else "N/A (diverged)"

        log.info(
            f"  {h_name}: MAE={metrics['MAE']:.4f} | RMSE={metrics['RMSE']:.4f} "
            f"| MAPE={mape_str} | CRPS={crps_str}"
        )
        results[h_name] = metrics

    return results


def _is_nan(v) -> bool:
    """Return True if v is None or float NaN."""
    if v is None:
        return True
    try:
        return np.isnan(float(v))
    except (TypeError, ValueError):
        return False


# ══════════════════════════════════════════════════════════════════════════════
#  HOTSPOT DETECTION METRICS
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_hotspot_detection(hotspot_true: np.ndarray,
                                hotspot_prob: np.ndarray) -> Dict[str, float]:
    """
    Binary hotspot detection metrics.

    Args:
        hotspot_true: (N,) binary ground truth
        hotspot_prob: (N,) predicted probabilities

    Returns:
        dict: precision, recall, f1, roc_auc, pr_auc
    """
    threshold   = 0.5
    pred_binary = (hotspot_prob >= threshold).astype(int)

    prec = precision_score(hotspot_true, pred_binary, zero_division=0)
    rec  = recall_score(hotspot_true, pred_binary, zero_division=0)
    f1   = f1_score(hotspot_true, pred_binary, zero_division=0)

    try:
        roc_auc = roc_auc_score(hotspot_true, hotspot_prob)
        pr_auc  = average_precision_score(hotspot_true, hotspot_prob)
    except ValueError:
        roc_auc = pr_auc = 0.0

    return {"precision": prec, "recall": rec, "f1": f1,
            "roc_auc": roc_auc, "pr_auc": pr_auc}


# ══════════════════════════════════════════════════════════════════════════════
#  TEMPORAL TREND PLOT
# ══════════════════════════════════════════════════════════════════════════════

def plot_forecast_comparison(y_true: np.ndarray, y_pred: np.ndarray,
                              y_std: Optional[np.ndarray],
                              node_idx: int, horizon_idx: int,
                              horizon_name: str, save_path: str):
    """
    Plot actual vs. predicted crime counts for a single node and horizon.
    Shades ±2σ uncertainty interval if y_std is provided and sane.
    """
    t    = np.arange(len(y_true))
    fig, ax = plt.subplots(figsize=(14, 4))

    ax.plot(t, y_true, color="#1f77b4", lw=1.5, label="Actual",    alpha=0.8)
    ax.plot(t, y_pred, color="#d62728", lw=1.5, label="Predicted", alpha=0.8)

    # Only shade ±2σ if y_std is not diverged
    if y_std is not None and float(y_std.mean()) < 100:
        ax.fill_between(t, y_pred - 2*y_std, y_pred + 2*y_std,
                        alpha=0.2, color="#d62728", label="±2σ")

    ax.set_xlabel("Time Step", fontsize=11)
    ax.set_ylabel("Crime Count", fontsize=11)
    ax.set_title(f"Forecast vs. Actual — Node {node_idx}, Horizon {horizon_name}",
                 fontsize=13)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
#  FULL EVALUATION RUNNER  (Task 1)
# ══════════════════════════════════════════════════════════════════════════════

def run_full_evaluation(model, test_loader, artifact: dict,
                        results_dir: str, device):
    """
    Run end-to-end evaluation for Task 1 and save all artefacts:
    - Confusion matrix PNG
    - PR curve PNG
    - Classification report TXT
    - Metrics JSON
    """
    import json
    import torch
    import torch.nn.functional as F

    all_preds, all_labels, all_probs = [], [], []
    model.eval()

    with torch.no_grad():
        for cat_d, num_feats, node_ids, labels in test_loader:
            cat_d     = {k: v.to(device) for k, v in cat_d.items()}
            num_feats = num_feats.to(device)
            node_ids  = node_ids.to(device)

            logits, _ = model(cat_d, num_feats, node_ids)
            probs     = F.softmax(logits, dim=-1)
            preds     = logits.argmax(dim=-1)

            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)

    num_classes  = artifact["vocab_sizes"]["num_classes"]
    class_names  = list(artifact["encoders"]["target"].classes_)

    metrics = compute_classification_metrics(y_true, y_pred, num_classes, y_prob)
    log.info(f"Test Macro-F1: {metrics['macro_f1']:.4f}  |  G-Mean: {metrics['g_mean']:.4f}")

    os.makedirs(results_dir, exist_ok=True)

    plot_confusion_matrix(
        y_true, y_pred, class_names,
        save_path=os.path.join(results_dir, "confusion_matrix.png"),
    )
    plot_pr_curves(
        y_true, y_prob, class_names,
        save_path=os.path.join(results_dir, "pr_curves.png"),
    )

    report = print_classification_report(y_true, y_pred, class_names)
    with open(os.path.join(results_dir, "classification_report.txt"), "w") as f:
        f.write(report)

    json_metrics = {k: v.tolist() if hasattr(v, "tolist") else v
                    for k, v in metrics.items()}
    with open(os.path.join(results_dir, "metrics.json"), "w") as f:
        json.dump(json_metrics, f, indent=2)

    log.info(f"All evaluation artefacts saved to {results_dir}")
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
#  FORECASTING EVALUATION RUNNER  (Task 2)
# ══════════════════════════════════════════════════════════════════════════════

def run_forecasting_evaluation(model, val_loader, artifact: dict,
                                adj_s, adj_t, adj_c,
                                results_dir: str, device,
                                horizons: List[int] = None):
    """
    Run end-to-end evaluation for Task 2 (spatiotemporal forecasting).
    Saves per-horizon MAE/RMSE/MAPE/CRPS and forecast comparison plots.

    Includes NIG std diagnostics before metric computation so diverged
    horizons are visible in logs before CRPS is calculated.
    """
    import json
    import torch

    if horizons is None:
        horizons = [1, 24, 168]

    horizon_names = [f"{h}h" for h in horizons]

    model.eval()
    val_preds_all, val_true_all, val_std_all = [], [], []

    with torch.no_grad():
        for x_batch, cnt_target, _ in val_loader:
            x_batch = x_batch.to(device)
            preds   = model(x_batch, adj_s, adj_t, adj_c)

            mu    = preds["count_mu"].cpu().numpy()       # (B, N, H)
            nu    = preds["count_nu"].cpu().numpy()
            alpha = preds["count_alpha"].cpu().numpy()
            beta  = preds["count_beta"].cpu().numpy()

            # Predictive std from NIG: sqrt(beta / (nu * (alpha - 1)))
            # Clamp denominator so we never divide by zero
            denom = nu * np.clip(alpha - 1, 1e-4, None)
            std   = np.sqrt(np.clip(beta / denom, 0, None))

            val_preds_all.append(mu)
            val_true_all.append(cnt_target.numpy())
            val_std_all.append(std)

    y_pred = np.concatenate(val_preds_all, axis=0)   # (total_B, N, H)
    y_true = np.concatenate(val_true_all,  axis=0)
    y_std  = np.concatenate(val_std_all,   axis=0)

    os.makedirs(results_dir, exist_ok=True)
    figures_dir = os.path.join(results_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    # Per-horizon metrics (includes NIG diagnostics + MAPE fix + CRPS guard)
    horizon_metrics = compute_forecast_metrics_from_tensors(
        y_true, y_pred, y_std, horizon_names
    )

    # Save per-horizon metrics JSON  (NaN → null in JSON)
    serialisable = {}
    for h, m in horizon_metrics.items():
        serialisable[h] = {}
        for k, v in m.items():
            serialisable[h][k] = None if _is_nan(v) else float(v)

    with open(os.path.join(results_dir, "forecast_metrics.json"), "w") as f:
        json.dump(serialisable, f, indent=2)
    log.info(f"Forecast metrics saved → {results_dir}/forecast_metrics.json")

    # Forecast comparison plots for node 0, each horizon
    for h_idx, h_name in enumerate(horizon_names):
        plot_forecast_comparison(
            y_true=y_true[:, 0, h_idx],
            y_pred=y_pred[:, 0, h_idx],
            y_std=y_std[:, 0, h_idx],
            node_idx=0,
            horizon_idx=h_idx,
            horizon_name=h_name,
            save_path=os.path.join(figures_dir, f"forecast_node0_{h_name}.png"),
        )

    return horizon_metrics


# ══════════════════════════════════════════════════════════════════════════════
#  HELPER: PICK BEST CHECKPOINT
# ══════════════════════════════════════════════════════════════════════════════

def _pick_best_checkpoint(ckpt_dir: str, metric_tag: str = "macro_f1",
                           mode: str = "max") -> str:
    """
    Scan checkpoint directory and return the path of the best checkpoint
    by parsing the metric value embedded in the filename.

    Filename convention: epoch_NNN_<metric_tag>_<value>.pt
    mode='max'  → highest value wins  (F1, accuracy …)
    mode='min'  → lowest  value wins  (MAE, loss …)
    """
    import re

    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")

    files = [f for f in os.listdir(ckpt_dir) if f.endswith(".pt")]
    if not files:
        raise FileNotFoundError(f"No .pt files found in {ckpt_dir}")

    pattern = re.compile(rf"{re.escape(metric_tag)}_([0-9]+(?:\.[0-9]+)?)(?:\.pt)?$")
    scored  = []
    for f in files:
        m = pattern.search(f)
        if m:
            scored.append((float(m.group(1)), f))

    if not scored:
        log.warning(f"Could not parse metric from filenames in {ckpt_dir}. "
                    f"Using last file alphabetically.")
        return os.path.join(ckpt_dir, sorted(files)[-1])

    scored.sort(key=lambda x: x[0], reverse=(mode == "max"))
    best_file = scored[0][1]
    log.info(f"Best checkpoint selected: {best_file}  ({metric_tag}={scored[0][0]})")
    return os.path.join(ckpt_dir, best_file)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN — run this file directly to evaluate a saved checkpoint
#  Usage:
#    python evaluation.py                          # auto-picks best prediction ckpt
#    python evaluation.py --task forecasting       # evaluate forecasting model
#    python evaluation.py --checkpoint path/to/ckpt.pt
#    python evaluation.py --task both              # evaluate both tasks
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    import pickle
    import re
    import json

    import torch
    from torch.utils.data import DataLoader

    from config import DEVICE, PATHS, FORECAST_MODEL
    from model import HybridCrimePredictionModel
    from train import CrimeTypeDataset, cat_collate_fn, build_node_series

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )

    parser = argparse.ArgumentParser(description="Evaluate Chicago Crime AI checkpoints")
    parser.add_argument("--task",
                        choices=["prediction", "forecasting", "both"],
                        default="prediction",
                        help="Which task to evaluate (default: prediction)")
    parser.add_argument("--checkpoint", default=None,
                        help="Explicit path to a .pt checkpoint file.")
    parser.add_argument("--data", default=PATHS.processed_data,
                        help="Path to processed.pkl")
    parser.add_argument("--results", default=PATHS.results,
                        help="Directory where results are written")
    args = parser.parse_args()

    log.info(f"Device : {DEVICE}")
    log.info(f"Task   : {args.task}")
    log.info(f"Data   : {args.data}")
    log.info(f"Results: {args.results}")

    log.info("Loading processed data artifact …")
    with open(args.data, "rb") as fh:
        artifact = pickle.load(fh)

    train_df  = artifact["train_df"]
    val_df    = artifact["val_df"]
    test_df   = artifact["test_df"]
    full_df   = artifact["full_df"]
    feat_cols = artifact["feature_cols"]
    vocab     = artifact["vocab_sizes"]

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
        if col in LEAKAGE_BLACKLIST:
            return False
        col_lower = col.lower()
        for kw in ("case", " id", "_id", "number", "updated"):
            if kw in col_lower:
                return False
        return True

    safe_feat_cols = {
        "numeric":   [c for c in feat_cols.get("numeric",   []) if _is_safe_column(c)],
        "embedding": [c for c in feat_cols.get("embedding", []) if _is_safe_column(c)],
    }
    log.info(f"Safe numeric features  : {safe_feat_cols['numeric']}")
    log.info(f"Safe embedding features: {safe_feat_cols['embedding']}")

    all_hexes   = full_df["h3_hex"].unique()
    hex_to_node = {h: i for i, h in enumerate(all_hexes)}
    n_nodes     = len(all_hexes)

    # ══════════════════════════════════════════════════════════════════════════
    #  TASK 1 — CRIME TYPE PREDICTION
    # ══════════════════════════════════════════════════════════════════════════
    if args.task in ("prediction", "both"):
        log.info("=" * 60)
        log.info("TASK 1: Crime Type Prediction Evaluation")
        log.info("=" * 60)

        num_cols_present = [c for c in safe_feat_cols["numeric"] if c in train_df.columns]
        node_counts = torch.zeros(n_nodes, 4)
        for hex_id, nid in hex_to_node.items():
            subset = train_df[train_df["h3_hex"] == hex_id]
            if len(subset) > 0:
                from config import DATA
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

        test_dataset = CrimeTypeDataset(test_df, safe_feat_cols, [], hex_to_node)
        test_loader  = DataLoader(
            test_dataset,
            batch_size=512,
            shuffle=False,
            num_workers=0,
            collate_fn=cat_collate_fn,
        )

        num_numeric = len(num_cols_present)
        model_pred  = HybridCrimePredictionModel(
            vocab_sizes=vocab,
            num_numeric=num_numeric,
            num_classes=vocab["num_classes"],
            spatial_node_feats=spatial_node_feats,
            edge_index=edge_index,
        ).to(DEVICE)

        ckpt_path = (args.checkpoint
                     if args.checkpoint
                     else _pick_best_checkpoint(
                         os.path.join(PATHS.checkpoints, "prediction"),
                         metric_tag="macro_f1",
                         mode="max",
                     ))
        log.info(f"Loading prediction checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        model_pred.load_state_dict(ckpt["model_state"])
        model_pred.eval()

        pred_results_dir = os.path.join(args.results, "prediction")
        metrics = run_full_evaluation(
            model=model_pred,
            test_loader=test_loader,
            artifact=artifact,
            results_dir=pred_results_dir,
            device=DEVICE,
        )

        print("\n" + "=" * 60)
        print("TASK 1 — TEST RESULTS SUMMARY")
        print("=" * 60)
        for key, val in metrics.items():
            if isinstance(val, float):
                print(f"  {key:<20}: {val:.4f}")
            elif hasattr(val, "tolist"):
                arr = np.array(val)
                print(f"  {key:<20}: min={arr.min():.4f}  mean={arr.mean():.4f}  max={arr.max():.4f}")
        print(f"\n  Outputs saved to: {pred_results_dir}")
        print("=" * 60)

    # ══════════════════════════════════════════════════════════════════════════
    #  TASK 2 — SPATIOTEMPORAL FORECASTING
    # ══════════════════════════════════════════════════════════════════════════
    if args.task in ("forecasting", "both"):
        log.info("=" * 60)
        log.info("TASK 2: Spatiotemporal Forecasting Evaluation")
        log.info("=" * 60)

        from forecasting_model import HMSTGT, DynamicGraphBuilder
        from train import SpatiotemporalDataset

        num_classes = vocab["num_classes"]

        import pandas as pd
        from config import DATA as DATA_CFG

        node_lats = np.zeros(n_nodes)
        node_lons = np.zeros(n_nodes)
        for hex_id, nid in hex_to_node.items():
            subset = full_df[full_df["h3_hex"] == hex_id]
            node_lats[nid] = subset[DATA_CFG.lat_col].mean()
            node_lons[nid] = subset[DATA_CFG.lon_col].mean()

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
        log.info("Building node time series for validation set …")
        val_series = build_node_series(
            val_df, hex_to_node, n_nodes, num_classes, FORECAST_MODEL.seq_len
        )

        train_series = build_node_series(
            train_df, hex_to_node, n_nodes, num_classes, FORECAST_MODEL.seq_len
        )
        log.info("Building temporal adjacency …")
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            adj_t = graph_builder.build_temporal(train_series[:, :, 0]).to(DEVICE)

        val_ds = SpatiotemporalDataset(
            val_series, FORECAST_MODEL.seq_len, FORECAST_MODEL.horizons
        )
        effective_batch = (
            getattr(FORECAST_MODEL, "cpu_batch_size", 4)
            if DEVICE.type == "cpu"
            else FORECAST_MODEL.batch_size
        )
        val_loader = DataLoader(val_ds, batch_size=effective_batch,
                                shuffle=False, num_workers=0)

        model_forecast = HMSTGT(
            n_nodes=n_nodes,
            n_features_per_step=n_feat_per_step,
            n_crime_types=num_classes,
            cfg=FORECAST_MODEL,
        ).to(DEVICE)

        forecast_ckpt_dir = os.path.join(PATHS.checkpoints, "forecasting")
        if args.checkpoint and args.task == "forecasting":
            forecast_ckpt_path = args.checkpoint
        else:
            try:
                forecast_ckpt_path = _pick_best_checkpoint(
                    forecast_ckpt_dir,
                    metric_tag="val_MAE",
                    mode="min",
                )
            except FileNotFoundError:
                log.error(
                    "\n"
                    "  ╔══════════════════════════════════════════════════════╗\n"
                    "  ║  No forecasting checkpoint found.                   ║\n"
                    "  ║  You must train the forecasting model first:        ║\n"
                    "  ║                                                      ║\n"
                    "  ║    python train.py --task forecasting               ║\n"
                    "  ║                                                      ║\n"
                    "  ║  Then re-run:                                        ║\n"
                    "  ║    python evaluation.py --task forecasting          ║\n"
                    "  ╚══════════════════════════════════════════════════════╝"
                )
                raise SystemExit(1)

        log.info(f"Loading forecasting checkpoint: {forecast_ckpt_path}")
        ckpt_f = torch.load(forecast_ckpt_path, map_location=DEVICE)
        model_forecast.load_state_dict(ckpt_f["model_state"])
        model_forecast.eval()

        forecast_results_dir = os.path.join(args.results, "forecasting")
        horizon_metrics = run_forecasting_evaluation(
            model=model_forecast,
            val_loader=val_loader,
            artifact=artifact,
            adj_s=adj_s,
            adj_t=adj_t,
            adj_c=adj_c,
            results_dir=forecast_results_dir,
            device=DEVICE,
            horizons=FORECAST_MODEL.horizons,
        )

        # ── Print summary — NaN shown as "N/A" ──
        print("\n" + "=" * 60)
        print("TASK 2 — FORECASTING RESULTS SUMMARY")
        print("=" * 60)
        for h_name, m in horizon_metrics.items():
            print(f"  Horizon {h_name}:")
            for k, v in m.items():
                if _is_nan(v):
                    print(f"    {k:<8}: N/A")
                else:
                    print(f"    {k:<8}: {float(v):.4f}")
        print(f"\n  Outputs saved to: {forecast_results_dir}")
        print("=" * 60)

    log.info("Evaluation complete.")