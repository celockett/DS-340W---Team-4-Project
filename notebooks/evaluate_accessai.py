
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent

manual = pd.read_csv(ROOT / "data/manual_labels.csv")
predictions = pd.read_csv(
    ROOT / "results/accessai_model_predictions.csv"
)

keys = ["photo_id", "photo_filename"]

for name, df in [("manual labels", manual), ("predictions", predictions)]:
    if df.duplicated(keys).any():
        raise ValueError(f"Duplicate images in {name}")

if set(map(tuple, manual[keys].values)) != set(
    map(tuple, predictions[keys].values)
):
    raise ValueError("Manual labels and predictions do not match!")

data = manual.merge(
    predictions, on=keys, validate="one_to_one"
)

tags = [
    "brick_cobblestone",
    "bumpy",
    "construction",
    "cracks",
    "grass",
    "height_difference",
    "narrow_sidewalk",
    "rail_tram_track",
    "sand_gravel",
    "uneven_slanted",
    "utility_panel",
    "very_broken",
]

results = []

for tag in tags:
    score_column = f"score_{tag}"

    if tag not in data.columns or score_column not in data.columns:
        raise ValueError(f"Missing evaluation column for {tag}")

    actual = pd.to_numeric(data[tag], errors="coerce")
    scores = pd.to_numeric(data[score_column], errors="coerce")

    valid = actual.isin([0, 1]) & scores.notna() & np.isfinite(scores)
    y = actual[valid].astype(int).to_numpy()
    s = scores[valid].to_numpy()

    if len(y) == 0:
        continue

    predicted = s >= 0.5

    tp = int(((y == 1) & predicted).sum())
    fp = int(((y == 0) & predicted).sum())
    fn = int(((y == 1) & ~predicted).sum())
    tn = int(((y == 0) & ~predicted).sum())

    positives = int(y.sum())
    negatives = len(y) - positives

    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan

    f1 = (
        2 * precision * recall / (precision + recall)
        if np.isfinite(precision)
        and np.isfinite(recall)
        and precision + recall > 0
        else np.nan
    )

    auc = (
        roc_auc_score(y, s)
        if positives > 0 and negatives > 0
        else np.nan
    )

    ap = (
        average_precision_score(y, s)
        if positives > 0
        else np.nan
    )

    mean_score_pos = np.mean(s[y == 1]) if positives else np.nan
    mean_score_neg = np.mean(s[y == 0]) if negatives else np.nan
    max_score = np.max(s)
    baseline_precision = positives / len(y)

    best_threshold = np.nan
    best_f1 = np.nan
    precision_best = np.nan
    recall_best = np.nan

    if positives > 0 and negatives > 0:
        p_curve, r_curve, thresholds = precision_recall_curve(y, s)

        if len(thresholds):
            denominator = p_curve[:-1] + r_curve[:-1]
            f1_values = np.divide(
                2 * p_curve[:-1] * r_curve[:-1],
                denominator,
                out=np.zeros_like(denominator),
                where=denominator > 0,
            )

            index = int(np.argmax(f1_values))
            best_threshold = float(thresholds[index])
            best_f1 = float(f1_values[index])
            precision_best = float(p_curve[index])
            recall_best = float(r_curve[index])

    results.append({
        "tag": tag,
        "n_photos": len(y),
        "n_positive": positives,
        "mean_score_pos": mean_score_pos,
        "mean_score_neg": mean_score_neg,
        "max_score": max_score,
        "tp@0.5": tp,
        "fp@0.5": fp,
        "fn@0.5": fn,
        "tn@0.5": tn,
        "precision@0.5": precision,
        "recall@0.5": recall,
        "f1@0.5": f1,
        "auc": auc,
        "avg_precision": ap,
        "baseline_precision": baseline_precision,
        "best_threshold": best_threshold,
        "best_f1": best_f1,
        "precision@best": precision_best,
        "recall@best": recall_best,
    })

report = pd.DataFrame(results)

output = ROOT / "results/accessai_tag_metrics_final.csv"
report.to_csv(output, index=False)

print(f"Images evaluated: {len(data)}")
print(report.round(3).to_string(index=False))
print(f"\nSaved to: {output}")
