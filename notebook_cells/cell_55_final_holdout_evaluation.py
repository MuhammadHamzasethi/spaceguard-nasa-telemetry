# ==============================================================================================================
# SPACEGUARD - CELL 55: ONE-TIME FINAL HOLDOUT EVALUATION
# ==============================================================================================================
#
#   WARNING: THE HOLDOUT RESULTS MUST NOT BE USED TO CHANGE THE SYSTEM.
#   After this cell, no model, threshold, feature or selection may be changed and reported as unbiased.
#
# PURPOSE
#   Score the models frozen by Cell 54 on the 17 Holdout channels, once, and compare with Train and Validation.
#
# REQUIRES
#   Cell 54's freeze files, the NASA archive and the label file, all on Google Drive.
#   No variables from memory are needed, so this cell also works in a new Colab session.
#
# METHOD
#   1. Check that the frozen files are unchanged.
#   2. Rehearse the whole pipeline on Validation. It must reproduce the Cell 54 results.
#      If it does not, the cell stops and Holdout stays closed.
#   3. Score Holdout and save the predictions before any result is shown.
#      Running the cell again shows the saved predictions and does not score Holdout again.
#
# ROLES, FIXED IN CELL 54
#   - Final result: the selected SMAP model and the selected MSL model.
#   - Comparison only: the other ten configurations.
#
# NOTE
#   This Holdout is an internal set of channels from the labelled NASA test telemetry.
#   It is not an official NASA benchmark test set.
#
# DATA POLICY
#   No training, no scaler fitting, no tuning and no new threshold.
# ==============================================================================================================

import ast
import hashlib
import io
import json
import os
import zipfile
from datetime import datetime, timezone

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

LINE = "=" * 110
print(LINE)
print("SPACEGUARD - CELL 55: ONE-TIME FINAL HOLDOUT EVALUATION")
print("WARNING: these results must not be used to change the frozen system.")
print(LINE)

cell55_checks = []


def cell55_check(name, passed, details="", required=False):
    """Record one check. A failed required check stops the cell at once."""
    cell55_checks.append({"check": name, "status": "PASS" if bool(passed) else "FAIL", "details": str(details)})
    if required and not passed:
        raise RuntimeError(f"Stopped before opening Holdout. Failed check: {name} {details}")


def file_sha256(path):
    """Fingerprint of a file."""
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


# --------------------------------------------------------------------------------------------------------------
# 1. FROZEN SYSTEM
# --------------------------------------------------------------------------------------------------------------
print("\n1. VERIFYING THE FROZEN SYSTEM")
print("-" * 110)

if not os.path.isdir("/content/drive/MyDrive"):
    from google.colab import drive
    drive.mount("/content/drive")

PROJECT_DIR = "/content/drive/MyDrive/SpaceGuard_OEL"
ARCHIVE_PATH = PROJECT_DIR + "/data/raw_archive/archive.zip"
LABEL_PATH = PROJECT_DIR + "/data/labels/labeled_anomalies.csv"
PARTITION_PATH = PROJECT_DIR + "/results/evaluation/recovery_v1/frozen_channel_partition.csv"
FREEZE_DIR = PROJECT_DIR + "/results/final_selection_v1"
FIGURE_DIR = PROJECT_DIR + "/results/figures/recovery_v1"
HOLDOUT_DIR = PROJECT_DIR + "/results/holdout_evaluation_v1"
HOLDOUT_PREDICTIONS = HOLDOUT_DIR + "/holdout_predictions.csv.gz"
HOLDOUT_RECORD = HOLDOUT_DIR + "/holdout_record.json"

for path in [ARCHIVE_PATH, LABEL_PATH, PARTITION_PATH, FREEZE_DIR + "/frozen_selection.json",
             FREEZE_DIR + "/frozen_models.joblib", FREEZE_DIR + "/validation_comparison.csv"]:
    if not os.path.isfile(path):
        raise FileNotFoundError("Missing file: " + path + ". Cells 54A, 54B and 54 must be complete first.")

with open(FREEZE_DIR + "/frozen_selection.json", encoding="utf-8") as file:
    freeze = json.load(file)
cell55_check("Frozen model file is unchanged since Cell 54",
             file_sha256(FREEZE_DIR + "/frozen_models.joblib") == freeze["frozen_models_sha256"], required=True)
cell55_check("Channel partition file is unchanged since Cell 54",
             file_sha256(PARTITION_PATH) == freeze["partition_sha256"], required=True)

frozen = joblib.load(FREEZE_DIR + "/frozen_models.joblib")
models, thresholds, scalers = frozen["models"], frozen["operating_thresholds"], frozen["scalers"]
primary_keys = {r["spacecraft"]: (r["spacecraft"], r["model_group"], r["model"]) for r in freeze["primary_models"]}
names = {(r["spacecraft"], r["model_group"], r["model"]): r["model_name"]
         for r in freeze["primary_models"] + freeze["comparison_models"]}
cell55_check("Frozen file and freeze record name the same selected models", primary_keys == frozen["primary_keys"],
             required=True)
cell55_check("Selected thresholds equal the freeze record", all(
    r["threshold"] == thresholds[primary_keys[r["spacecraft"]]]["threshold"] for r in freeze["primary_models"]),
    required=True)

partition_df = pd.read_csv(PARTITION_PATH)
cell55_check("No channel is in two partitions", not partition_df["channel"].duplicated().any(), required=True)
channels = {(s, p): group["channel"].tolist() for (s, p), group in partition_df.groupby(["spacecraft", "partition"])}

SPACECRAFT = ["SMAP", "MSL"]
KEYS = ["spacecraft", "model_group", "model"]
FEATURE_COUNTS = {"SMAP": 25, "MSL": 55}
LONG_EPISODE = 20
SEED = 42
# (samples, anomalous samples) printed by Cell 33 of the original notebook, after the first row of each channel is dropped.
EXPECTED_HOLDOUT = {"SMAP": (90986, 11233), "MSL": (14052, 1483)}

print("Frozen at:", freeze["frozen_utc"])
for spacecraft in SPACECRAFT:
    print(f"{spacecraft}: {names[primary_keys[spacecraft]]}, threshold "
          f"{thresholds[primary_keys[spacecraft]]['threshold']}, {len(channels[(spacecraft, 'Holdout')])} Holdout channels")

# --------------------------------------------------------------------------------------------------------------
# 2. PIPELINE (SAME STEPS AS CELLS 32, 33, 34 AND 49)
# --------------------------------------------------------------------------------------------------------------
labels_df = pd.read_csv(LABEL_PATH)
labels_df.columns = labels_df.columns.str.strip()
label_map = {}
for channel, group in labels_df.groupby("chan_id"):
    merged = []
    for start, end in sorted((int(a), int(b)) for v in group["anomaly_sequences"] for a, b in ast.literal_eval(str(v))):
        if not merged or start > merged[-1][1] + 1:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    label_map[channel] = merged


def add_temporal_features(X):
    """Append the 11 Cell 32 features. Each uses the current and earlier samples only."""
    X = np.asarray(X, dtype=np.float64)
    telemetry = X[:, 0]
    lag = np.r_[np.nan, telemetry[:-1]]
    difference = telemetry - lag
    columns = [X, lag, difference, np.abs(difference)]
    series = pd.Series(telemetry)
    for window in [5, 10]:
        rolling = series.rolling(window=window, min_periods=1)
        columns.extend([rolling.mean().to_numpy(), rolling.std(ddof=0).to_numpy(),
                        rolling.min().to_numpy(), rolling.max().to_numpy()])
    return np.column_stack(columns)


def load_partition(spacecraft, partition):
    """Read one partition from the archive and return features, labels, channels and sequence positions."""
    X_parts, y_parts, channel_parts, position_parts = [], [], [], []
    with zipfile.ZipFile(ARCHIVE_PATH, "r") as archive:
        members = {}
        for member in archive.namelist():
            parts = member.split("/")
            if member.endswith(".npy") and len(parts) >= 2 and parts[-2] == "test":
                members.setdefault(parts[-1][:-4], member)
        for channel in channels[(spacecraft, partition)]:
            raw = np.load(io.BytesIO(archive.read(members[channel])), allow_pickle=False)
            if raw.shape[1] != FEATURE_COUNTS[spacecraft] or not np.isfinite(raw).all():
                raise ValueError(f"{channel}: unexpected shape {raw.shape} or non-finite values")
            mask = np.zeros(len(raw), dtype=np.int8)
            for start, end in label_map[channel]:
                mask[start:end + 1] = 1
            X_parts.append(add_temporal_features(raw)[1:])
            y_parts.append(mask[1:])
            channel_parts.append(np.full(len(raw) - 1, channel, dtype=object))
            position_parts.append(np.arange(1, len(raw)))
    return tuple(np.concatenate(p) for p in [X_parts, y_parts, channel_parts, position_parts])


def score_model(key, X):
    """Return scores (higher = more anomalous) and predictions with the frozen threshold."""
    spacecraft, model_group, _ = key
    model, operating = models[key], thresholds[key]
    values = scalers[spacecraft].transform(X) if operating["input_type"] == "Scaled" else X
    if model_group == "K-Means":
        scores = np.linalg.norm(values - model.cluster_centers_[model.predict(values)], axis=1)
    elif model_group == "Isolation Forest":
        scores = -model.score_samples(values)
    else:
        scores = model.predict_proba(values)[:, 1]
    above = scores > operating["threshold"] if operating["decision_rule"] == "score > threshold" \
        else scores >= operating["threshold"]
    return scores, above.astype(np.int8)


def predict_partition(partition, keys):
    """Prediction table for the given configurations on one partition."""
    tables = []
    for spacecraft in SPACECRAFT:
        spacecraft_keys = [k for k in keys if k[0] == spacecraft]
        X, y, channel, position = load_partition(spacecraft, partition)
        for key in spacecraft_keys:
            scores, predicted = score_model(key, X)
            tables.append(pd.DataFrame({"spacecraft": spacecraft, "model_group": key[1], "model": key[2],
                                        "channel": channel, "sequence_position": position, "y_true": y,
                                        "score": scores, "y_pred": predicted}))
    return pd.concat(tables, ignore_index=True)


def point_metrics(y, p):
    """Point-level counts and metrics."""
    tp, fp = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum())
    fn, tn = int(((y == 1) & (p == 0)).sum()), int(((y == 0) & (p == 0)).sum())
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "accuracy": (tp + tn) / len(y),
            "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else np.nan,
            "specificity": tn / (tn + fp) if tn + fp else np.nan, "FPR": fp / (tn + fp) if tn + fp else np.nan,
            "F1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0}


def evaluate(predictions):
    """Point, event and false-alarm results for every configuration, with the Cell 54 definitions."""
    records, event_records = [], []
    for key, group in predictions.groupby(KEYS, sort=False):
        y, p = group["y_true"].to_numpy(), group["y_pred"].to_numpy()
        channel, position = group["channel"].to_numpy(), group["sequence_position"].to_numpy()
        false_alarm = (y == 0) & (p == 1)
        continues = np.r_[False, false_alarm[:-1] & (channel[1:] == channel[:-1]) & (position[1:] == position[:-1] + 1)]
        lengths = np.bincount(np.cumsum(false_alarm & ~continues)[false_alarm])[1:]
        own_events = []
        for name in pd.unique(channel):
            of_channel = channel == name
            channel_position, channel_flag = position[of_channel], p[of_channel]
            for start, end in label_map[name]:
                inside = (channel_position >= start) & (channel_position <= end)
                hits = channel_position[inside & (channel_flag == 1)]
                own_events.append({**dict(zip(KEYS, key)), "channel": name, "start": start, "end": end,
                                   "point_recall": float(channel_flag[inside].mean()), "detected": len(hits) > 0,
                                   "delay_samples": int(hits.min() - start) if len(hits) else np.nan})
        event_records += own_events
        own_events = pd.DataFrame(own_events)
        records.append({
            **dict(zip(KEYS, key)), "configuration": names[key], **point_metrics(y, p),
            "ROC_AUC": roc_auc_score(y, group["score"]), "PR_AUC": average_precision_score(y, group["score"]),
            "anomaly_share": float(y.mean()), "flag_all_F1": float(2 * y.sum() / (y.sum() + len(y))),
            "false_alarm_episodes": len(lengths), "episodes_per_1000_normal": 1000 * len(lengths) / (y == 0).sum(),
            "longest_episode": int(lengths.max()) if len(lengths) else 0,
            "FP_in_long_episodes_%": 100 * lengths[lengths > LONG_EPISODE].sum() / max(lengths.sum(), 1),
            "events_detected": int(own_events["detected"].sum()), "events": len(own_events),
            "mean_event_point_recall": own_events["point_recall"].mean(),
            "median_delay_samples": own_events["delay_samples"].median()
        })
    return pd.DataFrame(records), pd.DataFrame(event_records)


# --------------------------------------------------------------------------------------------------------------
# 3. REHEARSAL ON VALIDATION
# --------------------------------------------------------------------------------------------------------------
print("\n2. REHEARSAL ON VALIDATION (HOLDOUT STILL CLOSED)")
print("-" * 110)

validation_df, _ = evaluate(predict_partition("Validation", list(models)))
saved_validation = pd.read_csv(FREEZE_DIR + "/validation_comparison.csv")
rehearsal = validation_df.merge(saved_validation, on=KEYS, suffixes=("", "_saved"))
rehearsal_columns = ["TP", "FP", "FN", "TN", "false_alarm_episodes", "longest_episode", "events_detected", "events"]
rehearsal["difference"] = pd.concat([(rehearsal[c] - rehearsal[c + "_saved"]).abs() for c in rehearsal_columns], axis=1).max(axis=1)
is_primary = np.array([tuple(r) in primary_keys.values() for r in rehearsal[KEYS].to_numpy()])
cell55_check("The two selected models reproduce their Cell 54 Validation results exactly",
             len(rehearsal) == 12 and is_primary.sum() == 2 and (rehearsal.loc[is_primary, "difference"] == 0).all(),
             f"largest count difference {int(rehearsal.loc[is_primary, 'difference'].max())}", required=True)
# A different processor can round a score at the threshold differently, so a few samples may change for the others.
cell55_check("The other ten configurations reproduce their Validation results (at most 5 samples different)",
             (rehearsal["difference"] <= 5).all(), f"largest count difference {int(rehearsal['difference'].max())}", required=True)
print(f"Largest difference from Cell 54 in any count: {int(rehearsal['difference'].max())}")

train_df, _ = evaluate(predict_partition("Train", list(primary_keys.values())))
print("Train results calculated for the two selected models, to measure overfitting.")

# --------------------------------------------------------------------------------------------------------------
# 4. OPEN HOLDOUT ONCE
# --------------------------------------------------------------------------------------------------------------
print("\n3. HOLDOUT")
print("-" * 110)

if os.path.exists(HOLDOUT_RECORD):
    with open(HOLDOUT_RECORD, encoding="utf-8") as file:
        holdout_record = json.load(file)
    cell55_check("Saved Holdout predictions belong to this freeze and are unchanged",
                 holdout_record["frozen_models_sha256"] == freeze["frozen_models_sha256"]
                 and os.path.exists(HOLDOUT_PREDICTIONS)
                 and file_sha256(HOLDOUT_PREDICTIONS) == holdout_record["predictions_sha256"], required=True)
    holdout_status = f"ALREADY EVALUATED at {holdout_record['evaluated_utc']}. Showing the saved predictions."
else:
    os.makedirs(HOLDOUT_DIR, exist_ok=True)
    predict_partition("Holdout", list(models)).to_csv(
        HOLDOUT_PREDICTIONS, index=False, compression={"method": "gzip", "compresslevel": 4})
    holdout_record = {
        "evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "frozen_utc": freeze["frozen_utc"],
        "frozen_models_sha256": freeze["frozen_models_sha256"], "predictions_sha256": file_sha256(HOLDOUT_PREDICTIONS),
        "warning": "Do not change the frozen system because of these results."
    }
    with open(HOLDOUT_RECORD, "w", encoding="utf-8") as file:
        json.dump(holdout_record, file, indent=2)
    holdout_status = f"EVALUATED ONCE at {holdout_record['evaluated_utc']}"
print(holdout_status)

holdout_predictions = pd.read_csv(HOLDOUT_PREDICTIONS)
holdout_df, holdout_events_df = evaluate(holdout_predictions)
holdout_df["role"] = ["Final result" if tuple(r) in primary_keys.values() else "Comparison only"
                      for r in holdout_df[KEYS].to_numpy()]

cell55_check("Holdout predictions use exactly the 17 Holdout channels", set(holdout_predictions["channel"])
             == {c for s in SPACECRAFT for c in channels[(s, "Holdout")]})
cell55_check("Holdout rows and anomalies match Cell 33", all(
    (r["TP"] + r["FP"] + r["FN"] + r["TN"], r["TP"] + r["FN"]) == EXPECTED_HOLDOUT[r["spacecraft"]]
    for _, r in holdout_df.iterrows()) and len(holdout_df) == 12, EXPECTED_HOLDOUT)
expected_events = {s: sum(len(label_map[c]) for c in channels[(s, "Holdout")]) for s in SPACECRAFT}
cell55_check("Every labelled Holdout interval is evaluated for every configuration",
             all(r["events"] == expected_events[r["spacecraft"]] for _, r in holdout_df.iterrows()), expected_events)
cell55_check("Scores are finite", np.isfinite(holdout_predictions["score"]).all())

# --------------------------------------------------------------------------------------------------------------
# 5. FINAL RESULT
# --------------------------------------------------------------------------------------------------------------
print("\n4. FINAL RESULT: THE TWO SELECTED MODELS")
print("-" * 110)

splits = []
for partition, table in [("Train", train_df), ("Validation", validation_df), ("Holdout", holdout_df)]:
    chosen = table[[tuple(r) in primary_keys.values() for r in table[KEYS].to_numpy()]].copy()
    chosen.insert(1, "partition", partition)
    splits.append(chosen)
cell55_splits_df = pd.concat(splits, ignore_index=True)
cell55_splits_df = pd.concat([cell55_splits_df[cell55_splits_df["spacecraft"] == s] for s in SPACECRAFT], ignore_index=True)
with pd.option_context("display.width", 250, "display.max_columns", 40):
    print("Point-level results. The Train rows were used for fitting, so they are optimistic.")
    print(cell55_splits_df[["spacecraft", "configuration", "partition", "accuracy", "precision", "recall", "specificity",
                            "FPR", "F1", "flag_all_F1", "ROC_AUC", "PR_AUC", "anomaly_share"]].round(4).to_string(index=False))
    print("\nEvent and false-alarm results (delays are in samples, not seconds)")
    print(cell55_splits_df[["spacecraft", "partition", "events_detected", "events", "mean_event_point_recall",
                            "median_delay_samples", "false_alarm_episodes", "episodes_per_1000_normal", "longest_episode",
                            "FP_in_long_episodes_%"]].round(3).to_string(index=False))

# Uncertainty: resample whole Holdout channels.
rng = np.random.default_rng(SEED)
channel_records, interval_records = [], []
for spacecraft, key in primary_keys.items():
    own = holdout_predictions[(holdout_predictions[KEYS] == list(key)).all(axis=1)]
    counts = []
    for channel, group in own.groupby("channel"):
        metrics = point_metrics(group["y_true"].to_numpy(), group["y_pred"].to_numpy())
        channel_records.append({"spacecraft": spacecraft, "channel": channel, "samples": len(group), **metrics})
        counts.append([metrics[k] for k in ["TP", "FP", "FN", "TN"]])
    counts = np.array(counts)
    draws = counts[rng.integers(0, len(counts), size=(5000, len(counts)))].sum(axis=1)
    tp, fp, fn, tn = draws.T
    f1, flag_all = 2 * tp / (2 * tp + fp + fn), 2 * (tp + fn) / (2 * (tp + fn) + fp + tn)
    for metric, values in {"F1": f1, "recall": tp / (tp + fn), "FPR": fp / (fp + tn),
                           "recall minus FPR": tp / (tp + fn) - fp / (fp + tn),
                           "F1 minus flag-every-sample F1": f1 - flag_all}.items():
        total = counts.sum(axis=0)
        exact = {"F1": 2 * total[0] / (2 * total[0] + total[1] + total[2]), "recall": total[0] / (total[0] + total[2]),
                 "FPR": total[1] / (total[1] + total[3])}
        exact["recall minus FPR"] = exact["recall"] - exact["FPR"]
        positives = total[0] + total[2]
        exact["F1 minus flag-every-sample F1"] = exact["F1"] - 2 * positives / (positives + total.sum())
        interval_records.append({"spacecraft": spacecraft, "metric": metric, "holdout_value": exact[metric],
                                 "95%_low": np.percentile(values, 2.5), "95%_high": np.percentile(values, 97.5)})
cell55_channel_df, cell55_interval_df = pd.DataFrame(channel_records), pd.DataFrame(interval_records)
print("\n95% intervals from resampling Holdout channels (11 SMAP, 6 MSL):")
print(cell55_interval_df.round(4).to_string(index=False))

print("\nResults by Holdout channel:")
print(cell55_channel_df[["spacecraft", "channel", "samples", "TP", "FP", "FN", "TN", "precision", "recall", "FPR", "F1"]]
      .round(3).to_string(index=False))

# Planned before opening Holdout: SMAP channels D-3 and D-4 closely follow D-1, which is in Train.
related = cell55_channel_df["channel"].isin(["D-3", "D-4"])
if related.any():
    rest = cell55_channel_df[(cell55_channel_df["spacecraft"] == "SMAP") & ~related][["TP", "FP", "FN", "TN"]].sum()
    print(f"\nSMAP without D-3 and D-4, which resemble Train channel D-1: "
          f"F1 {2 * rest['TP'] / (2 * rest['TP'] + rest['FP'] + rest['FN']):.4f}, "
          f"recall {rest['TP'] / (rest['TP'] + rest['FN']):.4f}, FPR {rest['FP'] / (rest['FP'] + rest['TN']):.4f}")

# --------------------------------------------------------------------------------------------------------------
# 6. COMPARISON MODELS
# --------------------------------------------------------------------------------------------------------------
print("\n5. ALL SIX CONFIGURATIONS ON HOLDOUT (THE OTHER TEN ARE FOR COMPARISON ONLY)")
print("-" * 110)
cell55_comparison_df = holdout_df.merge(validation_df[KEYS + ["F1", "recall", "FPR"]], on=KEYS, suffixes=("", "_validation"))
with pd.option_context("display.width", 250, "display.max_columns", 40):
    print(cell55_comparison_df[["spacecraft", "configuration", "role", "accuracy", "precision", "recall", "FPR", "F1",
                                "F1_validation", "ROC_AUC", "PR_AUC", "events_detected", "events",
                                "episodes_per_1000_normal"]].round(4).to_string(index=False))

# --------------------------------------------------------------------------------------------------------------
# 7. CHARTS
# --------------------------------------------------------------------------------------------------------------
INK, MUTED, GRAY, BLUE = "#191919", "#666666", "#c4c4c4", "#257de0"
PARTITION_COLORS = {"Train": "#d5d5d5", "Validation": "#9dc8f7", "Holdout": BLUE}
STYLE = {"font.size": 10, "text.color": INK, "axes.edgecolor": GRAY, "axes.titlesize": 10.5, "axes.titlelocation": "left",
         "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
         "xtick.color": MUTED, "ytick.color": INK, "axes.labelcolor": MUTED}
LABEL_BOX = {"facecolor": "white", "edgecolor": "none", "pad": 1}
figures = {}
with plt.rc_context(STYLE):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    for ax, spacecraft in zip(axes, SPACECRAFT):
        r = holdout_df[[tuple(v) == primary_keys[spacecraft] for v in holdout_df[KEYS].to_numpy()]].iloc[0]
        matrix = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]], dtype=float)
        shares = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(shares, cmap="Blues", vmin=0, vmax=1.3)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(matrix[i, j]):,}\n{shares[i, j]:.1%} of row", ha="center", va="center", fontsize=12,
                        color="white" if shares[i, j] > 0.75 else INK)
        ax.set_xticks([0, 1], ["Predicted normal", "Predicted anomaly"])
        ax.set_yticks([0, 1], ["Normal", "Anomaly"])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(f"{spacecraft}: {r['configuration']}")
    fig.suptitle("Holdout confusion matrices", x=0.01, ha="left", fontsize=13)
    figures["07_holdout_confusion_matrices.png"] = fig
    plt.show()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), layout="constrained", sharey=True)
    metrics = ["precision", "recall", "F1", "FPR"]
    for ax, spacecraft in zip(axes, SPACECRAFT):
        table = cell55_splits_df[cell55_splits_df["spacecraft"] == spacecraft].set_index("partition")
        for offset, (partition, color) in zip([-0.27, 0, 0.27], PARTITION_COLORS.items()):
            positions = np.arange(len(metrics)) + offset
            ax.bar(positions, table.loc[partition, metrics].astype(float), width=0.25, color=color, label=partition)
            for x, value in zip(positions, table.loc[partition, metrics]):
                ax.text(x, value + 0.012, f"{value:.2f}", ha="center", fontsize=9)
        ax.set_xticks(range(len(metrics)), ["Precision", "Recall", "F1", "False-positive rate\n(lower is better)"])
        ax.tick_params(length=0)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{spacecraft}: {table['configuration'].iloc[0]}")
    axes[0].legend(frameon=False, ncol=3, loc="upper left")
    fig.suptitle("Selected models on Train, Validation and Holdout", x=0.01, ha="left", fontsize=13)
    figures["08_train_validation_holdout.png"] = fig
    plt.show()

    fig, axes = plt.subplots(2, 4, figsize=(15, 6.6), layout="constrained")
    measures = [("F1", "F1 (higher is better)\ndashed = flag every sample", "{:.3f}"), ("recall", "Recall (higher is better)", "{:.3f}"),
                ("FPR", "False-positive rate (lower is better)", "{:.3f}"),
                ("episodes_per_1000_normal", "False-alarm episodes per 1,000 normal samples\n(lower is better)", "{:.1f}")]
    for row, spacecraft in enumerate(SPACECRAFT):
        table = holdout_df[holdout_df["spacecraft"] == spacecraft]
        final = table["role"] == "Final result"
        for column, (ax, (measure, title, pattern)) in enumerate(zip(axes[row], measures)):
            ax.barh(range(len(table)), table[measure], height=0.6, color=np.where(final, BLUE, GRAY))
            top = table[measure].max()
            if measure == "F1":
                top = max(top, table["flag_all_F1"].iloc[0])
                ax.axvline(table["flag_all_F1"].iloc[0], color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
            for i, value in enumerate(table[measure]):
                ax.text(value + top * 0.03, i, pattern.format(value), va="center", fontsize=9, zorder=3, bbox=LABEL_BOX)
            ax.set_yticks(range(len(table)), [n + ("  (selected)" if f else "") for n, f in zip(table["configuration"], final)]
                          if column == 0 else [""] * len(table))
            ax.invert_yaxis()
            ax.set_xlim(0, top * 1.25)
            ax.set_xticks([])
            ax.tick_params(length=0)
            ax.spines["bottom"].set_visible(False)
            ax.set_title(f"{spacecraft}: {title}" if column == 0 else title)
    fig.suptitle("Holdout results (blue = selected before Holdout, gray = comparison only)", x=0.01, ha="left", fontsize=13)
    figures["09_holdout_all_models.png"] = fig
    plt.show()

    counts = [len(channels[(s, "Holdout")]) for s in SPACECRAFT]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained", height_ratios=counts, sharex=True)
    for row, spacecraft in enumerate(SPACECRAFT):
        table = cell55_channel_df[cell55_channel_df["spacecraft"] == spacecraft].sort_values("recall", ascending=False)
        for column, (ax, measure, title) in enumerate(zip(axes[row], ["recall", "FPR"], [
                "Recall by channel (higher is better)", "False-positive rate by channel (lower is better)"])):
            ax.barh(range(len(table)), table[measure], height=0.6, color=BLUE)
            for i, value in enumerate(table[measure]):
                ax.text(value + 0.012, i, f"{value:.2f}", va="center", fontsize=9)
            ax.set_yticks(range(len(table)), table["channel"] if column == 0 else [""] * len(table))
            ax.invert_yaxis()
            ax.set_xlim(0, 1.08)
            ax.tick_params(length=0)
            ax.set_title(f"{spacecraft}: {title}")
    fig.suptitle("Selected models on each Holdout channel", x=0.01, ha="left", fontsize=13)
    figures["10_holdout_by_channel.png"] = fig
    plt.show()

# --------------------------------------------------------------------------------------------------------------
# 8. SAVE AND AUDIT
# --------------------------------------------------------------------------------------------------------------
print("\n6. INTEGRITY AUDIT")
print("-" * 110)

os.makedirs(FIGURE_DIR, exist_ok=True)
for file_name, fig in figures.items():
    fig.savefig(f"{FIGURE_DIR}/{file_name}", dpi=200, bbox_inches="tight")
for file_name, table in {
    "holdout_all_models.csv": holdout_df, "train_validation_holdout.csv": cell55_splits_df,
    "holdout_by_channel.csv": cell55_channel_df, "holdout_confidence_intervals.csv": cell55_interval_df,
    "holdout_events.csv": holdout_events_df
}.items():
    table.to_csv(f"{HOLDOUT_DIR}/{file_name}", index=False)
cell55_check("Frozen model file is still unchanged",
             file_sha256(FREEZE_DIR + "/frozen_models.joblib") == freeze["frozen_models_sha256"])
cell55_check("Four figures and seven result files saved",
             all(os.path.getsize(f"{FIGURE_DIR}/{f}") > 0 for f in figures) and len(os.listdir(HOLDOUT_DIR)) == 7)

cell55_audit_df = pd.DataFrame(cell55_checks)
for item in cell55_audit_df.itertuples():
    print(f"[{item.status}] {item.check}" + (f"  ({item.details})" if item.details else ""))
failed_checks = cell55_audit_df.loc[cell55_audit_df["status"] == "FAIL", "check"].tolist()
print("\nFiles in " + HOLDOUT_DIR + ":")
for file_name in sorted(os.listdir(HOLDOUT_DIR)):
    print(f"  {file_name} ({os.path.getsize(os.path.join(HOLDOUT_DIR, file_name)) / 1024:.1f} KB)")

print("\n" + LINE)
for spacecraft in SPACECRAFT:
    table = cell55_splits_df[cell55_splits_df["spacecraft"] == spacecraft].set_index("partition")
    h, v = table.loc["Holdout"], table.loc["Validation"]
    print(f"{spacecraft}: {h['configuration']} | Holdout F1 {h['F1']:.4f} (Validation {v['F1']:.4f}) | recall {h['recall']:.4f} "
          f"({v['recall']:.4f}) | FPR {h['FPR']:.4f} ({v['FPR']:.4f}) | flag-every-sample F1 {h['flag_all_F1']:.4f}")
print("Holdout status:", holdout_status)
print(f"Checks passed: {len(cell55_checks) - len(failed_checks)} / {len(cell55_checks)}")
print("Models trained: NONE | Thresholds changed: NONE | The frozen system must not be changed after this point")
print("CELL 55 RESULT:", "PASS" if not failed_checks else "FAIL")
print(LINE)

if failed_checks:
    raise RuntimeError("Cell 55 failed these checks: " + "; ".join(failed_checks))
