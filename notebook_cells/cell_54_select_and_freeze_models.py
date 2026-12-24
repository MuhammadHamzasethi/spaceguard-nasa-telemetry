# ==============================================================================================================
# SPACEGUARD - CELL 54: FINAL VALIDATION-BASED MODEL SELECTION AND FREEZE
# ==============================================================================================================
# PURPOSE
#   Choose one model for SMAP and one for MSL from the six Validation-tested configurations,
#   then freeze the models, thresholds and evaluation plan before the Holdout data are opened.
#
# REQUIRES
#   The files that Cells 54A and 54B saved on Google Drive. No variables from memory are needed,
#   so this cell also works in a new Colab session.
#
# SELECTION RULE (applied separately to SMAP and MSL)
#   1. Drop a configuration if its recall is not higher than its false-positive rate (FPR).
#      Such a model flags anomalies no more often than it flags normal samples.
#   2. Keep the configurations whose F1 is within 0.01 of the best remaining F1.
#      Differences this small are treated as equal performance.
#   3. From those, choose the lowest FPR. Fewer false-alarm episodes breaks a tie.
#
# LIMITATION
#   The rule was written after the Validation results had been seen, and the 0.01 margin is a judgement.
#   Section 5 shows how the choice changes with other margins. Holdout played no part in the rule.
#
# DATA POLICY
#   - No training, no hyperparameter search and no new threshold.
#   - Reads saved Validation predictions only. Does not use Holdout.
#   - An existing freeze is never overwritten.
# ==============================================================================================================

import hashlib
import json
import os
import platform
from datetime import datetime, timezone

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

LINE = "=" * 110
print(LINE)
print("SPACEGUARD - CELL 54: FINAL MODEL SELECTION AND FREEZE")
print(LINE)

cell54_checks = []


def cell54_check(name, passed, details=""):
    """Record one integrity check. Failures are reported together at the end."""
    cell54_checks.append({"check": name, "status": "PASS" if bool(passed) else "FAIL", "details": str(details)})


def file_sha256(path):
    """Fingerprint of a file, used to prove later that it has not changed."""
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


# --------------------------------------------------------------------------------------------------------------
# 1. LOAD THE SAVED FILES
# --------------------------------------------------------------------------------------------------------------
print("\n1. LOADING SAVED VALIDATION RESULTS")
print("-" * 110)

if not os.path.isdir("/content/drive/MyDrive"):
    from google.colab import drive
    drive.mount("/content/drive")

PROJECT_DIR = "/content/drive/MyDrive/SpaceGuard_OEL"
RECOVERY_MODEL_DIR = PROJECT_DIR + "/results/models/recovery_v1"
RECOVERY_EVAL_DIR = PROJECT_DIR + "/results/evaluation/recovery_v1"
FIGURE_DIR = PROJECT_DIR + "/results/figures/recovery_v1"
FREEZE_DIR = PROJECT_DIR + "/results/final_selection_v1"
FREEZE_JSON = FREEZE_DIR + "/frozen_selection.json"
FREEZE_CSV = FREEZE_DIR + "/frozen_selection.csv"
FROZEN_MODELS = FREEZE_DIR + "/frozen_models.joblib"

source_files = {
    "models": RECOVERY_MODEL_DIR + "/validated_models.joblib",
    "predictions": RECOVERY_EVAL_DIR + "/validation_predictions.csv.gz",
    "events": RECOVERY_EVAL_DIR + "/validation_event_results.csv",
    "partition": RECOVERY_EVAL_DIR + "/frozen_channel_partition.csv"
}
for label, path in source_files.items():
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing {label} file: {path}. Run Cell 54A and then Cell 54B first.")
    print("Found:", path)

model_bundle = joblib.load(source_files["models"])
saved_models, saved_thresholds = model_bundle["models"], model_bundle["operating_thresholds"]
predictions = pd.read_csv(source_files["predictions"])
events = pd.read_csv(source_files["events"])
partition_df = pd.read_csv(source_files["partition"])

SPACECRAFT = ["SMAP", "MSL"]
KEYS = ["spacecraft", "model_group", "model"]
F1_MARGIN = 0.01
SEED = 42
SHORT_NAMES = {
    ("Baseline Supervised", "Logistic Regression"): "Baseline Logistic Regression",
    ("Baseline Supervised", "Decision Tree"): "Baseline Decision Tree",
    ("Group-CV Tuned Supervised", "Logistic Regression"): "Tuned Logistic Regression",
    ("Group-CV Tuned Supervised", "Decision Tree"): "Tuned Decision Tree",
    ("K-Means", "K-Means"): "K-Means",
    ("Isolation Forest", "Isolation Forest"): "Isolation Forest"
}

cell54_check("Predictions cover Validation only", set(predictions["partition"]) == {"Validation"})
cell54_check("592,482 prediction rows", len(predictions) == 592482, f"{len(predictions):,}")
cell54_check("Six configurations for each spacecraft", all(
    set(map(tuple, predictions.loc[predictions["spacecraft"] == s, KEYS[1:]].drop_duplicates().to_numpy()))
    == set(SHORT_NAMES) for s in SPACECRAFT) and len(saved_models) == 12)

# --------------------------------------------------------------------------------------------------------------
# 2. VERIFY THE FROZEN PARTITION
# --------------------------------------------------------------------------------------------------------------
print("\n2. FROZEN CHANNEL PARTITION")
print("-" * 110)

channel_column = next((c for c in ["channel", "chan_id", "channel_id"] if c in partition_df.columns), None)
partition_column = next((c for c in ["partition", "experiment_partition", "split"] if c in partition_df.columns), None)
if channel_column is None or partition_column is None:
    raise KeyError("Unexpected columns in the partition file: " + str(list(partition_df.columns)))

partition_counts = partition_df.groupby(["spacecraft", partition_column])[channel_column].nunique().to_dict()
print(pd.Series(partition_counts).unstack()[["Train", "Validation", "Holdout"]].loc[SPACECRAFT].to_string())
validation_channels = set(partition_df.loc[partition_df[partition_column] == "Validation", channel_column])
cell54_check("Partition is SMAP 32/11/11 and MSL 16/5/6", partition_counts == {
    ("SMAP", "Train"): 32, ("SMAP", "Validation"): 11, ("SMAP", "Holdout"): 11,
    ("MSL", "Train"): 16, ("MSL", "Validation"): 5, ("MSL", "Holdout"): 6})
cell54_check("No channel appears in two partitions", not partition_df[channel_column].duplicated().any())
cell54_check("Predictions use exactly the 16 Validation channels", set(predictions["channel"]) == validation_channels)

# --------------------------------------------------------------------------------------------------------------
# 3. COMPARE THE SIX CONFIGURATIONS
# --------------------------------------------------------------------------------------------------------------
print("\n3. VALIDATION COMPARISON")
print("-" * 110)

LONG_EPISODE = 20  # Same limit as the longest category in Cell 51.
comparison_records, channel_counts, delay_records = [], {}, []
for key, group in predictions.groupby(KEYS, sort=False):
    spacecraft, model_group, model = key
    group = group.sort_values(["channel", "sequence_position"], kind="stable")
    y, p = group["y_true"].to_numpy(), group["y_pred"].to_numpy()
    channel, position = group["channel"].to_numpy(), group["sequence_position"].to_numpy()
    tp, fp = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum())
    fn, tn = int(((y == 1) & (p == 0)).sum()), int(((y == 0) & (p == 0)).sum())

    # A false-alarm episode is a run of consecutive false positives in one channel, as in Cell 51.
    false_alarm = (y == 0) & (p == 1)
    continues = np.r_[False, false_alarm[:-1] & (channel[1:] == channel[:-1]) & (position[1:] == position[:-1] + 1)]
    episode_id = np.cumsum(false_alarm & ~continues)[false_alarm]
    lengths = np.bincount(episode_id)[1:] if fp else np.array([], dtype=int)

    model_events = events[(events["model_group"] == model_group) & (events["model"] == model)
                          & events["channel"].isin(set(channel))]
    for event in model_events.itertuples():
        hits = position[(channel == event.channel) & (position >= event.start) & (position <= event.end) & (p == 1)]
        delay_records.append({**dict(zip(KEYS, key)), "channel": event.channel, "start": event.start, "end": event.end,
                              "delay_samples": int(hits.min() - event.start) if len(hits) else np.nan})
    delays = [d["delay_samples"] for d in delay_records if (d["spacecraft"], d["model_group"], d["model"]) == key]

    comparison_records.append({
        "spacecraft": spacecraft, "configuration": SHORT_NAMES[(model_group, model)], "model_group": model_group,
        "model": model, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "accuracy": (tp + tn) / len(y), "precision": tp / (tp + fp), "recall": tp / (tp + fn),
        "specificity": tn / (tn + fp), "FPR": fp / (fp + tn), "F1": 2 * tp / (2 * tp + fp + fn),
        "false_alarm_episodes": len(lengths), "episodes_per_1000_normal": 1000 * len(lengths) / (fp + tn),
        "longest_episode": int(lengths.max()) if len(lengths) else 0,
        "FP_in_long_episodes_%": 100 * lengths[lengths > LONG_EPISODE].sum() / fp if fp else 0.0,
        "events_detected": int(model_events["detected"].sum()), "events": len(model_events),
        "mean_event_point_recall": model_events["point_recall"].mean(),
        "median_delay_samples": float(np.nanmedian(delays))
    })
    channel_counts[key] = np.array([
        [((y == 1) & (p == 1) & (channel == c)).sum(), ((y == 0) & (p == 1) & (channel == c)).sum(),
         ((y == 1) & (p == 0) & (channel == c)).sum(), ((y == 0) & (channel == c)).sum()]
        for c in sorted(set(channel))
    ])

cell54_comparison_df = pd.DataFrame(comparison_records)
flag_all_f1 = {}
for spacecraft in SPACECRAFT:
    first = cell54_comparison_df[cell54_comparison_df["spacecraft"] == spacecraft].iloc[0]
    positives, total = first["TP"] + first["FN"], first["TP"] + first["FN"] + first["FP"] + first["TN"]
    flag_all_f1[spacecraft] = float(2 * positives / (positives + total))

with pd.option_context("display.width", 250, "display.max_columns", 40):
    print("Point-level results")
    print(cell54_comparison_df[["spacecraft", "configuration", "accuracy", "precision", "recall", "specificity",
                                "FPR", "F1"]].round(4).to_string(index=False))
    print("\nEvent and false-alarm results (delays are in samples, not seconds)")
    print(cell54_comparison_df[["spacecraft", "configuration", "events_detected", "events", "mean_event_point_recall",
                                "median_delay_samples", "false_alarm_episodes", "episodes_per_1000_normal",
                                "longest_episode", "FP_in_long_episodes_%"]].round(3).to_string(index=False))
print("\nReference: F1 from flagging every sample as an anomaly: "
      + ", ".join(f"{s} {v:.4f}" for s, v in flag_all_f1.items()))

totals = cell54_comparison_df[["TP", "FP", "FN", "TN"]].sum().to_dict()
cell54_check("Counts match Cell 51 (TP 29,969, FP 156,592, FN 45,157, TN 360,764, within 0.1%)", all(
    abs(totals[k] - v) <= 0.001 * len(predictions)
    for k, v in {"TP": 29969, "FP": 156592, "FN": 45157, "TN": 360764}.items()), totals)
total_episodes = int(cell54_comparison_df["false_alarm_episodes"].sum())
cell54_check("False-alarm episodes match Cell 51 (22,220, within 1%)", abs(total_episodes - 22220) <= 222,
             f"{total_episodes:,}")
cell54_check("118 of 120 events detected, as in Cell 52", cell54_comparison_df["events_detected"].sum() == 118
             and cell54_comparison_df["events"].sum() == 120)

# --------------------------------------------------------------------------------------------------------------
# 4. APPLY THE SELECTION RULE
# --------------------------------------------------------------------------------------------------------------
print("\n4. SELECTION")
print("-" * 110)


def apply_rule(table, margin):
    """Return the chosen row and each configuration's status for one spacecraft."""
    status = pd.Series("", index=table.index)
    eligible = table["recall"] > table["FPR"]
    status[~eligible] = "Dropped in step 1: recall is not above FPR"
    if not eligible.any():
        raise RuntimeError("No configuration passes step 1, so the rule cannot select a model.")
    close = eligible & (table["F1"] >= table.loc[eligible, "F1"].max() - margin)
    status[eligible & ~close] = "Dropped in step 2: F1 too far below the best"
    ranked = table[close].sort_values(["FPR", "false_alarm_episodes"])
    status[close] = "Dropped in step 3: higher FPR"
    status[ranked.index[0]] = "SELECTED"
    return ranked.iloc[0], status


selected_rows = {}
cell54_comparison_df["selection_status"] = ""
for spacecraft in SPACECRAFT:
    table = cell54_comparison_df[cell54_comparison_df["spacecraft"] == spacecraft]
    selected_rows[spacecraft], status = apply_rule(table, F1_MARGIN)
    cell54_comparison_df.loc[status.index, "selection_status"] = status
    print(f"\n{spacecraft}")
    print(cell54_comparison_df.loc[status.index, ["configuration", "F1", "recall", "FPR", "selection_status"]]
          .round(4).to_string(index=False))
cell54_check("Exactly one configuration selected for each spacecraft",
             (cell54_comparison_df["selection_status"] == "SELECTED").groupby(cell54_comparison_df["spacecraft"])
             .sum().eq(1).all())

# --------------------------------------------------------------------------------------------------------------
# 5. HOW STABLE IS THE CHOICE?
# --------------------------------------------------------------------------------------------------------------
print("\n5. STABILITY OF THE CHOICE")
print("-" * 110)

sensitivity_df = pd.DataFrame([
    {"F1 margin": margin, **{s: apply_rule(cell54_comparison_df[cell54_comparison_df["spacecraft"] == s], margin)[0]
                             ["configuration"] for s in SPACECRAFT}}
    for margin in [0.0, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03]
])
print("Selected model for different F1 margins (the rule uses 0.01):")
print(sensitivity_df.to_string(index=False))


def f1_from_counts(counts):
    """F1 from summed TP, FP and FN. The last axis holds TP, FP, FN and the normal count."""
    return 2 * counts[..., 0] / (2 * counts[..., 0] + counts[..., 1] + counts[..., 2])


# Resample whole channels, because samples from one channel are not independent.
bootstrap_records = []
rng = np.random.default_rng(SEED)
for spacecraft in SPACECRAFT:
    chosen = selected_rows[spacecraft]
    chosen_counts = channel_counts[(spacecraft, chosen["model_group"], chosen["model"])]
    draws = rng.integers(0, len(chosen_counts), size=(5000, len(chosen_counts)))
    chosen_f1 = f1_from_counts(chosen_counts[draws].sum(axis=1))
    rivals = {}
    others = cell54_comparison_df[(cell54_comparison_df["spacecraft"] == spacecraft)
                                  & (cell54_comparison_df["selection_status"] != "SELECTED")]
    runner_up = others.sort_values("F1", ascending=False).iloc[0]
    rivals[runner_up["configuration"]] = channel_counts[(spacecraft, runner_up["model_group"], runner_up["model"])]
    flag_all = np.column_stack([chosen_counts[:, 0] + chosen_counts[:, 2], chosen_counts[:, 3],
                                np.zeros(len(chosen_counts), dtype=int), chosen_counts[:, 3]])
    rivals["Flag every sample"] = flag_all
    for name, counts in rivals.items():
        difference = chosen_f1 - f1_from_counts(counts[draws].sum(axis=1))
        bootstrap_records.append({
            "spacecraft": spacecraft, "selected": chosen["configuration"], "compared_with": name,
            "F1_difference": float(f1_from_counts(chosen_counts.sum(axis=0)) - f1_from_counts(counts.sum(axis=0))),
            "95%_low": float(np.percentile(difference, 2.5)), "95%_high": float(np.percentile(difference, 97.5))
        })
cell54_bootstrap_df = pd.DataFrame(bootstrap_records)
print("\nF1 difference (selected minus other), with a 95% interval from resampling Validation channels:")
print(cell54_bootstrap_df.round(4).to_string(index=False))
print("An interval that contains 0 means that Validation cannot separate the two options.")

# --------------------------------------------------------------------------------------------------------------
# 6. CHART
# --------------------------------------------------------------------------------------------------------------
INK, MUTED, BLUE, GRAY = "#191919", "#666666", "#257de0", "#c4c4c4"
with plt.rc_context({"font.size": 10, "text.color": INK, "axes.edgecolor": GRAY, "axes.titlesize": 10,
                     "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.bottom": False, "figure.facecolor": "white", "axes.facecolor": "white"}):
    selection_figure, axes = plt.subplots(2, 4, figsize=(15, 6.6), layout="constrained")
    measures = [("F1", "F1 (higher is better)", "{:.3f}"), ("recall", "Recall (higher is better)", "{:.3f}"),
                ("FPR", "False-positive rate (lower is better)", "{:.3f}"),
                ("episodes_per_1000_normal", "False-alarm episodes per 1,000 normal samples\n(lower is better)", "{:.1f}")]
    for row, spacecraft in enumerate(SPACECRAFT):
        table = cell54_comparison_df[cell54_comparison_df["spacecraft"] == spacecraft]
        colors = [BLUE if s == "SELECTED" else GRAY for s in table["selection_status"]]
        for column, (ax, (measure, title, pattern)) in enumerate(zip(axes[row], measures)):
            ax.barh(range(len(table)), table[measure], height=0.6, color=colors)
            top = table[measure].max()
            if measure == "F1":
                ax.axvline(flag_all_f1[spacecraft], color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
                title += "\ndashed = flag every sample"
            for i, value in enumerate(table[measure]):
                ax.text(value + top * 0.03, i, pattern.format(value), va="center", fontsize=9, zorder=3,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
            names = [n + ("  (selected)" if s == "SELECTED" else "")
                     for n, s in zip(table["configuration"], table["selection_status"])]
            ax.set_yticks(range(len(table)), names if column == 0 else [""] * len(table))
            ax.invert_yaxis()
            ax.set_xlim(0, top * 1.25)
            ax.set_xticks([])
            ax.tick_params(length=0)
            ax.set_title(f"{spacecraft}: {title}" if column == 0 else title)
    selection_figure.suptitle("Validation results used for the final selection (blue = selected)",
                              x=0.01, ha="left", fontsize=13)
    plt.show()

# --------------------------------------------------------------------------------------------------------------
# 7. FREEZE
# --------------------------------------------------------------------------------------------------------------
print("\n7. FREEZE RECORD")
print("-" * 110)

rationale = {}
for spacecraft in SPACECRAFT:
    chosen = selected_rows[spacecraft]
    table = cell54_comparison_df[cell54_comparison_df["spacecraft"] == spacecraft]
    eligible = table[table["recall"] > table["FPR"]].sort_values("F1", ascending=False)
    best = eligible.iloc[0]
    if best["configuration"] == chosen["configuration"]:
        text = f"It has the best F1 ({chosen['F1']:.4f}) of the configurations whose recall is above their FPR"
        rivals = eligible[(eligible["F1"] >= best["F1"] - F1_MARGIN) & (eligible.index != best.name)]
        if len(rivals):
            text += f", and a lower FPR ({chosen['FPR']:.1%}) than {rivals.iloc[0]['configuration']} ({rivals.iloc[0]['FPR']:.1%})"
        text += "."
    else:
        text = (f"Its F1 ({chosen['F1']:.4f}) is within {F1_MARGIN} of the best ({best['configuration']}, {best['F1']:.4f}), "
                f"and its FPR is lower ({chosen['FPR']:.1%} against {best['FPR']:.1%}). "
                f"The cost is lower recall ({chosen['recall']:.1%} against {best['recall']:.1%}).")
        if chosen["false_alarm_episodes"] > best["false_alarm_episodes"]:
            text += (f" It also raises more separate false alarms ({chosen['false_alarm_episodes']:,} against "
                     f"{best['false_alarm_episodes']:,}), but they are short: the longest lasts "
                     f"{chosen['longest_episode']:,} samples against {best['longest_episode']:,}.")
    if chosen["F1"] <= flag_all_f1[spacecraft]:
        text += f" Its F1 is below the F1 from flagging every sample ({flag_all_f1[spacecraft]:.4f}), so it is a weak detector."
    rationale[spacecraft] = text


def configuration_record(key):
    """Everything needed to reproduce one frozen configuration."""
    spacecraft, model_group, model_name = key
    fitted, operating = saved_models[key], saved_thresholds[key]
    final_step = fitted.steps[-1][1] if hasattr(fitted, "steps") else fitted
    if hasattr(fitted, "steps"):
        preprocessing = "11 causal temporal features, then the StandardScaler inside the pipeline (fitted on Train)"
    elif operating["input_type"] == "Scaled":
        preprocessing = "11 causal temporal features, then the Cell 34 StandardScaler (fitted on Train)"
    else:
        preprocessing = "11 causal temporal features, no scaling"
    return {
        "spacecraft": spacecraft, "model_family": type(final_step).__name__,
        "model_name": SHORT_NAMES[(model_group, model_name)], "model_group": model_group, "model": model_name,
        "configuration_source": operating["source_cell"],
        "hyperparameters": {k: v for k, v in final_step.get_params().items()
                            if v is None or isinstance(v, (int, float, str, bool))},
        "threshold": float(operating["threshold"]), "threshold_source": operating["threshold_source"],
        "decision_rule": operating["decision_rule"], "score_direction": "Higher score = more anomalous",
        "feature_count": int(fitted.n_features_in_), "preprocessing": preprocessing,
        "training_partition": f"Train, {partition_counts[(spacecraft, 'Train')]} {spacecraft} channels"
    }


primary_keys = {s: (s, selected_rows[s]["model_group"], selected_rows[s]["model"]) for s in SPACECRAFT}
metric_columns = ["accuracy", "precision", "recall", "specificity", "FPR", "F1", "false_alarm_episodes",
                  "episodes_per_1000_normal", "longest_episode", "events_detected", "events",
                  "mean_event_point_recall", "median_delay_samples"]
primary_records = []
for spacecraft, key in primary_keys.items():
    metrics = {m: float(selected_rows[spacecraft][m]) for m in metric_columns}
    primary_records.append({**configuration_record(key), "selection_rationale": rationale[spacecraft],
                            "validation_metrics": metrics})
    print(f"{spacecraft}: {SHORT_NAMES[key[1:]]}\n  {rationale[spacecraft]}")

cell54_check("Selected models have the expected feature counts (SMAP 36, MSL 66)",
             {r["spacecraft"]: r["feature_count"] for r in primary_records} == {"SMAP": 36, "MSL": 66})
cell54_check("Frozen thresholds equal the thresholds used in Validation", all(
    np.allclose(predictions.loc[(predictions[KEYS] == list(k)).all(axis=1), "threshold"], t["threshold"], rtol=1e-9)
    for k, t in saved_thresholds.items()))

failed_before_saving = [c["check"] for c in cell54_checks if c["status"] == "FAIL"]
freeze_status = "NOT FROZEN"
if not failed_before_saving:
    if os.path.exists(FREEZE_JSON):
        with open(FREEZE_JSON, encoding="utf-8") as file:
            existing = json.load(file)
        same = ([(r["spacecraft"], r["model_group"], r["model"], r["threshold"]) for r in existing["primary_models"]]
                == [(r["spacecraft"], r["model_group"], r["model"], r["threshold"]) for r in primary_records])
        cell54_check("Existing freeze has the same selection and was not overwritten", same, existing["frozen_utc"])
        cell54_check("Frozen model file is unchanged", os.path.exists(FROZEN_MODELS)
                     and file_sha256(FROZEN_MODELS) == existing["frozen_models_sha256"])
        freeze_status = f"ALREADY FROZEN at {existing['frozen_utc']}, left unchanged"
    else:
        os.makedirs(FREEZE_DIR, exist_ok=True)
        os.makedirs(FIGURE_DIR, exist_ok=True)
        joblib.dump({
            "models": saved_models, "operating_thresholds": saved_thresholds, "scalers": model_bundle["scalers"],
            "primary_keys": primary_keys, "library_versions": model_bundle["library_versions"]
        }, FROZEN_MODELS, compress=3)
        cell54_comparison_df.to_csv(FREEZE_DIR + "/validation_comparison.csv", index=False)
        sensitivity_df.to_csv(FREEZE_DIR + "/selection_margin_sensitivity.csv", index=False)
        cell54_bootstrap_df.to_csv(FREEZE_DIR + "/selection_f1_differences.csv", index=False)
        pd.DataFrame(delay_records).to_csv(FREEZE_DIR + "/validation_detection_delays.csv", index=False)
        selection_figure.savefig(FIGURE_DIR + "/06_model_selection.png", dpi=200, bbox_inches="tight")
        pd.DataFrame([{
            **{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items() if k != "validation_metrics"},
            **{"validation_" + k: v for k, v in r["validation_metrics"].items()}
        } for r in primary_records]).to_csv(FREEZE_CSV, index=False)
        freeze_record = {
            "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "holdout_used": False,
            "selection_rule": {
                "step_1": "Drop configurations with recall <= FPR",
                "step_2": f"Keep configurations with F1 within {F1_MARGIN} of the best remaining F1",
                "step_3": "Choose the lowest FPR, then the fewest false-alarm episodes",
                "disclosure": "The rule was written after the Validation results had been seen."
            },
            "primary_models": primary_records,
            "holdout_plan": {
                "primary": "Score each selected model once on its Holdout channels with the frozen threshold.",
                "secondary": "Score the other ten frozen configurations in the same run, for comparison only.",
                "commitment": "No model, threshold or selection changes after Holdout has been opened."
            },
            "comparison_models": [configuration_record(k) for k in saved_models if k not in primary_keys.values()],
            "flag_every_sample_f1_validation": flag_all_f1,
            "frozen_models_sha256": file_sha256(FROZEN_MODELS), "partition_sha256": file_sha256(source_files["partition"]),
            "library_versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                                 "numpy": np.__version__, "pandas": pd.__version__}
        }
        # The JSON file is written last, so its presence means that the freeze is complete.
        with open(FREEZE_JSON, "w", encoding="utf-8") as file:
            json.dump(freeze_record, file, indent=2)
        reloaded = joblib.load(FROZEN_MODELS)
        cell54_check("Freeze record and models reload correctly", len(reloaded["models"]) == 12
                     and reloaded["primary_keys"] == primary_keys and os.path.getsize(FREEZE_JSON) > 0)
        freeze_status = f"FROZEN at {freeze_record['frozen_utc']}"

# --------------------------------------------------------------------------------------------------------------
# 8. AUDIT
# --------------------------------------------------------------------------------------------------------------
print("\n8. INTEGRITY AUDIT")
print("-" * 110)

cell54_audit_df = pd.DataFrame(cell54_checks)
for item in cell54_audit_df.itertuples():
    print(f"[{item.status}] {item.check}" + (f"  ({item.details})" if item.details else ""))
failed_checks = cell54_audit_df.loc[cell54_audit_df["status"] == "FAIL", "check"].tolist()

if failed_before_saving:
    print("\nNothing was saved because at least one check failed.")
else:
    print("\nFiles in " + FREEZE_DIR + ":")
    for file_name in sorted(os.listdir(FREEZE_DIR)):
        print(f"  {file_name} ({os.path.getsize(os.path.join(FREEZE_DIR, file_name)) / 1024:.1f} KB)")

print("\n" + LINE)
for spacecraft in SPACECRAFT:
    chosen = selected_rows[spacecraft]
    print(f"{spacecraft}: {chosen['configuration']} | threshold {saved_thresholds[primary_keys[spacecraft]]['threshold']} | "
          f"F1 {chosen['F1']:.4f} | recall {chosen['recall']:.4f} | FPR {chosen['FPR']:.4f}")
print("Freeze status:", freeze_status)
print(f"Checks passed: {len(cell54_checks) - len(failed_checks)} / {len(cell54_checks)}")
print("Models trained: NONE | New thresholds chosen: NONE | Holdout: NOT USED")
print("CELL 54 RESULT:", "PASS" if not failed_checks else "FAIL")
print(LINE)

if failed_checks:
    raise RuntimeError("Cell 54 failed these checks: " + "; ".join(failed_checks))
