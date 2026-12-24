# ==============================================================================================================
# SPACEGUARD - CELL 56: FINAL MODEL COMPARISON
# ==============================================================================================================
#
# PURPOSE
#   Compare baseline, tuned and unsupervised models, Validation with Holdout, and SMAP with MSL.
#
# REQUIRES
#   The result files saved by Cells 54 and 55 on Google Drive.
#   No variables from memory are needed, so this cell also works in a new Colab session.
#
# TWO SEPARATE STAGES
#   - Model selection used Validation only and was frozen in Cell 54.
#   - Final evaluation used Holdout once, in Cell 55.
#   Holdout differences between models are described here. They do not change the selected models.
#
# DATA POLICY
#   Reads saved predictions and tables only. No telemetry is loaded, no model is loaded and nothing is trained.
# ==============================================================================================================

import hashlib
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LINE = "=" * 110
print(LINE)
print("SPACEGUARD - CELL 56: FINAL MODEL COMPARISON")
print("Holdout results are described here. They must not be used to change the selected models.")
print(LINE)

cell56_checks = []


def cell56_check(name, passed, details="", required=False):
    """Record one check. A failed required check stops the cell at once."""
    cell56_checks.append({"check": name, "status": "PASS" if bool(passed) else "FAIL", "details": str(details)})
    if required and not passed:
        raise RuntimeError(f"Stopped. Failed check: {name} {details}")


def file_sha256(path):
    """Fingerprint of a file."""
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


# --------------------------------------------------------------------------------------------------------------
# 1. LOAD SAVED RESULTS
# --------------------------------------------------------------------------------------------------------------
if not os.path.isdir("/content/drive/MyDrive"):
    from google.colab import drive
    drive.mount("/content/drive")

PROJECT_DIR = "/content/drive/MyDrive/SpaceGuard_OEL"
FREEZE_DIR = PROJECT_DIR + "/results/final_selection_v1"
HOLDOUT_DIR = PROJECT_DIR + "/results/holdout_evaluation_v1"
FIGURE_DIR = PROJECT_DIR + "/results/figures/recovery_v1"
OUTPUT_DIR = PROJECT_DIR + "/results/final_comparison_v1"

for path in [FREEZE_DIR + "/frozen_selection.json", FREEZE_DIR + "/validation_comparison.csv",
             HOLDOUT_DIR + "/holdout_record.json", HOLDOUT_DIR + "/holdout_predictions.csv.gz",
             HOLDOUT_DIR + "/holdout_all_models.csv"]:
    if not os.path.isfile(path):
        raise FileNotFoundError("Missing file: " + path + ". Cells 54 and 55 must be complete first.")

with open(FREEZE_DIR + "/frozen_selection.json", encoding="utf-8") as file:
    freeze = json.load(file)
with open(HOLDOUT_DIR + "/holdout_record.json", encoding="utf-8") as file:
    holdout_record = json.load(file)
cell56_check("Holdout predictions are unchanged since Cell 55",
             file_sha256(HOLDOUT_DIR + "/holdout_predictions.csv.gz") == holdout_record["predictions_sha256"], required=True)
cell56_check("Holdout was evaluated with the models frozen in Cell 54",
             holdout_record["frozen_models_sha256"] == freeze["frozen_models_sha256"], required=True)
cell56_check("The models were frozen before Holdout was evaluated",
             pd.Timestamp(freeze["frozen_utc"]) < pd.Timestamp(holdout_record["evaluated_utc"]),
             f"{freeze['frozen_utc']} then {holdout_record['evaluated_utc']}", required=True)

KEYS = ["spacecraft", "model_group", "model"]
SPACECRAFT = ["SMAP", "MSL"]
COUNTS = ["TP", "FP", "FN", "TN"]
CONFIGURATIONS = ["Baseline Logistic Regression", "Baseline Decision Tree", "Tuned Logistic Regression",
                  "Tuned Decision Tree", "K-Means", "Isolation Forest"]
TYPES = {"Baseline Logistic Regression": "Baseline", "Baseline Decision Tree": "Baseline",
         "Tuned Logistic Regression": "Tuned", "Tuned Decision Tree": "Tuned",
         "K-Means": "Unsupervised", "Isolation Forest": "Unsupervised"}
SEED = 42
selected = {r["spacecraft"]: r["model_name"] for r in freeze["primary_models"]}

validation_df = pd.read_csv(FREEZE_DIR + "/validation_comparison.csv")
holdout_df = pd.read_csv(HOLDOUT_DIR + "/holdout_all_models.csv")
predictions = pd.read_csv(HOLDOUT_DIR + "/holdout_predictions.csv.gz")
cell56_check("Both partitions contain the same 12 configurations",
             len(validation_df) == len(holdout_df) == 12
             and all(set(t.loc[t["spacecraft"] == s, "configuration"]) == set(CONFIGURATIONS)
                     for t in [validation_df, holdout_df] for s in SPACECRAFT), required=True)

# Count TP, FP, FN and TN again from the saved predictions, for each channel.
outcome = np.select([(predictions["y_true"] == 1) & (predictions["y_pred"] == 1), (predictions["y_true"] == 0) & (predictions["y_pred"] == 1),
                     (predictions["y_true"] == 1) & (predictions["y_pred"] == 0)], ["TP", "FP", "FN"], default="TN")
channel_counts = (predictions.assign(outcome=outcome).groupby(KEYS + ["channel", "outcome"]).size()
                  .unstack(fill_value=0).reindex(columns=COUNTS, fill_value=0).reset_index())
channel_counts = channel_counts.merge(holdout_df[KEYS + ["configuration"]], on=KEYS)
recount = channel_counts.groupby(["spacecraft", "configuration"])[COUNTS].sum()
cell56_check("Counting the saved predictions again gives the Cell 55 results",
             (recount == holdout_df.set_index(["spacecraft", "configuration"])[COUNTS].reindex(recount.index)).all().all(),
             required=True)


def f1_score_from(counts):
    """F1 from an array whose last axis is TP, FP, FN, TN."""
    return 2 * counts[..., 0] / np.maximum(2 * counts[..., 0] + counts[..., 1] + counts[..., 2], 1)


def flag_all_f1(counts):
    """F1 of a rule that flags every sample."""
    positives = counts[..., 0] + counts[..., 2]
    return 2 * positives / (positives + counts.sum(axis=-1))


# --------------------------------------------------------------------------------------------------------------
# 2. STAGE 1: SELECTION ON VALIDATION
# --------------------------------------------------------------------------------------------------------------
print("\n1. MODEL SELECTION (VALIDATION ONLY, FROZEN IN CELL 54)")
print("-" * 110)
with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60):
    print(validation_df[["spacecraft", "configuration", "accuracy", "precision", "recall", "FPR", "F1", "selection_status"]]
          .round(4).to_string(index=False))

# --------------------------------------------------------------------------------------------------------------
# 3. STAGE 2: FINAL EVALUATION ON HOLDOUT
# --------------------------------------------------------------------------------------------------------------
print("\n2. FINAL EVALUATION (HOLDOUT, THE TWO SELECTED MODELS ONLY)")
print("-" * 110)
final_df = holdout_df[holdout_df["configuration"] == holdout_df["spacecraft"].map(selected)]
cell56_check("One selected model per spacecraft, the same as in the freeze record",
             len(final_df) == 2 and (final_df["role"] == "Final result").all(), selected)
with pd.option_context("display.width", 250, "display.max_columns", 40):
    print(final_df[["spacecraft", "configuration", "accuracy", "precision", "recall", "specificity", "FPR", "F1",
                    "flag_all_F1", "ROC_AUC", "PR_AUC", "events_detected", "events"]].round(4).to_string(index=False))

# --------------------------------------------------------------------------------------------------------------
# 4. VALIDATION AGAINST HOLDOUT
# --------------------------------------------------------------------------------------------------------------
print("\n3. VALIDATION AGAINST HOLDOUT, ALL CONFIGURATIONS")
print("-" * 110)
comparison = validation_df[["spacecraft", "configuration", "precision", "recall", "FPR", "F1"]].merge(
    holdout_df[["spacecraft", "configuration", "precision", "recall", "FPR", "F1", "flag_all_F1"]],
    on=["spacecraft", "configuration"], suffixes=("_validation", "_holdout"))
comparison.insert(2, "type", comparison["configuration"].map(TYPES))
comparison.insert(3, "selected", comparison["configuration"] == comparison["spacecraft"].map(selected))
comparison["F1_change"] = comparison["F1_holdout"] - comparison["F1_validation"]
for partition in ["validation", "holdout"]:
    comparison[f"recall_minus_FPR_{partition}"] = comparison[f"recall_{partition}"] - comparison[f"FPR_{partition}"]
    comparison[f"F1_rank_{partition}"] = comparison.groupby("spacecraft")[f"F1_{partition}"].rank(ascending=False, method="min").astype(int)
with pd.option_context("display.width", 250, "display.max_columns", 40):
    print(comparison[["spacecraft", "configuration", "type", "selected", "F1_validation", "F1_holdout", "F1_change",
                      "F1_rank_validation", "F1_rank_holdout", "recall_minus_FPR_validation", "recall_minus_FPR_holdout"]]
          .round(4).to_string(index=False))
print("Recall minus FPR is 0 for random flagging. Below 0 is worse than random. Rank 1 is the highest F1.")

# --------------------------------------------------------------------------------------------------------------
# 5. DIFFERENCES ON HOLDOUT, WITH UNCERTAINTY
# --------------------------------------------------------------------------------------------------------------
print("\n4. HOLDOUT F1 DIFFERENCES, WITH 95% INTERVALS FROM RESAMPLING CHANNELS")
print("-" * 110)
rng = np.random.default_rng(SEED)
difference_records = []
for spacecraft in SPACECRAFT:
    own = channel_counts[channel_counts["spacecraft"] == spacecraft]
    names = sorted(own["channel"].unique())
    counts = {c: own[own["configuration"] == c].set_index("channel").loc[names, COUNTS].to_numpy() for c in CONFIGURATIONS}
    draws = rng.integers(0, len(names), size=(5000, len(names)))
    f1_total = {c: f1_score_from(v.sum(axis=0)) for c, v in counts.items()}
    f1_draws = {c: f1_score_from(v[draws].sum(axis=1)) for c, v in counts.items()}
    chosen = selected[spacecraft]
    f1_total["Flag every sample"] = flag_all_f1(counts[chosen].sum(axis=0))
    f1_draws["Flag every sample"] = flag_all_f1(counts[chosen][draws].sum(axis=1))
    pairs = [("Tuning effect", "Tuned Logistic Regression", "Baseline Logistic Regression"),
             ("Tuning effect", "Tuned Decision Tree", "Baseline Decision Tree")]
    pairs += [("Selected model against others", chosen, c) for c in CONFIGURATIONS + ["Flag every sample"] if c != chosen]
    for question, first, second in pairs:
        low, high = np.percentile(f1_draws[first] - f1_draws[second], [2.5, 97.5])
        difference_records.append({"spacecraft": spacecraft, "question": question, "model": first, "compared_with": second,
                                   "F1_difference": f1_total[first] - f1_total[second], "95%_low": low, "95%_high": high,
                                   "clear": "yes" if low > 0 or high < 0 else "no"})
difference_df = pd.DataFrame(difference_records)
with pd.option_context("display.width", 250, "display.max_columns", 40):
    print(difference_df.round(4).to_string(index=False))
print("'clear' = the interval does not include 0. With 11 SMAP and 6 MSL channels, the intervals are approximate.")

# --------------------------------------------------------------------------------------------------------------
# 6. SMAP WITHOUT THE TWO RELATED CHANNELS
# --------------------------------------------------------------------------------------------------------------
print("\n5. SMAP WITHOUT D-3 AND D-4 (THEY RESEMBLE TRAIN CHANNEL D-1)")
print("-" * 110)
smap = channel_counts[(channel_counts["spacecraft"] == "SMAP") & (channel_counts["configuration"] == selected["SMAP"])]
related_records = []
for label, table in [("All 11 channels", smap), ("Without D-3 and D-4", smap[~smap["channel"].isin(["D-3", "D-4"])])]:
    c = table[COUNTS].sum().to_numpy()
    related_records.append({"channels": label, "anomaly_share": (c[0] + c[2]) / c.sum(), "precision": c[0] / (c[0] + c[1]),
                            "recall": c[0] / (c[0] + c[2]), "FPR": c[1] / (c[1] + c[3]), "F1": f1_score_from(c),
                            "flag_all_F1": flag_all_f1(c), "F1_minus_flag_all": f1_score_from(c) - flag_all_f1(c)})
related_df = pd.DataFrame(related_records)
print(related_df.round(4).to_string(index=False))
print("F1 depends on the anomaly share. Compare F1 with the flag-every-sample F1 of the same row, not only between rows.")

# --------------------------------------------------------------------------------------------------------------
# 7. FINDINGS
# --------------------------------------------------------------------------------------------------------------
print("\n6. FINDINGS (WRITTEN FROM THE NUMBERS ABOVE)")
print("-" * 110)
findings = []
for spacecraft in SPACECRAFT:
    table = comparison[comparison["spacecraft"] == spacecraft].set_index("configuration")
    row = table.loc[selected[spacecraft]]
    best = table["F1_holdout"].idxmax()
    findings.append(f"{spacecraft} final result: {selected[spacecraft]}, Holdout F1 {row['F1_holdout']:.4f}, recall "
                    f"{row['recall_holdout']:.1%}, FPR {row['FPR_holdout']:.1%}. Flagging every sample gives F1 {row['flag_all_F1']:.4f}.")
    gap = difference_df[(difference_df["spacecraft"] == spacecraft) & (difference_df["model"] == selected[spacecraft])
                        & (difference_df["compared_with"] == best)]
    if len(gap):
        findings.append(f"{spacecraft}: {best} has the highest Holdout F1 ({table.loc[best, 'F1_holdout']:.4f}). The selected model is "
                        f"rank {row['F1_rank_holdout']} of 6. The gap is {'clear' if gap['clear'].iloc[0] == 'yes' else 'not clear'} "
                        f"({gap['F1_difference'].iloc[0]:+.4f}, 95% interval {gap['95%_low'].iloc[0]:+.4f} to {gap['95%_high'].iloc[0]:+.4f}).")
    for model in ["Logistic Regression", "Decision Tree"]:
        values = [table.loc[f"Tuned {model}", f"F1_{p}"] - table.loc[f"Baseline {model}", f"F1_{p}"] for p in ["validation", "holdout"]]
        findings.append(f"{spacecraft}: tuning changed {model} F1 by {values[0]:+.4f} on Validation and {values[1]:+.4f} on Holdout.")
    best_by_type = table.groupby(table["type"] == "Unsupervised")["F1_holdout"].max()
    findings.append(f"{spacecraft}: the best supervised Holdout F1 is {best_by_type[False]:.4f}, "
                    f"and the best unsupervised Holdout F1 is {best_by_type[True]:.4f}.")
for number, finding in enumerate(findings, 1):
    print(f"{number}. {finding}")
print("The selected models stay the same, whatever the Holdout ranking shows.")

# --------------------------------------------------------------------------------------------------------------
# 8. CHART
# --------------------------------------------------------------------------------------------------------------
INK, MUTED, GRAY, BLUE, LIGHT = "#191919", "#666666", "#c4c4c4", "#257de0", "#9dc8f7"
STYLE = {"font.size": 10, "text.color": INK, "axes.edgecolor": GRAY, "axes.titlesize": 10.5, "axes.titlelocation": "left",
         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "figure.facecolor": "white",
         "axes.facecolor": "white", "xtick.color": MUTED, "ytick.color": INK}
with plt.rc_context(STYLE):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.8), layout="constrained", sharex="col")
    for row, spacecraft in enumerate(SPACECRAFT):
        table = comparison[comparison["spacecraft"] == spacecraft].set_index("configuration").loc[CONFIGURATIONS]
        for column, (ax, measure, title) in enumerate(zip(axes[row], ["F1", "recall_minus_FPR"], [
                "F1 (higher is better)", "Recall minus false-positive rate (dashed 0 = random)"])):
            before, after = table[f"{measure}_validation"], table[f"{measure}_holdout"]
            places = np.arange(len(table))
            ax.hlines(places, before, after, color=GRAY, linewidth=2, zorder=1)
            ax.scatter(before, places, s=70, color=LIGHT, edgecolor="white", linewidth=1.5, zorder=2, label="Validation")
            ax.scatter(after, places, s=70, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3, label="Holdout")
            for y, (b, a) in enumerate(zip(before, after)):
                right = a >= b
                ax.annotate(f"{a:.3f}", (a, y), xytext=(8 if right else -8, 0), textcoords="offset points", va="center",
                            ha="left" if right else "right", fontsize=9)
            if measure == "recall_minus_FPR":
                ax.axvline(0, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=0)
            ax.set_yticks(places, [c + ("  (selected)" if c == selected[spacecraft] else "") for c in CONFIGURATIONS]
                          if column == 0 else [""] * len(table))
            ax.set_ylim(len(table) - 0.5, -0.5)
            ax.margins(x=0.14)
            ax.tick_params(length=0)
            ax.set_title(f"{spacecraft}: {title}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="outside lower left")
    fig.suptitle("Validation and Holdout results for every configuration (numbers show Holdout)", x=0.01, ha="left", fontsize=13)
    plt.show()

# --------------------------------------------------------------------------------------------------------------
# 9. SAVE AND AUDIT
# --------------------------------------------------------------------------------------------------------------
print("\n7. INTEGRITY AUDIT")
print("-" * 110)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)
fig.savefig(FIGURE_DIR + "/11_validation_and_holdout.png", dpi=200, bbox_inches="tight")
cell56_outputs = {"final_comparison.csv": comparison, "holdout_f1_differences.csv": difference_df,
                  "smap_without_related_channels.csv": related_df, "findings.csv": pd.DataFrame({"finding": findings})}
for file_name, table in cell56_outputs.items():
    table.to_csv(f"{OUTPUT_DIR}/{file_name}", index=False)
cell56_check("All compared values are finite", np.isfinite(comparison.select_dtypes("number")).all().all()
             and np.isfinite(difference_df.select_dtypes("number")).all().all())
cell56_check("One figure and four tables saved", os.path.getsize(FIGURE_DIR + "/11_validation_and_holdout.png") > 0
             and all(os.path.getsize(f"{OUTPUT_DIR}/{f}") > 0 for f in cell56_outputs))

failed_checks = [c["check"] for c in cell56_checks if c["status"] == "FAIL"]
for item in cell56_checks:
    print(f"[{item['status']}] {item['check']}" + (f"  ({item['details']})" if item["details"] else ""))
print("\n" + LINE)
print(f"Checks passed: {len(cell56_checks) - len(failed_checks)} / {len(cell56_checks)}")
print("Selected models: " + " | ".join(f"{s}: {m}" for s, m in selected.items()) + " | UNCHANGED")
print("Models trained: NONE | Telemetry loaded: NONE | Holdout scored again: NO")
print("CELL 56 RESULT:", "PASS" if not failed_checks else "FAIL")
print(LINE)

if failed_checks:
    raise RuntimeError("Cell 56 failed these checks: " + "; ".join(failed_checks))
