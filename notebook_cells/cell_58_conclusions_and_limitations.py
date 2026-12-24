# ==============================================================================================================
# SPACEGUARD - CELL 58: CONCLUSIONS, LIMITATIONS AND FINAL CHECKLIST
# ==============================================================================================================
#
# PURPOSE
#   Close the notebook with:
#     1. Conclusions, written from the saved results
#     2. Limitations
#     3. Future work
#     4. A checklist of the OEL requirements, with the evidence for each one
#   Every measured number in the text is read from a saved file. Nothing is typed in by hand.
#
# REQUIRES
#   The results saved by Cells 54A to 57 on Google Drive.
#   No variables from memory are needed, so this cell also works in a new Colab session.
#
# DATA POLICY
#   Reads saved tables only. No telemetry is loaded, no model is loaded, nothing is trained and Holdout is
#   not scored again. The conclusions describe the frozen system and change no decision.
# ==============================================================================================================

import hashlib
import json
import os
import textwrap

import numpy as np
import pandas as pd

LINE = "=" * 110
print(LINE)
print("SPACEGUARD - CELL 58: CONCLUSIONS, LIMITATIONS AND FINAL CHECKLIST")
print(LINE)

cell58_checks = []


def cell58_check(name, passed, details="", required=False):
    """Record one check. A failed required check stops the cell at once."""
    cell58_checks.append({"check": name, "status": "PASS" if bool(passed) else "FAIL", "details": str(details)})
    if required and not passed:
        raise RuntimeError(f"Stopped. Failed check: {name} {details}")


# --------------------------------------------------------------------------------------------------------------
# LOAD SAVED RESULTS
# --------------------------------------------------------------------------------------------------------------
if not os.path.isdir("/content/drive/MyDrive"):
    from google.colab import drive
    drive.mount("/content/drive")

RESULTS_DIR = "/content/drive/MyDrive/SpaceGuard_OEL/results"
RECOVERY_DIR = RESULTS_DIR + "/evaluation/recovery_v1"
FREEZE_DIR = RESULTS_DIR + "/final_selection_v1"
HOLDOUT_DIR = RESULTS_DIR + "/holdout_evaluation_v1"
COMPARISON_DIR = RESULTS_DIR + "/final_comparison_v1"
FIGURE_DIR = RESULTS_DIR + "/figures/recovery_v1"

table_paths = {
    "partition": RECOVERY_DIR + "/frozen_channel_partition.csv",
    "quality": RECOVERY_DIR + "/data_quality_by_channel.csv",
    "elbow": RECOVERY_DIR + "/elbow_results.csv",
    "clusters": RECOVERY_DIR + "/cluster_profiles.csv",
    "margins": FREEZE_DIR + "/selection_margin_sensitivity.csv",
    "models": HOLDOUT_DIR + "/holdout_all_models.csv",
    "channels": HOLDOUT_DIR + "/holdout_by_channel.csv",
    "intervals": HOLDOUT_DIR + "/holdout_confidence_intervals.csv",
    "events": HOLDOUT_DIR + "/holdout_events.csv",
    "splits": HOLDOUT_DIR + "/train_validation_holdout.csv",
    "comparison": COMPARISON_DIR + "/final_comparison.csv",
    "differences": COMPARISON_DIR + "/holdout_f1_differences.csv",
    "related": COMPARISON_DIR + "/smap_without_related_channels.csv",
    "dataset": COMPARISON_DIR + "/dataset_summary.csv"
}
other_paths = {
    "freeze": FREEZE_DIR + "/frozen_selection.json",
    "models_file": FREEZE_DIR + "/frozen_models.joblib",
    "record": HOLDOUT_DIR + "/holdout_record.json",
    "predictions": HOLDOUT_DIR + "/holdout_predictions.csv.gz"
}
missing_files = [path for path in [*table_paths.values(), *other_paths.values()] if not os.path.isfile(path)]
if missing_files:
    raise FileNotFoundError("Missing files. Cells 54A to 57 must be complete first:\n" + "\n".join(missing_files))

tables = {name: pd.read_csv(path) for name, path in table_paths.items()}
with open(other_paths["freeze"], encoding="utf-8") as file:
    freeze = json.load(file)
with open(other_paths["record"], encoding="utf-8") as file:
    record = json.load(file)


def file_sha256(path):
    """Return the SHA-256 fingerprint of a file."""
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


cell58_check("Frozen models are unchanged since Holdout",
             file_sha256(other_paths["models_file"]) == record["frozen_models_sha256"], required=True)
cell58_check("Holdout predictions are unchanged since Cell 55",
             file_sha256(other_paths["predictions"]) == record["predictions_sha256"], required=True)
cell58_check("Models were frozen before Holdout was scored",
             pd.Timestamp(record["evaluated_utc"]) > pd.Timestamp(freeze["frozen_utc"]) and not freeze["holdout_used"],
             f"(frozen {freeze['frozen_utc']}, scored {record['evaluated_utc']})", required=True)

SPACECRAFT = ["SMAP", "MSL"]
KEYS = ["spacecraft", "model_group", "model"]
primary = pd.DataFrame(freeze["primary_models"])
model_name = dict(zip(primary["spacecraft"], primary["model_name"]))
final = tables["models"].merge(primary[KEYS], on=KEYS).set_index("spacecraft")
splits = tables["splits"].set_index(["spacecraft", "partition"])
events = tables["events"].merge(primary[KEYS], on=KEYS)
bounds = tables["intervals"].set_index(["spacecraft", "metric"])
channels = tables["channels"]

# The saved numbers must agree with each other before any sentence is written from them.
metrics_agree, channels_agree, events_agree, splits_agree = True, True, True, True
for craft in SPACECRAFT:
    row = final.loc[craft]
    precision, recall = row["TP"] / (row["TP"] + row["FP"]), row["TP"] / (row["TP"] + row["FN"])
    f1 = 2 * precision * recall / (precision + recall)
    metrics_agree &= bool(np.allclose([precision, recall, f1], [row["precision"], row["recall"], row["F1"]]))
    channel_sums = channels[channels["spacecraft"] == craft][["TP", "FP", "FN", "TN"]].sum()
    channels_agree &= all(int(channel_sums[name]) == int(row[name]) for name in ["TP", "FP", "FN", "TN"])
    craft_events = events[events["spacecraft"] == craft]
    events_agree &= (len(craft_events) == int(row["events"])
                     and int(craft_events["detected"].sum()) == int(row["events_detected"]))
    splits_agree &= bool(np.isclose(splits.loc[(craft, "Holdout"), "F1"], row["F1"]))
cell58_check("Precision, recall and F1 follow from the confusion matrices", metrics_agree, required=True)
cell58_check("Channel results add up to the final results", channels_agree, required=True)
cell58_check("Interval table matches the final results", events_agree, required=True)
cell58_check("Holdout F1 is the same in both saved tables", splits_agree, required=True)


def pct(value, digits=1):
    """Format a fraction as a percentage."""
    return f"{100 * value:.{digits}f}%"


def flag_all_difference(craft):
    """Return the F1 difference between the selected model and flagging every sample."""
    table = tables["differences"]
    return table[(table["spacecraft"] == craft) & (table["compared_with"] == "Flag every sample")].iloc[0]


# --------------------------------------------------------------------------------------------------------------
# 1. CONCLUSIONS
# --------------------------------------------------------------------------------------------------------------
conclusions = []
dataset = tables["dataset"]
conclusions.append((
    "Data",
    f"The project used NASA telemetry from {int(dataset['channels'].sum())} labelled channels: "
    f"{int(dataset['samples'].sum()):,} samples, of which {pct(dataset['anomalous'].sum() / dataset['samples'].sum())} "
    f"are anomalous. Whole channels were kept together, so no channel appears in more than one of Train, "
    f"Validation and Holdout."))

for craft in SPACECRAFT:
    row, gap = final.loc[craft], flag_all_difference(craft)
    if gap["95%_low"] > 0:
        verdict = "This is clearly better than flagging every sample"
    elif gap["F1_difference"] > 0:
        verdict = "This is better than flagging every sample, but the difference is not certain"
    else:
        verdict = "This is no better than flagging every sample"
    conclusions.append((
        f"{craft} final result",
        f"The {model_name[craft]} reached F1 {row['F1']:.4f} on Holdout, with precision {pct(row['precision'])}, "
        f"recall {pct(row['recall'])} and a false-positive rate of {pct(row['FPR'])}. {verdict} "
        f"(F1 {row['flag_all_F1']:.4f}; difference {gap['F1_difference']:+.4f}, 95% interval "
        f"{gap['95%_low']:+.4f} to {gap['95%_high']:+.4f})."))

signal = [bounds.loc[(craft, "recall minus FPR")] for craft in SPACECRAFT]
if all(item["95%_low"] > 0 for item in signal):
    conclusions.append((
        "The models did learn something",
        "On both spacecraft, recall is higher than the false-positive rate, and the 95% interval of the gap stays "
        "above zero ("
        + "; ".join(f"{craft} {100 * item['holdout_value']:.1f} points, {100 * item['95%_low']:.1f} to "
                    f"{100 * item['95%_high']:.1f}" for craft, item in zip(SPACECRAFT, signal))
        + "). The models flag anomalous samples more often than normal ones, but the signal is weak."))

conclusions.append((
    "Accuracy is misleading here",
    "; ".join(f"{craft} accuracy is {pct(final.loc[craft, 'accuracy'])}, but a model that never raises an alarm would "
              f"score {pct(1 - final.loc[craft, 'anomaly_share'])}" for craft in SPACECRAFT)
    + ". Precision, recall and F1 describe the models better, because anomalies are rare."))

conclusions.append((
    "Overfitting",
    "; ".join(f"{craft} F1 falls from {splits.loc[(craft, 'Train'), 'F1']:.4f} on Train to "
              f"{splits.loc[(craft, 'Validation'), 'F1']:.4f} on Validation and "
              f"{splits.loc[(craft, 'Holdout'), 'F1']:.4f} on Holdout" for craft in SPACECRAFT)
    + ". The models learned patterns of the Train channels that do not carry over well to new channels."))

comparison = tables["comparison"]
unsupervised = comparison["configuration"].str.contains("K-Means|Isolation")
parts = []
for craft in SPACECRAFT:
    rows = comparison[comparison["spacecraft"] == craft]
    unsupervised_rows = rows["configuration"].str.contains("K-Means|Isolation")
    parts.append(f"{craft} best supervised F1 {rows[~unsupervised_rows]['F1_holdout'].max():.4f}, best unsupervised "
                 f"{rows[unsupervised_rows]['F1_holdout'].max():.4f}")
differences = tables["differences"]
clear = differences[(differences["question"] == "Selected model against others")
                    & differences["compared_with"].str.contains("K-Means|Isolation") & (differences["clear"] == "yes")]
clear_counts = clear.groupby("spacecraft").size()
clear_craft = [craft for craft in SPACECRAFT if clear_counts.get(craft, 0) == 2]
conclusions.append((
    "Supervised against unsupervised",
    "Supervised models scored higher on Holdout (" + "; ".join(parts) + "). The selected model is clearly better than "
    "both unsupervised methods on " + {0: "neither spacecraft", 1: "".join(clear_craft) + " only",
                                       2: "both spacecraft"}[len(clear_craft)] + "."))

changes = []
for craft in SPACECRAFT:
    rows = comparison[comparison["spacecraft"] == craft].set_index("configuration")
    for family in ["Logistic Regression", "Decision Tree"]:
        change = rows.loc[f"Tuned {family}", "F1_holdout"] - rows.loc[f"Baseline {family}", "F1_holdout"]
        changes.append((craft, family, change))
conclusions.append((
    "Tuning",
    ("Hyperparameter tuning gave no useful gain on Holdout. " if max(item[2] for item in changes) < 0.01 else "")
    + "F1 changed by " + "; ".join(f"{change:+.4f} for {craft} {family}" for craft, family, change in changes) + "."))

clusters, elbow = tables["clusters"], tables["elbow"].set_index(["spacecraft", "K"])
parts = []
for craft in SPACECRAFT:
    top = clusters[clusters["spacecraft"] == craft].sort_values("anomaly_%").iloc[-1]
    parts.append(f"in {craft} the cluster with the most anomalies is \"{top['description']}\" ({top['anomaly_%']:.1f}% "
                 f"anomalous, {int(top['rows']):,} samples)")
conclusions.append((
    "Clustering",
    "K-Means with K = 4 groups the telemetry mainly by operating condition, such as the signal level and whether "
    "commands are active. The clusters are not the same as normal and anomalous: " + "; ".join(parts) + "."))

parts = []
for craft in SPACECRAFT:
    craft_events = events[events["spacecraft"] == craft]
    parts.append(f"{craft} {int(craft_events['detected'].sum())} of {len(craft_events)} intervals, median delay "
                 f"{craft_events.loc[craft_events['detected'], 'delay_samples'].median():.0f} samples, "
                 f"{int(final.loc[craft, 'false_alarm_episodes']):,} false-alarm episodes")
conclusions.append((
    "Intervals and false alarms",
    "The models raised an alarm in most labelled intervals (" + "; ".join(parts) + "). One flagged sample counts as a "
    "detection, and a model that raises many alarms can touch intervals by chance, so this is not strong evidence."))

parts = []
for craft in SPACECRAFT:
    rows = channels[channels["spacecraft"] == craft].sort_values("F1")
    parts.append(f"{craft} from {rows.iloc[0]['F1']:.3f} ({rows.iloc[0]['channel']}) to {rows.iloc[-1]['F1']:.3f} "
                 f"({rows.iloc[-1]['channel']})")
conclusions.append((
    "Reliability",
    "Results differ a lot between channels. Channel F1 ranges for " + "; ".join(parts) + ". The project shows the "
    "full method on real data, but the models are not reliable enough to monitor a spacecraft."))

# --------------------------------------------------------------------------------------------------------------
# 2. LIMITATIONS AND 3. FUTURE WORK
# --------------------------------------------------------------------------------------------------------------
related = tables["related"].set_index("channels")
margin_text = "; ".join(
    f"{craft} " + ("keeps the same model at every margin tested" if tables["margins"][craft].nunique() == 1
                   else "changes model at small margins") for craft in SPACECRAFT)
quality = tables["quality"]
bad_values = int(quality["missing"].sum() + quality["infinite"].sum())
holdout_channels = dataset[dataset["partition"] == "Holdout"].set_index("spacecraft")["channels"]

limitations = [
    ("Holdout is not an official NASA test set", "It is a group of channels held back from the labelled NASA test "
     "telemetry by this project."),
    ("The split used label information", "Anomaly counts of all channels, including Holdout, were used to balance the "
     "partitions, and Holdout features were summarised in Cell 35. No model or threshold used Holdout results."),
    ("Few Holdout channels", f"There are only {int(holdout_channels['SMAP'])} SMAP and {int(holdout_channels['MSL'])} "
     "MSL Holdout channels, so the confidence intervals are wide."),
    ("Some channels are related", "D-1, D-3 and D-4 (SMAP) and M-3 and M-4 (MSL) behave alike and are in different "
     f"partitions. Without D-3 and D-4, SMAP Holdout F1 is {related.loc['Without D-3 and D-4', 'F1']:.4f}. Flagging "
     f"every sample then gives {related.loc['Without D-3 and D-4', 'flag_all_F1']:.4f}."),
    ("The selection rule was written after seeing Validation", "It was fixed before Holdout. With other F1 margins, "
     + margin_text + "."),
    ("The threshold is the default 0.5", "Cell 40 tried thresholds chosen on Train, but they gave no consistent gain on "
     "Validation. The threshold is also not matched to a real cost of missed anomalies and false alarms."),
    ("Only short history is used", "The features cover the last 10 samples at most. Slow drifts and unusual long "
     "patterns are hard to see."),
    ("Delays are in samples", "The data has no timestamps, so delays cannot be converted to seconds or minutes."),
    ("Labels are intervals", "Every sample inside a labelled interval counts as anomalous, even if it looks normal. "
     "This lowers the measured recall."),
    ("Neighbouring samples are alike", "Samples in one channel are not independent. The confidence intervals therefore "
     "resample whole channels.")
]
future_work = [
    "Use longer history, for example a forecasting model for each channel that flags large prediction errors.",
    "Join nearby alarms and ignore very short ones, to reduce the number of false-alarm episodes.",
    "Choose the threshold on Validation from an agreed cost for missed anomalies and false alarms.",
    "Keep related channels in the same partition, and repeat the split several times.",
    "Test any improved system on new, unseen data. This Holdout has been used and cannot give an unbiased result again."
]

# --------------------------------------------------------------------------------------------------------------
# 4. REQUIREMENTS CHECKLIST
# --------------------------------------------------------------------------------------------------------------
figure_files = sorted(name for name in os.listdir(FIGURE_DIR) if name.endswith(".png")) if os.path.isdir(FIGURE_DIR) else []
figure_numbers = {name[:2] for name in figure_files}
expected_figures = {f"{number:02d}" for number in range(1, 17)}


def has_figures(*numbers):
    """Return True when every listed figure is saved."""
    return all(number in figure_numbers for number in numbers)


def done(condition):
    """Return the status of a task that is either finished or not."""
    return "Completed" if condition else "Failed"


one_partition = not tables["partition"]["channel"].duplicated().any()
k_values = sorted(tables["elbow"]["K"].unique())
checklist = [
    ("Real dataset", done(dataset["samples"].sum() > 0),
     f"NASA SMAP and MSL telemetry, {int(dataset['channels'].sum())} labelled channels"),
    ("Data quality check", done(has_figures("01")), f"{bad_values} missing or infinite values, figure 01"),
    ("Filling missing values", "Not applicable" if bad_values == 0 else "Failed", "No missing values to fill"),
    ("Exploratory analysis", done(has_figures("02", "12")), "Correlation and anomaly distribution, figures 02 and 12"),
    ("No channel in two partitions", "Passed" if one_partition else "Failed", "frozen_channel_partition.csv"),
    ("Supervised classification", done((~unsupervised).sum() == 8),
     "Logistic Regression and Decision Tree, baseline and tuned"),
    ("Accuracy, precision, recall, F1", done(metrics_agree), "holdout_all_models.csv"),
    ("Confusion matrix on unseen data", done(has_figures("07")), "Figure 07"),
    ("K-Means clustering", done(len(clusters) == 8), "K = 4 for each spacecraft"),
    ("Elbow method", done(has_figures("03") and len(k_values) == 10), f"K = {k_values[0]} to {k_values[-1]}, figure 03"),
    ("Cluster chart and explanation", done(has_figures("04", "05")), "Figures 04 and 05, cluster_profiles.csv"),
    ("Best model identified", done(len(primary) == 2), "; ".join(f"{c}: {model_name[c]}" for c in SPACECRAFT)),
    ("Holdout scored once, after the freeze", "Passed", "holdout_record.json"),
    ("Overfitting checked", done(has_figures("08")), "Figure 08. Overfitting was found"),
    ("Class imbalance handled", done(all(p["hyperparameters"].get("class_weight") == "balanced"
                                         for p in freeze["primary_models"])), "Balanced class weights"),
    ("Final charts", done(expected_figures <= figure_numbers), f"{len(figure_files)} figures saved")
]
for craft in SPACECRAFT:
    gap = flag_all_difference(craft)
    status = "Passed" if gap["95%_low"] > 0 else "Remaining limitation" if gap["F1_difference"] > 0 else "Failed"
    checklist.append((f"{craft} beats flagging every sample", status, f"F1 difference {gap['F1_difference']:+.4f}, "
                      f"interval {gap['95%_low']:+.4f} to {gap['95%_high']:+.4f}"))
checklist.append(("Reliable on every channel", "Remaining limitation", "Channel results vary widely, figure 10"))
checklist_df = pd.DataFrame(checklist, columns=["requirement", "status", "evidence"])

# --------------------------------------------------------------------------------------------------------------
# PRINT AND SAVE
# --------------------------------------------------------------------------------------------------------------


def print_items(title, items):
    """Print a numbered list of (heading, text) items."""
    print("\n" + title)
    print("-" * 110)
    for number, (heading, text) in enumerate(items, start=1):
        print(textwrap.fill(f"{number}. {heading}. {text}", width=108, subsequent_indent="   "))


print_items("1. CONCLUSIONS", conclusions)
print_items("2. LIMITATIONS", limitations)
print("\n3. FUTURE WORK")
print("-" * 110)
for number, text in enumerate(future_work, start=1):
    print(textwrap.fill(f"{number}. {text}", width=108, subsequent_indent="   "))
print("\n4. REQUIREMENTS CHECKLIST")
print("-" * 110)
for item in checklist_df.itertuples():
    print(f"{item.requirement:<40}{item.status:<22}{item.evidence}")
print("\nStill to do outside the notebook: the written report and the viva preparation.")

conclusions_path = COMPARISON_DIR + "/conclusions.md"
checklist_path = COMPARISON_DIR + "/requirements_checklist.csv"
document = ["# SpaceGuard: conclusions and limitations", "", "## Conclusions", ""]
document += [f"{number}. **{heading}.** {text}" for number, (heading, text) in enumerate(conclusions, start=1)]
document += ["", "## Limitations", ""]
document += [f"{number}. **{heading}.** {text}" for number, (heading, text) in enumerate(limitations, start=1)]
document += ["", "## Future work", ""]
document += [f"{number}. {text}" for number, text in enumerate(future_work, start=1)]
with open(conclusions_path, "w", encoding="utf-8") as file:
    file.write("\n".join(document) + "\n")
checklist_df.to_csv(checklist_path, index=False)

# --------------------------------------------------------------------------------------------------------------
# 5. INTEGRITY AUDIT
# --------------------------------------------------------------------------------------------------------------
unfinished = checklist_df[(checklist_df["status"] == "Failed")
                          & ~checklist_df["requirement"].str.contains("beats flagging")]
cell58_check("Every required task in the checklist is finished", unfinished.empty,
             ", ".join(unfinished["requirement"]))
cell58_check("No missing number in the text", "nan" not in " ".join(document).lower().split())
cell58_check("Conclusions and checklist saved", all(os.path.getsize(p) > 0 for p in [conclusions_path, checklist_path]))

print("\n5. INTEGRITY AUDIT")
print("-" * 110)
for item in cell58_checks:
    print(f"[{item['status']}] {item['check']}  {item['details']}".rstrip())
print("\nSaved:")
print("  " + conclusions_path)
print("  " + checklist_path)

passed_count = sum(item["status"] == "PASS" for item in cell58_checks)
cell58_passed = passed_count == len(cell58_checks)
print("\n" + LINE)
print(f"Checks passed: {passed_count} / {len(cell58_checks)}")
print("Models trained: NONE | Telemetry loaded: NONE | Holdout scored again: NO")
print("CELL 58 RESULT: " + ("PASS" if cell58_passed else "FAIL"))
print(LINE)
if not cell58_passed:
    raise RuntimeError("Cell 58 did not pass. Send the full output before you continue.")
