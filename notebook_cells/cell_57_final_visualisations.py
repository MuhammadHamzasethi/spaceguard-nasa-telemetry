# ==============================================================================================================
# SPACEGUARD - CELL 57: FINAL VISUALISATIONS
# ==============================================================================================================
#
# PURPOSE
#   Draw the final charts that Cells 54C to 56 did not draw:
#     12  Dataset size and anomaly distribution
#     13  ROC and precision-recall curves
#     14  Labelled anomalies and model alarms on every Holdout channel
#     15  Detection of each labelled Holdout interval, with delay
#     16  Length of false-alarm episodes (bursts)
#   The cell also lists every saved figure, so that you can pick figures for the report.
#
# REQUIRES
#   The label file and the results saved by Cells 54A to 55 on Google Drive.
#   No variables from memory are needed, so this cell also works in a new Colab session.
#
# DATA POLICY
#   Reads saved predictions, saved tables and the label file. No telemetry is loaded, no model is loaded,
#   nothing is trained and Holdout is not scored again. The charts describe results and change no decision.
# ==============================================================================================================

import ast
import hashlib
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

LINE = "=" * 110
print(LINE)
print("SPACEGUARD - CELL 57: FINAL VISUALISATIONS")
print(LINE)

cell57_checks = []


def cell57_check(name, passed, details="", required=False):
    """Record one check. A failed required check stops the cell at once."""
    cell57_checks.append({"check": name, "status": "PASS" if bool(passed) else "FAIL", "details": str(details)})
    if required and not passed:
        raise RuntimeError(f"Stopped. Failed check: {name} {details}")


# --------------------------------------------------------------------------------------------------------------
# 1. LOAD SAVED RESULTS
# --------------------------------------------------------------------------------------------------------------
if not os.path.isdir("/content/drive/MyDrive"):
    from google.colab import drive
    drive.mount("/content/drive")

PROJECT_DIR = "/content/drive/MyDrive/SpaceGuard_OEL"
RECOVERY_DIR = PROJECT_DIR + "/results/evaluation/recovery_v1"
FREEZE_DIR = PROJECT_DIR + "/results/final_selection_v1"
HOLDOUT_DIR = PROJECT_DIR + "/results/holdout_evaluation_v1"
FIGURE_DIR = PROJECT_DIR + "/results/figures/recovery_v1"
OUTPUT_DIR = PROJECT_DIR + "/results/final_comparison_v1"
paths = {
    "labels": PROJECT_DIR + "/data/labels/labeled_anomalies.csv",
    "partition": RECOVERY_DIR + "/frozen_channel_partition.csv",
    "validation_predictions": RECOVERY_DIR + "/validation_predictions.csv.gz",
    "freeze": FREEZE_DIR + "/frozen_selection.json",
    "holdout_record": HOLDOUT_DIR + "/holdout_record.json",
    "holdout_predictions": HOLDOUT_DIR + "/holdout_predictions.csv.gz",
    "holdout_events": HOLDOUT_DIR + "/holdout_events.csv",
    "splits": HOLDOUT_DIR + "/train_validation_holdout.csv"
}
for path in paths.values():
    if not os.path.isfile(path):
        raise FileNotFoundError("Missing file: " + path + ". Cells 54A, 54B, 54 and 55 must be complete first.")

with open(paths["freeze"], encoding="utf-8") as file:
    freeze = json.load(file)
with open(paths["holdout_record"], encoding="utf-8") as file:
    holdout_record = json.load(file)
with open(paths["holdout_predictions"], "rb") as file:
    cell57_check("Holdout predictions are unchanged since Cell 55",
                 hashlib.sha256(file.read()).hexdigest() == holdout_record["predictions_sha256"], required=True)

SPACECRAFT, PARTITIONS = ["SMAP", "MSL"], ["Train", "Validation", "Holdout"]
KEYS = ["spacecraft", "model_group", "model"]
primary = pd.DataFrame(freeze["primary_models"])[KEYS + ["model_name"]]
model_names = dict(zip(primary["spacecraft"], primary["model_name"]))
splits_df = pd.read_csv(paths["splits"])
saved = splits_df.set_index(["spacecraft", "partition"])

# Keep the two selected models only.
columns = KEYS + ["channel", "sequence_position", "y_true", "score", "y_pred"]
selected_predictions = {}
for partition, name in [("Validation", "validation_predictions"), ("Holdout", "holdout_predictions")]:
    selected_predictions[partition] = pd.read_csv(paths[name], usecols=columns).merge(primary, on=KEYS)
events_df = pd.read_csv(paths["holdout_events"]).merge(primary, on=KEYS)

# Labelled intervals and channel lengths. Overlapping or touching intervals are merged, as in Cell 54A.
labels_df = pd.read_csv(paths["labels"])
labels_df.columns = labels_df.columns.str.strip()
records = []
for channel, group in labels_df.groupby("chan_id"):
    mask = np.zeros(int(group["num_values"].iloc[0]), dtype=bool)
    for value in group["anomaly_sequences"]:
        for start, end in ast.literal_eval(str(value)):
            mask[int(start):int(end) + 1] = True
    # The first row of each channel is not used, because it has no earlier sample.
    records.append({"channel": channel, "samples": len(mask) - 1, "anomalous": int(mask[1:].sum())})
channel_df = pd.read_csv(paths["partition"]).merge(pd.DataFrame(records), on="channel", how="left")
channel_df["anomaly_share"] = channel_df["anomalous"] / channel_df["samples"]
dataset_df = channel_df.groupby(["spacecraft", "partition"]).agg(
    channels=("channel", "size"), samples=("samples", "sum"), anomalous=("anomalous", "sum")).reset_index()
dataset_df["anomaly_share"] = dataset_df["anomalous"] / dataset_df["samples"]
dataset_table = dataset_df.set_index(["spacecraft", "partition"])

cell57_check("Dataset counts match Cell 55 in all six partitions", all(
    dataset_table.loc[k, "samples"] == saved.loc[k, ["TP", "FP", "FN", "TN"]].sum()
    and dataset_table.loc[k, "anomalous"] == saved.loc[k, ["TP", "FN"]].sum() for k in saved.index) and len(saved) == 6)

print("\n1. DATASET (LABELLED NASA TEST TELEMETRY)")
print("-" * 110)
print(pd.concat([dataset_df[(dataset_df["spacecraft"] == s) & (dataset_df["partition"] == p)]
                 for s in SPACECRAFT for p in PARTITIONS]).round(4).to_string(index=False))

# --------------------------------------------------------------------------------------------------------------
# 2. CHART STYLE
# --------------------------------------------------------------------------------------------------------------
INK, MUTED, GRAY = "#191919", "#666666", "#c4c4c4"
BLUE, LIGHT_BLUE, ORANGE = "#257de0", "#9dc8f7", "#f47230"
STYLE = {"font.size": 10, "text.color": INK, "axes.edgecolor": GRAY, "axes.titlesize": 10.5, "axes.titlelocation": "left",
         "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
         "xtick.color": MUTED, "ytick.color": INK, "axes.labelcolor": MUTED}
DASHED = {"color": MUTED, "linewidth": 1, "linestyle": (0, (4, 3)), "zorder": 1}
figures = {}


def finish(fig, title, file_name):
    """Add the title, keep the figure for saving and show it."""
    fig.suptitle(title, x=0.01, ha="left", fontsize=13)
    figures[file_name] = fig
    plt.show()


with plt.rc_context(STYLE):
    # ----------------------------------------------------------------------------------------------------------
    # 3. DATASET AND ANOMALY DISTRIBUTION
    # ----------------------------------------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), layout="constrained")
    rng = np.random.default_rng(42)
    for column, spacecraft in enumerate(SPACECRAFT):
        table = dataset_table.loc[spacecraft].loc[PARTITIONS]
        ax, places = axes[0, column], np.arange(3)
        ax.barh(places, table["anomalous"], height=0.55, color=ORANGE, label="Anomalous")
        ax.barh(places, table["samples"] - table["anomalous"], left=table["anomalous"], height=0.55, color=GRAY, label="Normal")
        for y, r in enumerate(table.itertuples()):
            ax.text(r.samples + table["samples"].max() * 0.015, y, f"{r.samples:,}\n({r.anomaly_share:.1%} anomalous)", va="center", fontsize=9)
        ax.set_yticks(places, [f"{p} ({n} channels)" for p, n in zip(PARTITIONS, table["channels"])])
        ax.set_xlim(0, table["samples"].max() * 1.3)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_title(f"{spacecraft}: samples")

        ax = axes[1, column]
        for y, partition in enumerate(PARTITIONS):
            values = channel_df.loc[(channel_df["spacecraft"] == spacecraft) & (channel_df["partition"] == partition), "anomaly_share"]
            ax.scatter(100 * values, y + rng.uniform(-0.16, 0.16, len(values)), s=36, color=ORANGE, alpha=0.75,
                       edgecolor="white", linewidth=0.8)
        ax.set_yticks(places, PARTITIONS)
        ax.set_xlim(-2, 100 * channel_df["anomaly_share"].max() + 5)
        ax.set_xlabel("Anomalous samples in the channel (%)")
        ax.set_title(f"{spacecraft}: anomaly share (one dot = one channel)")
    for ax in axes.flat:
        ax.set_ylim(2.6, -0.6)
        ax.tick_params(length=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="outside lower left")
    finish(fig, "Dataset size and anomaly distribution", "12_dataset_distribution.png")

    # ----------------------------------------------------------------------------------------------------------
    # 4. ROC AND PRECISION-RECALL CURVES
    # ----------------------------------------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9), layout="constrained")
    curve_records = []
    for column, spacecraft in enumerate(SPACECRAFT):
        roc_ax, pr_ax = axes[0, column], axes[1, column]
        roc_ax.plot([0, 1], [0, 1], **DASHED)
        for partition, color in [("Validation", LIGHT_BLUE), ("Holdout", BLUE)]:
            own = selected_predictions[partition]
            own = own[own["spacecraft"] == spacecraft]
            y, score, r = own["y_true"], own["score"], saved.loc[(spacecraft, partition)]
            auc, ap = roc_auc_score(y, score), average_precision_score(y, score)
            curve_records.append({"spacecraft": spacecraft, "partition": partition, "ROC_AUC": auc, "PR_AUC": ap,
                                  "anomaly_share": y.mean(), "saved_ROC_AUC": r["ROC_AUC"], "saved_PR_AUC": r["PR_AUC"]})
            fpr, tpr, _ = roc_curve(y, score)
            precision, recall, _ = precision_recall_curve(y, score)
            roc_ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{partition}: ROC-AUC {auc:.3f}")
            pr_ax.step(recall, precision, where="post", color=color, linewidth=2, label=f"{partition}: PR-AUC {ap:.3f}")
            for ax, x, value in [(roc_ax, r["FPR"], r["recall"]), (pr_ax, r["recall"], r["precision"])]:
                ax.scatter(x, value, s=80, color=color, edgecolor=INK, linewidth=1.2, zorder=5)
        pr_ax.axhline(saved.loc[(spacecraft, "Holdout"), "anomaly_share"], **DASHED)
        roc_ax.set(xlabel="False-positive rate", ylabel="Recall", title=f"{spacecraft}: ROC, {model_names[spacecraft]}")
        pr_ax.set(xlabel="Recall", ylabel="Precision", title=f"{spacecraft}: precision-recall, {model_names[spacecraft]}")
        roc_ax.legend(frameon=False, loc="lower right")
        pr_ax.legend(frameon=False, loc="upper right")
    for ax in axes.flat:
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.03)
        ax.tick_params(length=0)
    finish(fig, "ROC and precision-recall curves (dashed = random, dot = frozen threshold 0.5)", "13_roc_and_pr_curves.png")
    curves_df = pd.DataFrame(curve_records)
    cell57_check("ROC-AUC and PR-AUC match Cell 55",
                 np.allclose(curves_df[["ROC_AUC", "PR_AUC"]], curves_df[["saved_ROC_AUC", "saved_PR_AUC"]], atol=1e-6))

    # ----------------------------------------------------------------------------------------------------------
    # 5. LABELS AND ALARMS ON EVERY HOLDOUT CHANNEL
    # ----------------------------------------------------------------------------------------------------------
    BINS = 200
    holdout = selected_predictions["Holdout"]
    channel_lists = {s: channel_df.loc[(channel_df["spacecraft"] == s) & (channel_df["partition"] == "Holdout"), "channel"].tolist()
                     for s in SPACECRAFT}
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), layout="constrained", sharex=True,
                             height_ratios=[len(channel_lists[s]) for s in SPACECRAFT])
    for ax, spacecraft in zip(axes, SPACECRAFT):
        for y, channel in enumerate(channel_lists[spacecraft]):
            own = holdout[holdout["channel"] == channel].sort_values("sequence_position")
            length = own["sequence_position"].max() + 1
            for e in events_df[events_df["channel"] == channel].itertuples():
                ax.barh(y, 100 * (e.end - e.start + 1) / length, left=100 * e.start / length, height=0.86, color="#fbd3bd", zorder=1)
                ax.barh(y + 0.38, max(100 * (e.end - e.start + 1) / length, 0.3), left=100 * e.start / length, height=0.1,
                        color=ORANGE, zorder=3)
            part = np.minimum(own["sequence_position"].to_numpy() * BINS // length, BINS - 1)
            share = np.bincount(part, weights=own["y_pred"], minlength=BINS) / np.maximum(np.bincount(part, minlength=BINS), 1)
            ax.bar((np.arange(BINS) + 0.5) * 100 / BINS, -0.7 * share, bottom=y + 0.32, width=100 / BINS, color=BLUE, zorder=2)
        ax.set_yticks(range(len(channel_lists[spacecraft])), channel_lists[spacecraft])
        ax.set_ylim(len(channel_lists[spacecraft]) - 0.45, -0.55)
        ax.set_xlim(0, 100)
        ax.tick_params(length=0)
        ax.set_title(f"{spacecraft}: {model_names[spacecraft]}")
    axes[1].set_xlabel("Position in the channel (% of its samples)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    fig.legend(handles, ["Labelled anomaly", "Model alarms (taller = more samples flagged)"], frameon=False, ncol=2, loc="outside lower left")
    finish(fig, "Labelled anomalies and model alarms on every Holdout channel (blue outside orange = false alarm)",
           "14_holdout_alarm_timeline.png")

    # ----------------------------------------------------------------------------------------------------------
    # 6. DETECTION OF EACH LABELLED INTERVAL
    # ----------------------------------------------------------------------------------------------------------
    event_tables = {s: events_df[events_df["spacecraft"] == s].sort_values("point_recall", ascending=False) for s in SPACECRAFT}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained", sharex="col",
                             height_ratios=[len(event_tables[s]) for s in SPACECRAFT])
    longest_delay = events_df["delay_samples"].max()
    for row, spacecraft in enumerate(SPACECRAFT):
        table = event_tables[spacecraft]
        places = np.arange(len(table))
        recall_ax, delay_ax = axes[row]
        recall_ax.barh(places, 100 * table["point_recall"], height=0.62, color=BLUE)
        delay_ax.barh(places, table["delay_samples"].fillna(0), height=0.62, color=BLUE)
        for y, e in enumerate(table.itertuples()):
            recall_ax.text(100 * e.point_recall + 1.2, y, f"{e.point_recall:.0%}", va="center", fontsize=9)
            text = f"{int(e.delay_samples):,}" if e.detected else "not detected"
            delay_ax.text((e.delay_samples if e.detected else 0) + longest_delay * 0.012, y, text, va="center", fontsize=9)
        recall_ax.set_yticks(places, [f"{e.channel}  [{e.start:,} to {e.end:,}]" for e in table.itertuples()])
        delay_ax.set_yticks(places, [""] * len(table))
        recall_ax.set_xlim(0, 108)
        delay_ax.set_xlim(0, longest_delay * 1.12)
        recall_ax.set_title(f"{spacecraft}: samples flagged inside the interval (%)")
        delay_ax.set_title(f"{spacecraft}: delay to the first alarm (samples, not seconds)")
        for ax in [recall_ax, delay_ax]:
            ax.set_ylim(len(table) - 0.4, -0.6)
            ax.tick_params(length=0)
    finish(fig, "Detection of each labelled Holdout interval", "15_holdout_interval_detection.png")

    # ----------------------------------------------------------------------------------------------------------
    # 7. FALSE-ALARM EPISODES
    # ----------------------------------------------------------------------------------------------------------
    edges, bin_names = [0, 1, 5, 20, 100, np.inf], ["1", "2 to 5", "6 to 20", "21 to 100", "Over 100"]
    episode_records = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained", sharey=True)
    for ax, spacecraft in zip(axes, SPACECRAFT):
        own = holdout[holdout["spacecraft"] == spacecraft].sort_values(["channel", "sequence_position"])
        flag = ((own["y_true"] == 0) & (own["y_pred"] == 1)).to_numpy()
        channel, position = own["channel"].to_numpy(), own["sequence_position"].to_numpy()
        continues = np.r_[False, flag[:-1] & (channel[1:] == channel[:-1]) & (position[1:] == position[:-1] + 1)]
        lengths = pd.Series(np.bincount(np.cumsum(flag & ~continues)[flag])[1:])
        groups = pd.cut(lengths, edges, labels=bin_names)
        episodes = lengths.groupby(groups, observed=False).size()
        samples = lengths.groupby(groups, observed=False).sum()
        for name in bin_names:
            episode_records.append({"spacecraft": spacecraft, "episode_length": name, "episodes": int(episodes[name]),
                                    "false_alarm_samples": int(samples[name])})
        for offset, values, color, label in [(-0.2, episodes, GRAY, "Share of episodes"), (0.2, samples, BLUE, "Share of false-alarm samples")]:
            shares = 100 * values / values.sum()
            ax.bar(np.arange(5) + offset, shares, width=0.37, color=color, label=label)
            for x, value in enumerate(shares):
                ax.text(x + offset, value + 1, "<1%" if 0 < value < 0.5 else f"{value:.0f}%", ha="center", fontsize=9)
        ax.set_xticks(range(5), bin_names)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xlabel("Episode length (samples in a row)")
        ax.set_title(f"{spacecraft}: {len(lengths):,} episodes, {lengths.sum():,} samples, longest {lengths.max():,}")
        r = saved.loc[(spacecraft, "Holdout")]
        cell57_check(f"{spacecraft} false-alarm episodes match Cell 55", len(lengths) == r["false_alarm_episodes"]
                     and lengths.sum() == r["FP"] and lengths.max() == r["longest_episode"],
                     f"{len(lengths):,} episodes, longest {lengths.max():,}")
    axes[1].legend(frameon=False, loc="upper right")
    axes[0].margins(y=0.12)
    finish(fig, "False alarms on Holdout: many short episodes or a few long bursts?", "16_false_alarm_episodes.png")
    episode_df = pd.DataFrame(episode_records)

# --------------------------------------------------------------------------------------------------------------
# 8. NUMBERS BEHIND THE CHARTS
# --------------------------------------------------------------------------------------------------------------
print("\n2. CURVES")
print("-" * 110)
print(curves_df[["spacecraft", "partition", "ROC_AUC", "PR_AUC", "anomaly_share"]].round(4).to_string(index=False))
print("Random flagging gives ROC-AUC 0.5 and PR-AUC equal to the anomaly share.")

print("\n3. LABELLED HOLDOUT INTERVALS")
print("-" * 110)
print(events_df[["spacecraft", "channel", "start", "end", "point_recall", "detected", "delay_samples"]].round(3).to_string(index=False))
print("'detected' needs only one flagged sample inside the interval, so it is an easy test.")

print("\n4. FALSE-ALARM EPISODES")
print("-" * 110)
print(episode_df.to_string(index=False))

# --------------------------------------------------------------------------------------------------------------
# 9. SAVE AND AUDIT
# --------------------------------------------------------------------------------------------------------------
print("\n5. INTEGRITY AUDIT")
print("-" * 110)
os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
for file_name, fig in figures.items():
    fig.savefig(f"{FIGURE_DIR}/{file_name}", dpi=200, bbox_inches="tight")
cell57_outputs = {"dataset_summary.csv": dataset_df, "anomaly_share_by_channel.csv": channel_df,
                  "curve_summary.csv": curves_df, "false_alarm_episode_lengths.csv": episode_df}
for file_name, table in cell57_outputs.items():
    table.to_csv(f"{OUTPUT_DIR}/{file_name}", index=False)
cell57_check("All 23 Holdout intervals are drawn", len(events_df) == 23, len(events_df))
cell57_check("Five figures and four tables saved", len(figures) == 5
             and all(os.path.getsize(f"{FIGURE_DIR}/{f}") > 0 for f in figures)
             and all(os.path.getsize(f"{OUTPUT_DIR}/{f}") > 0 for f in cell57_outputs))
saved_figures = sorted(f for f in os.listdir(FIGURE_DIR) if f.endswith(".png"))
expected_numbers = [f"{n:02d}" for n in range(1, 17)]
cell57_check("Figures 01 to 16 are all in the figures folder", sorted({f[:2] for f in saved_figures} & set(expected_numbers)) == expected_numbers,
             f"{len(saved_figures)} files")

failed_checks = [c["check"] for c in cell57_checks if c["status"] == "FAIL"]
for item in cell57_checks:
    print(f"[{item['status']}] {item['check']}" + (f"  ({item['details']})" if item["details"] else ""))
print("\nFigures for the report, in " + FIGURE_DIR + ":")
for file_name in saved_figures:
    print("  " + file_name)
print("\n" + LINE)
print(f"Checks passed: {len(cell57_checks) - len(failed_checks)} / {len(cell57_checks)}")
print("Models trained: NONE | Telemetry loaded: NONE | Holdout scored again: NO")
print("CELL 57 RESULT:", "PASS" if not failed_checks else "FAIL")
print(LINE)

if failed_checks:
    raise RuntimeError("Cell 57 failed these checks: " + "; ".join(failed_checks))
