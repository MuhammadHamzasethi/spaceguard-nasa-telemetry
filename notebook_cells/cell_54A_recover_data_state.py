# ==============================================================================================================
# SPACEGUARD - CELL 54A: RECOVER DATA, FROZEN PARTITION, FEATURES AND SCALERS
# ==============================================================================================================
# PURPOSE
#   Rebuild, in a fresh Colab runtime, the data objects that Cells 1-34 created and the reset erased.
#
# WHAT IT REPLACES
#   The parts of Cells 1-8, 11, 18, 19, 23, 25-27, 29-34 that Cell 54 depends on. Those cells stay in the notebook.
#
# METHOD (identical to the original cells)
#   - Expert intervals: merged as in Cell 18, inclusive end positions as in Cell 19.
#   - Partition: the frozen Cell 30 channel lists, copied from the saved Cell 32 output. No new split is searched.
#   - Features: the 11 causal features of Cell 32, first row of each channel dropped as in Cell 33.
#   - Scaling: StandardScaler fitted on Train only, separately for SMAP and MSL, as in Cell 34.
#
# DATA POLICY
#   - Trains no model.
#   - Loads Train and Validation telemetry only. Holdout telemetry files are never opened.
#   - Reads archive.zip and labeled_anomalies.csv without changing them.
#   - Writes only to results/models/recovery_v1 and results/evaluation/recovery_v1.
# ==============================================================================================================

import ast
import io
import json
import os
import platform
import zipfile
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler

LINE = "=" * 110
print(LINE)
print("SPACEGUARD - CELL 54A: RECOVER DATA, FROZEN PARTITION, FEATURES AND SCALERS")
print(LINE)

cell54a_checks = []


def cell54a_check(name, passed, details=""):
    """Record one integrity check. Failures are reported together at the end."""
    cell54a_checks.append({
        "check": name,
        "status": "PASS" if bool(passed) else "FAIL",
        "details": str(details)
    })


# --------------------------------------------------------------------------------------------------------------
# 1. GOOGLE DRIVE AND SOURCE FILES
# --------------------------------------------------------------------------------------------------------------
print("\n1. GOOGLE DRIVE AND SOURCE FILES")
print("-" * 110)

if not os.path.isdir("/content/drive/MyDrive"):
    from google.colab import drive
    drive.mount("/content/drive")

PROJECT_DIR = "/content/drive/MyDrive/SpaceGuard_OEL"
ARCHIVE_PATH = PROJECT_DIR + "/data/raw_archive/archive.zip"
LABEL_PATH = PROJECT_DIR + "/data/labels/labeled_anomalies.csv"
RECOVERY_MODEL_DIR = PROJECT_DIR + "/results/models/recovery_v1"
RECOVERY_EVAL_DIR = PROJECT_DIR + "/results/evaluation/recovery_v1"

for required_path in [ARCHIVE_PATH, LABEL_PATH]:
    if not os.path.isfile(required_path):
        raise FileNotFoundError("Required project file not found: " + required_path)
    print("Found:", required_path)

# --------------------------------------------------------------------------------------------------------------
# 2. EXPERT LABELS (CELLS 8, 18 AND 23)
# --------------------------------------------------------------------------------------------------------------
print("\n2. EXPERT LABELS")
print("-" * 110)

labels_df = pd.read_csv(LABEL_PATH)
labels_df.columns = labels_df.columns.str.strip()

missing_columns = {"chan_id", "spacecraft", "anomaly_sequences", "num_values"} - set(labels_df.columns)
if missing_columns:
    raise KeyError("Label file is missing columns: " + str(sorted(missing_columns)))

original_interval_count = 0
label_map = {}

for channel, group in labels_df.groupby("chan_id"):
    intervals = sorted(
        (int(start), int(end))
        for value in group["anomaly_sequences"]
        for start, end in ast.literal_eval(str(value))
    )
    original_interval_count += len(intervals)
    merged = []
    for start, end in intervals:
        if not merged or start > merged[-1][1] + 1:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    label_map[channel] = merged

spacecraft_lookup = dict(zip(labels_df["chan_id"], labels_df["spacecraft"]))
expected_length = dict(zip(labels_df["chan_id"], labels_df["num_values"].astype(int)))

interval_df = pd.DataFrame([
    {
        "channel": channel,
        "interval_number": number,
        "start": start,
        "end": end,
        "length": end - start + 1
    }
    for channel, intervals in label_map.items()
    for number, (start, end) in enumerate(intervals, start=1)
])

print("Labelled channels:", len(label_map))
print("Intervals before / after merging:", original_interval_count, "/", len(interval_df))
print("P-2 merged interval:", label_map["P-2"])

cell54a_check("81 labelled channels", len(label_map) == 81, len(label_map))
cell54a_check("105 original and 104 merged intervals",
              original_interval_count == 105 and len(interval_df) == 104,
              f"{original_interval_count} / {len(interval_df)}")
cell54a_check("P-2 merged to [5300, 6575]", label_map["P-2"] == [[5300, 6575]], label_map["P-2"])
cell54a_check("63,738 anomalous positions in total",
              int(interval_df["length"].sum()) == 63738, int(interval_df["length"].sum()))

# --------------------------------------------------------------------------------------------------------------
# 3. FROZEN CHANNEL PARTITION (CELL 30)
# --------------------------------------------------------------------------------------------------------------
print("\n3. FROZEN CHANNEL PARTITION")
print("-" * 110)

partition_channel_lists = {
    "SMAP": {
        "Train": [
            "A-1", "A-2", "A-3", "A-6", "A-7", "A-8", "A-9", "B-1", "D-1", "D-11", "D-5",
            "D-6", "D-7", "D-8", "D-9", "E-13", "E-3", "E-5", "E-7", "F-2", "F-3", "G-1",
            "G-2", "G-6", "P-1", "P-3", "P-4", "P-7", "R-1", "S-1", "T-1", "T-2"
        ],
        "Validation": [
            "A-5", "D-12", "D-2", "E-1", "E-12", "E-2", "E-9", "F-1", "G-4", "P-2", "T-3"
        ],
        "Holdout": [
            "A-4", "D-13", "D-3", "D-4", "E-10", "E-11", "E-4", "E-6", "E-8", "G-3", "G-7"
        ]
    },
    "MSL": {
        "Train": [
            "D-14", "D-15", "F-5", "F-7", "M-1", "M-2", "M-3", "M-6", "M-7", "P-10", "P-11",
            "P-14", "P-15", "T-13", "T-5", "T-9"
        ],
        "Validation": ["F-8", "M-4", "T-12", "T-4", "T-8"],
        "Holdout": ["C-1", "C-2", "D-16", "F-4", "M-5", "S-2"]
    }
}

expected_channel_counts = {
    ("SMAP", "Train"): 32, ("SMAP", "Validation"): 11, ("SMAP", "Holdout"): 11,
    ("MSL", "Train"): 16, ("MSL", "Validation"): 5, ("MSL", "Holdout"): 6
}

experiment_partition_df = pd.DataFrame([
    {"spacecraft": spacecraft, "partition": partition, "channel": channel}
    for spacecraft, partitions in partition_channel_lists.items()
    for partition, channels in partitions.items()
    for channel in channels
])

print(pd.crosstab(experiment_partition_df["spacecraft"], experiment_partition_df["partition"]).to_string())

actual_channel_counts = (
    experiment_partition_df.groupby(["spacecraft", "partition"])["channel"].nunique().to_dict()
)
cell54a_check("Channel counts match Cell 30", actual_channel_counts == expected_channel_counts,
              actual_channel_counts)
cell54a_check("No channel appears in two partitions",
              experiment_partition_df["channel"].is_unique and len(experiment_partition_df) == 81)
cell54a_check("Partition covers exactly the labelled channels",
              set(experiment_partition_df["channel"]) == set(label_map))
cell54a_check("Every channel is under its correct spacecraft",
              all(spacecraft_lookup[row.channel] == row.spacecraft
                  for row in experiment_partition_df.itertuples()))

# --------------------------------------------------------------------------------------------------------------
# 4. TELEMETRY, LABELS AND CAUSAL FEATURES (CELLS 19, 31, 32 AND 33) - TRAIN AND VALIDATION ONLY
# --------------------------------------------------------------------------------------------------------------
print("\n4. BUILDING MODEL-READY TRAIN AND VALIDATION DATA")
print("-" * 110)

ORIGINAL_FEATURE_COUNTS = {"SMAP": 25, "MSL": 55}
TEMPORAL_WINDOWS = [5, 10]
ADDED_TEMPORAL_FEATURE_NAMES = [
    "telemetry_lag_1", "telemetry_diff_1", "telemetry_abs_diff_1",
    "telemetry_roll_mean_5", "telemetry_roll_std_5", "telemetry_roll_min_5", "telemetry_roll_max_5",
    "telemetry_roll_mean_10", "telemetry_roll_std_10", "telemetry_roll_min_10", "telemetry_roll_max_10"
]


def build_causal_temporal_features(X):
    """Append the 11 Cell 32 features. Each uses the current and earlier samples only."""
    X = np.asarray(X, dtype=np.float64)
    telemetry = X[:, 0]
    lag = np.full(len(telemetry), np.nan)
    lag[1:] = telemetry[:-1]
    difference = telemetry - lag
    columns = [X, lag, difference, np.abs(difference)]
    series = pd.Series(telemetry)
    for window in TEMPORAL_WINDOWS:
        rolling = series.rolling(window=window, min_periods=1)
        columns.extend([
            rolling.mean().to_numpy(),
            rolling.std(ddof=0).to_numpy(),
            rolling.min().to_numpy(),
            rolling.max().to_numpy()
        ])
    return np.column_stack(columns)


anomaly_masks = {}
model_datasets = {"SMAP": {}, "MSL": {}}
opened_channels = []
length_mismatches = []

with zipfile.ZipFile(ARCHIVE_PATH, "r") as archive:

    # Map channel name -> archive member for .../test/<channel>.npy
    test_members = {}
    for member in archive.namelist():
        parts = member.split("/")
        if member.endswith(".npy") and len(parts) >= 2 and parts[-2] == "test":
            test_members.setdefault(parts[-1][:-4], member)

    for spacecraft in ["SMAP", "MSL"]:
        for partition in ["Train", "Validation"]:

            X_parts, y_parts, channel_parts, position_parts = [], [], [], []

            for channel in partition_channel_lists[spacecraft][partition]:

                if channel not in test_members:
                    raise FileNotFoundError("Telemetry not found in archive for channel " + channel)

                X_raw = np.load(io.BytesIO(archive.read(test_members[channel])), allow_pickle=False)
                opened_channels.append(channel)

                if X_raw.ndim != 2 or X_raw.shape[1] != ORIGINAL_FEATURE_COUNTS[spacecraft]:
                    raise ValueError(f"{channel}: unexpected telemetry shape {X_raw.shape}")
                if not np.isfinite(X_raw).all():
                    raise ValueError(f"{channel}: non-finite telemetry values")
                if len(X_raw) != expected_length[channel]:
                    length_mismatches.append(channel)

                mask = np.zeros(len(X_raw), dtype=np.int8)
                for start, end in label_map[channel]:
                    if start < 0 or end >= len(X_raw):
                        raise ValueError(f"{channel}: interval [{start}, {end}] is out of range")
                    mask[start:end + 1] = 1
                anomaly_masks[channel] = mask

                # The first row has no lag or difference value, so it is dropped as in Cell 33.
                X_parts.append(build_causal_temporal_features(X_raw)[1:])
                y_parts.append(mask[1:])
                channel_parts.append(np.full(len(X_raw) - 1, channel, dtype=object))
                position_parts.append(np.arange(1, len(X_raw), dtype=np.int32))

            X = np.concatenate(X_parts)
            y = np.concatenate(y_parts)
            model_datasets[spacecraft][partition] = {
                "X": X,
                "y": y,
                "channel_ids": np.concatenate(channel_parts),
                "timestamp_indices": np.concatenate(position_parts),
                "channels": sorted(partition_channel_lists[spacecraft][partition]),
                "n_samples": len(y),
                "n_features": X.shape[1],
                "n_channels": len(X_parts),
                "normal_count": int((y == 0).sum()),
                "anomaly_count": int((y == 1).sum()),
                "anomaly_percentage": float(y.mean() * 100),
                "feature_names": (
                    [f"original_feature_{i}" for i in range(ORIGINAL_FEATURE_COUNTS[spacecraft])]
                    + ADDED_TEMPORAL_FEATURE_NAMES
                )
            }
            print(f"{spacecraft:<5} {partition:<11} channels: {len(X_parts):>2} | X: {str(X.shape):<13} | "
                  f"normal: {int((y == 0).sum()):>7,} | anomaly: {int((y == 1).sum()):>6,} "
                  f"({y.mean() * 100:.4f}%)")

# (rows, features, normal, anomaly) saved in the outputs of Cells 33, 36 and 49
expected_datasets = {
    ("SMAP", "Train"): (256725, 36, 223427, 33298),
    ("SMAP", "Validation"): (88061, 36, 76620, 11441),
    ("MSL", "Train"): (48964, 66, 43761, 5203),
    ("MSL", "Validation"): (10686, 66, 9606, 1080)
}
for (spacecraft, partition), expected in expected_datasets.items():
    dataset = model_datasets[spacecraft][partition]
    actual = (dataset["n_samples"], dataset["n_features"], dataset["normal_count"], dataset["anomaly_count"])
    cell54a_check(f"{spacecraft} {partition} matches the saved notebook counts", actual == expected, actual)

holdout_channels = set(experiment_partition_df.loc[experiment_partition_df["partition"] == "Holdout", "channel"])
cell54a_check("File lengths match the NASA label file", not length_mismatches, length_mismatches or "64 / 64")
cell54a_check("Holdout telemetry was never opened",
              len(opened_channels) == 64 and not holdout_channels & set(opened_channels),
              f"{len(opened_channels)} Train/Validation files opened")
cell54a_check("All model inputs are finite",
              all(np.isfinite(d["X"]).all() for parts in model_datasets.values() for d in parts.values()))

# Changing the future must not change earlier feature rows.
probe = np.random.default_rng(42).normal(size=(60, 1))
probe_changed = probe.copy()
probe_changed[30:] += 1000.0
cell54a_check("Temporal features use no future samples",
              np.allclose(build_causal_temporal_features(probe)[:30],
                          build_causal_temporal_features(probe_changed)[:30], equal_nan=True))

# --------------------------------------------------------------------------------------------------------------
# 5. TRAIN-ONLY SCALING (CELL 34)
# --------------------------------------------------------------------------------------------------------------
print("\n5. TRAIN-ONLY SCALING")
print("-" * 110)

preprocessing_objects = {}
scaled_datasets = {"SMAP": {}, "MSL": {}}

# Largest absolute scaled value, saved in the output of Cell 34
expected_scaled_maximum = {
    ("SMAP", "Train"): 358.275732, ("SMAP", "Validation"): 146.262606,
    ("MSL", "Train"): 221.275846, ("MSL", "Validation"): 156.464053
}

for spacecraft in ["SMAP", "MSL"]:
    scaler = StandardScaler().fit(model_datasets[spacecraft]["Train"]["X"])
    preprocessing_objects[spacecraft] = scaler
    for partition in ["Train", "Validation"]:
        scaled = dict(model_datasets[spacecraft][partition])
        scaled["X"] = scaler.transform(model_datasets[spacecraft][partition]["X"])
        scaled_datasets[spacecraft][partition] = scaled
        maximum = float(np.abs(scaled["X"]).max())
        expected = expected_scaled_maximum[(spacecraft, partition)]
        print(f"{spacecraft:<5} {partition:<11} largest |scaled value|: {maximum:.6f} | saved in Cell 34: {expected:.6f}")
        cell54a_check(f"{spacecraft} {partition} scaling matches Cell 34",
                      abs(maximum - expected) < 1e-4, f"{maximum:.6f}")
    cell54a_check(f"{spacecraft} scaler was fitted on Train rows only",
                  int(np.max(scaler.n_samples_seen_)) == expected_datasets[(spacecraft, "Train")][0],
                  int(np.max(scaler.n_samples_seen_)))

cell54a_check("21 constant MSL Train features, as in Cell 35",
              int((preprocessing_objects["MSL"].var_ == 0).sum()) == 21,
              int((preprocessing_objects["MSL"].var_ == 0).sum()))

# --------------------------------------------------------------------------------------------------------------
# 6. AUDIT AND SAVE
# --------------------------------------------------------------------------------------------------------------
print("\n6. INTEGRITY AUDIT")
print("-" * 110)

cell54a_audit_df = pd.DataFrame(cell54a_checks)
for row in cell54a_audit_df.itertuples():
    print(f"[{row.status}] {row.check}" + (f"  ({row.details})" if row.details else ""))

failed_checks = cell54a_audit_df.loc[cell54a_audit_df["status"] == "FAIL", "check"].tolist()
library_versions = {
    "python": platform.python_version(), "scikit-learn": sklearn.__version__,
    "numpy": np.__version__, "pandas": pd.__version__
}

if failed_checks:
    print("\nNothing was saved because at least one check failed.")
else:
    os.makedirs(RECOVERY_MODEL_DIR, exist_ok=True)
    os.makedirs(RECOVERY_EVAL_DIR, exist_ok=True)
    joblib.dump(preprocessing_objects, RECOVERY_MODEL_DIR + "/train_fitted_scalers.joblib")
    experiment_partition_df.to_csv(RECOVERY_EVAL_DIR + "/frozen_channel_partition.csv", index=False)
    cell54a_audit_df.to_csv(RECOVERY_EVAL_DIR + "/cell54A_audit.csv", index=False)
    with open(RECOVERY_EVAL_DIR + "/cell54A_manifest.json", "w", encoding="utf-8") as file:
        json.dump({
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "library_versions": library_versions,
            "partition": partition_channel_lists,
            "feature_names": {s: model_datasets[s]["Train"]["feature_names"] for s in ["SMAP", "MSL"]},
            "preprocessing": "StandardScaler fitted on Train only, one per spacecraft",
            "holdout_telemetry_opened": False
        }, file, indent=2)
    print("\nSaved to Google Drive:")
    for folder in [RECOVERY_MODEL_DIR, RECOVERY_EVAL_DIR]:
        for name in sorted(os.listdir(folder)):
            print("  " + os.path.join(folder, name))

print("\n" + LINE)
print("Library versions:", library_versions)
print(f"Checks passed: {len(cell54a_checks) - len(failed_checks)} / {len(cell54a_checks)}")
print("Models trained: NONE | Holdout telemetry: NOT OPENED | Source files changed: NONE")
print("CELL 54A RESULT:", "PASS" if not failed_checks else "FAIL")
print(LINE)

if failed_checks:
    raise RuntimeError("Cell 54A failed these checks: " + "; ".join(failed_checks))
