# ==============================================================================================================
# SPACEGUARD - CELL 54B: REFIT THE SAVED MODEL CONFIGURATIONS AND REGENERATE VALIDATION PREDICTIONS
# ==============================================================================================================
# PURPOSE
#   Recreate the 12 fitted models and the Cell 49 prediction table that the runtime reset erased,
#   prove that they match the results saved in the notebook, and store them on Google Drive.
#
# REQUIRES
#   Cell 54A, run in this same runtime.
#
# METHOD
#   - Fits each model once on Train, with the settings already chosen in Cells 36, 38, 42 and 43.
#   - Runs no hyperparameter search and chooses no new threshold.
#   - Supervised operating point: 0.5. Unsupervised operating point: 95th percentile of the Train scores.
#   - Isolation Forest score: -score_samples (higher = more anomalous), as in Cells 43 and 49.
#
# DATA POLICY
#   - Fits on Train only. Uses Validation only to compare with the saved results.
#   - Does not use Holdout.
#   - Writes only to results/models/recovery_v1 and results/evaluation/recovery_v1.
# ==============================================================================================================

import json
import os
import platform
import time
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from IPython.display import display
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

LINE = "=" * 110
print(LINE)
print("SPACEGUARD - CELL 54B: REFIT MODELS AND REGENERATE VALIDATION PREDICTIONS")
print(LINE)

# --------------------------------------------------------------------------------------------------------------
# 1. VERIFY THE CELL 54A OBJECTS
# --------------------------------------------------------------------------------------------------------------
print("\n1. VERIFYING CELL 54A OBJECTS")
print("-" * 110)

required_objects = [
    "model_datasets", "scaled_datasets", "preprocessing_objects", "partition_channel_lists",
    "interval_df", "RECOVERY_MODEL_DIR", "RECOVERY_EVAL_DIR"
]
missing_objects = [name for name in required_objects if name not in globals()]
if missing_objects:
    raise RuntimeError(
        "Missing objects: " + ", ".join(missing_objects) + ". Run Cell 54A in this runtime first."
    )

cell54b_checks = []


def cell54b_check(name, passed, details=""):
    """Record one integrity check. Failures are reported together at the end."""
    cell54b_checks.append({
        "check": name,
        "status": "PASS" if bool(passed) else "FAIL",
        "details": str(details)
    })


expected_shapes = {
    ("SMAP", "Train"): (256725, 36), ("SMAP", "Validation"): (88061, 36),
    ("MSL", "Train"): (48964, 66), ("MSL", "Validation"): (10686, 66)
}
for (spacecraft, partition), shape in expected_shapes.items():
    raw_X = model_datasets[spacecraft][partition]["X"]
    scaled_X = scaled_datasets[spacecraft][partition]["X"]
    if raw_X.shape != shape or scaled_X.shape != shape:
        raise RuntimeError(f"{spacecraft} {partition}: unexpected shape. Run Cell 54A again.")
    print(f"{spacecraft:<5} {partition:<11} {shape}  AVAILABLE")

cell54b_check("Only Train and Validation data are loaded",
              all(set(model_datasets[s]) == {"Train", "Validation"}
                  and set(scaled_datasets[s]) == {"Train", "Validation"} for s in ["SMAP", "MSL"]))

# --------------------------------------------------------------------------------------------------------------
# 2. SAVED CONFIGURATIONS
# --------------------------------------------------------------------------------------------------------------
print("\n2. SAVED CONFIGURATIONS")
print("-" * 110)

RANDOM_STATE = 42
BASELINE = "Baseline Supervised"
TUNED = "Group-CV Tuned Supervised"
LR = "Logistic Regression"
DT = "Decision Tree"
KM = "K-Means"
IF = "Isolation Forest"

# Best parameters printed by the Cell 38 grid search
TUNED_LR_C = {"SMAP": 10.0, "MSL": 1.0}
TUNED_DT_DEPTH = {"SMAP": 8, "MSL": 4}


def create_logistic_regression(C, max_iter):
    return LogisticRegression(C=C, class_weight="balanced", solver="lbfgs", max_iter=max_iter,
                              tol=1e-4, random_state=RANDOM_STATE)


def create_decision_tree(max_depth, min_samples_split):
    return DecisionTreeClassifier(criterion="gini", max_depth=max_depth, min_samples_split=min_samples_split,
                                  min_samples_leaf=100, class_weight="balanced", random_state=RANDOM_STATE)


def create_configurations(spacecraft):
    """Return (group, model name) -> (unfitted estimator, input type, source cell)."""
    return {
        (BASELINE, LR): (create_logistic_regression(1.0, 500), "Scaled", "Cell 36"),
        (BASELINE, DT): (create_decision_tree(12, 200), "Original", "Cell 36"),
        (TUNED, LR): (Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", create_logistic_regression(TUNED_LR_C[spacecraft], 600))
        ]), "Original", "Cell 38"),
        (TUNED, DT): (create_decision_tree(TUNED_DT_DEPTH[spacecraft], 600), "Original", "Cell 38"),
        (KM, KM): (MiniBatchKMeans(n_clusters=4, init="k-means++", n_init=5, max_iter=150, batch_size=4096,
                                   random_state=RANDOM_STATE, reassignment_ratio=0.01), "Scaled", "Cell 42"),
        (IF, IF): (IsolationForest(n_estimators=200, max_samples="auto", contamination="auto", max_features=1.0,
                                   bootstrap=False, random_state=RANDOM_STATE, n_jobs=-1), "Scaled", "Cell 43")
    }


def anomaly_scores(group, model, X):
    """Higher score = more anomalous, for every model."""
    if group == KM:
        centres = model.cluster_centers_[model.predict(X)]
        return np.linalg.norm(X - centres, axis=1)
    if group == IF:
        return -model.score_samples(X)
    return model.predict_proba(X)[:, 1]


# (TN, FP, FN, TP) saved in the output of Cell 49
saved_confusion = {
    ("SMAP", BASELINE, LR): (34055, 42565, 3221, 8220),
    ("SMAP", BASELINE, DT): (53898, 22722, 6332, 5109),
    ("SMAP", TUNED, LR): (34054, 42566, 3173, 8268),
    ("SMAP", TUNED, DT): (49212, 27408, 6178, 5263),
    ("SMAP", KM, KM): (71174, 5446, 10455, 986),
    ("SMAP", IF, IF): (72004, 4616, 10494, 947),
    ("MSL", BASELINE, LR): (7247, 2359, 884, 196),
    ("MSL", BASELINE, DT): (6581, 3025, 730, 350),
    ("MSL", TUNED, LR): (7247, 2359, 884, 196),
    ("MSL", TUNED, DT): (7183, 2423, 778, 302),
    ("MSL", KM, KM): (8825, 781, 1000, 80),
    ("MSL", IF, IF): (9284, 322, 1028, 52)
}
saved_p95_thresholds = {
    ("SMAP", KM): 6.016164325227255, ("SMAP", IF): 0.5752674253005641,
    ("MSL", KM): 9.10378036997152, ("MSL", IF): 0.46681360166354263
}

# The iterative Logistic Regression solver can stop at a slightly different point on different hardware.
# A refit is accepted if no confusion-matrix count moves by more than 0.1% of the Validation rows.
LR_ROW_TOLERANCE = 0.001

print("Configurations: 6 per spacecraft, 12 fits in total. Hyperparameter search: NONE")

# --------------------------------------------------------------------------------------------------------------
# 3. FIT ON TRAIN, PREDICT ON VALIDATION
# --------------------------------------------------------------------------------------------------------------
print("\n3. FITTING ON TRAIN AND PREDICTING VALIDATION")
print("-" * 110)

fitted_models = {}
operating_thresholds = {}
prediction_parts = []
comparison_rows = []

for spacecraft in ["SMAP", "MSL"]:

    y_train = model_datasets[spacecraft]["Train"]["y"]
    validation = model_datasets[spacecraft]["Validation"]
    y_validation = validation["y"]
    channel_ids = validation["channel_ids"]
    index_in_channel = pd.Series(channel_ids).groupby(channel_ids).cumcount().to_numpy()

    for (group, name), (model, input_type, source_cell) in create_configurations(spacecraft).items():

        source = scaled_datasets if input_type == "Scaled" else model_datasets
        X_train = source[spacecraft]["Train"]["X"]
        X_validation = source[spacecraft]["Validation"]["X"]

        start_time = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if group in (KM, IF):
                model.fit(X_train)
            else:
                model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start_time
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)

        if group in (KM, IF):
            threshold = float(np.percentile(anomaly_scores(group, model, X_train), 95.0))
            threshold_source = "95th percentile of Train scores"
            saved_threshold = saved_p95_thresholds[(spacecraft, group)]
            cell54b_check(f"{spacecraft} {group} threshold matches Cell 49",
                          np.isclose(threshold, saved_threshold, rtol=1e-6), f"{threshold:.6f}")
        else:
            threshold = 0.5
            threshold_source = "Fixed default 0.5"

        scores = anomaly_scores(group, model, X_validation)
        # Cell 42 flags distances strictly above the threshold. All other models use >=.
        y_pred = (scores > threshold if group == KM else scores >= threshold).astype(np.int8)

        tn = int(((y_validation == 0) & (y_pred == 0)).sum())
        fp = int(((y_validation == 0) & (y_pred == 1)).sum())
        fn = int(((y_validation == 1) & (y_pred == 0)).sum())
        tp = int(((y_validation == 1) & (y_pred == 1)).sum())
        saved = saved_confusion[(spacecraft, group, name)]
        largest_difference = max(abs(a - b) for a, b in zip((tn, fp, fn, tp), saved))
        allowed_difference = int(LR_ROW_TOLERANCE * len(y_validation)) if name == LR else 0

        fitted_models[(spacecraft, group, name)] = model
        operating_thresholds[(spacecraft, group, name)] = {
            "threshold": threshold, "threshold_source": threshold_source,
            "input_type": input_type, "source_cell": source_cell,
            "decision_rule": "score > threshold" if group == KM else "score >= threshold"
        }
        cell54b_check(f"{spacecraft} {group} / {name} reproduces Cell 49",
                      largest_difference <= allowed_difference,
                      f"largest count difference {largest_difference}, allowed {allowed_difference}")
        cell54b_check(f"{spacecraft} {group} / {name} fit converged and scores are finite",
                      converged and np.isfinite(scores).all())

        comparison_rows.append({
            "spacecraft": spacecraft, "model_group": group, "model": name,
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn),
            "FPR": fp / (fp + tn),
            "F1": 2 * tp / (2 * tp + fp + fn),
            "ROC_AUC": roc_auc_score(y_validation, scores),
            "PR_AUC": average_precision_score(y_validation, scores),
            "largest_count_difference": largest_difference,
            "result": "EXACT" if largest_difference == 0 else
                      ("WITHIN TOLERANCE" if largest_difference <= allowed_difference else "DIFFERENT")
        })
        prediction_parts.append(pd.DataFrame({
            "spacecraft": spacecraft, "partition": "Validation", "model_group": group, "model": name,
            "channel": channel_ids,
            "sample_index": np.arange(len(y_validation)),
            "sample_index_within_channel": index_in_channel,
            "sequence_position": validation["timestamp_indices"],
            "y_true": y_validation, "score": scores, "threshold": threshold, "y_pred": y_pred,
            "error_type": np.select(
                [(y_validation == 0) & (y_pred == 0), (y_validation == 0) & (y_pred == 1),
                 (y_validation == 1) & (y_pred == 0)], ["TN", "FP", "FN"], default="TP")
        }))
        print(f"{spacecraft:<5} {group:<26} {name:<20} fit: {fit_seconds:6.1f} s | "
              f"{comparison_rows[-1]['result']}")

cell49_predictions_df = pd.concat(prediction_parts, ignore_index=True)
cell54b_comparison_df = pd.DataFrame(comparison_rows)

# Restore the variable names used by the original notebook
baseline_models = {s: {n: fitted_models[(s, BASELINE, n)] for n in [LR, DT]} for s in ["SMAP", "MSL"]}
group_cv_models = {s: {n: fitted_models[(s, TUNED, n)] for n in [LR, DT]} for s in ["SMAP", "MSL"]}
kmeans_models = {s: {"model": fitted_models[(s, KM, KM)], "selected_k": 4} for s in ["SMAP", "MSL"]}
isolation_forest_models = {s: fitted_models[(s, IF, IF)] for s in ["SMAP", "MSL"]}

# --------------------------------------------------------------------------------------------------------------
# 4. RECONCILE EVENTS WITH CELLS 50 AND 52
# --------------------------------------------------------------------------------------------------------------
print("\n4. VALIDATION RESULTS AND EVENT RECONCILIATION")
print("-" * 110)
display(cell54b_comparison_df.round(4))

validation_channels = [c for s in ["SMAP", "MSL"] for c in partition_channel_lists[s]["Validation"]]
validation_intervals = interval_df[interval_df["channel"].isin(validation_channels)]
event_rows = []
for (group, name, channel), sequence in cell49_predictions_df.groupby(["model_group", "model", "channel"]):
    positions = sequence["sequence_position"].to_numpy()
    flagged = sequence["y_pred"].to_numpy()
    for interval in validation_intervals[validation_intervals["channel"] == channel].itertuples():
        inside = (positions >= interval.start) & (positions <= interval.end)
        event_rows.append({
            "model_group": group, "model": name, "channel": channel,
            "start": interval.start, "end": interval.end,
            "point_recall": float(flagged[inside].mean()), "detected": bool(flagged[inside].any())
        })
cell54b_event_df = pd.DataFrame(event_rows)
missed_df = cell54b_event_df[~cell54b_event_df["detected"]]
print(f"Validation intervals: {len(validation_intervals)} | "
      f"model/event evaluations: {len(cell54b_event_df)} | detected (any hit): {int(cell54b_event_df['detected'].sum())}")
print("Missed:", [f"{row.channel} by {row.model}" for row in missed_df.itertuples()])

cell54b_check("592,482 prediction rows", len(cell49_predictions_df) == 592482, len(cell49_predictions_df))
cell54b_check("16 Validation channels and no others",
              set(cell49_predictions_df["channel"]) == set(validation_channels) and len(validation_channels) == 16)
cell54b_check("118 of 120 any-hit event detections, as in Cell 52",
              len(cell54b_event_df) == 120 and int(cell54b_event_df["detected"].sum()) == 118,
              f"{int(cell54b_event_df['detected'].sum())} / {len(cell54b_event_df)}")
cell54b_check("Both misses are D-12, by Isolation Forest and K-Means",
              set(zip(missed_df["channel"], missed_df["model"])) == {("D-12", IF), ("D-12", KM)})

# --------------------------------------------------------------------------------------------------------------
# 5. AUDIT AND SAVE
# --------------------------------------------------------------------------------------------------------------
print("\n5. INTEGRITY AUDIT")
print("-" * 110)

library_versions = {
    "python": platform.python_version(), "scikit-learn": sklearn.__version__,
    "numpy": np.__version__, "pandas": pd.__version__
}
failed_before_saving = [c["check"] for c in cell54b_checks if c["status"] == "FAIL"]

if not failed_before_saving:
    os.makedirs(RECOVERY_MODEL_DIR, exist_ok=True)
    os.makedirs(RECOVERY_EVAL_DIR, exist_ok=True)
    MODEL_FILE = RECOVERY_MODEL_DIR + "/validated_models.joblib"
    PREDICTION_FILE = RECOVERY_EVAL_DIR + "/validation_predictions.csv.gz"
    joblib.dump({
        "models": fitted_models, "operating_thresholds": operating_thresholds,
        "scalers": preprocessing_objects, "library_versions": library_versions
    }, MODEL_FILE, compress=3)
    cell49_predictions_df.to_csv(PREDICTION_FILE, index=False, compression={"method": "gzip", "compresslevel": 4})
    cell54b_comparison_df.to_csv(RECOVERY_EVAL_DIR + "/validation_model_results.csv", index=False)
    cell54b_event_df.to_csv(RECOVERY_EVAL_DIR + "/validation_event_results.csv", index=False)
    with open(RECOVERY_EVAL_DIR + "/cell54B_manifest.json", "w", encoding="utf-8") as file:
        json.dump({
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "library_versions": library_versions, "random_state": RANDOM_STATE, "holdout_used": False,
            "configurations": [
                {"spacecraft": s, "model_group": g, "model": n, **operating_thresholds[(s, g, n)],
                 "parameters": {k: v for k, v in model.get_params().items()
                                if v is None or isinstance(v, (int, float, str, bool))}}
                for (s, g, n), model in fitted_models.items()
            ]
        }, file, indent=2)

    # Reload from Drive and confirm that the saved models give the same scores.
    reloaded = joblib.load(MODEL_FILE)["models"]
    reload_matches = True
    for (spacecraft, group, name), model in reloaded.items():
        source = (scaled_datasets if operating_thresholds[(spacecraft, group, name)]["input_type"] == "Scaled"
                  else model_datasets)
        sample = source[spacecraft]["Validation"]["X"][:2000]
        reload_matches &= np.allclose(anomaly_scores(group, model, sample),
                                      anomaly_scores(group, fitted_models[(spacecraft, group, name)], sample))
    cell54b_check("Models reloaded from Drive give identical scores", reload_matches, f"{len(reloaded)} models")

cell54b_audit_df = pd.DataFrame(cell54b_checks)
for row in cell54b_audit_df.itertuples():
    print(f"[{row.status}] {row.check}" + (f"  ({row.details})" if row.details else ""))

failed_checks = cell54b_audit_df.loc[cell54b_audit_df["status"] == "FAIL", "check"].tolist()
if failed_before_saving:
    print("\nNothing was saved because at least one check failed.")
else:
    cell54b_audit_df.to_csv(RECOVERY_EVAL_DIR + "/cell54B_audit.csv", index=False)
    print("\nSaved to Google Drive:")
    for folder in [RECOVERY_MODEL_DIR, RECOVERY_EVAL_DIR]:
        for file_name in sorted(os.listdir(folder)):
            path = os.path.join(folder, file_name)
            print(f"  {path} ({os.path.getsize(path) / 1024 ** 2:.2f} MB)")

print("\n" + LINE)
print("Library versions:", library_versions)
print(f"Exact matches: {int((cell54b_comparison_df['result'] == 'EXACT').sum())} / 12 | "
      f"within tolerance: {int((cell54b_comparison_df['result'] == 'WITHIN TOLERANCE').sum())}")
print(f"Checks passed: {len(cell54b_checks) - len(failed_checks)} / {len(cell54b_checks)}")
print("Hyperparameter search: NONE | New thresholds chosen: NONE | Holdout: NOT USED")
print("CELL 54B RESULT:", "PASS" if not failed_checks else "FAIL")
print(LINE)

if failed_checks:
    raise RuntimeError("Cell 54B failed these checks: " + "; ".join(failed_checks))
