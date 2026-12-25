"""Trains the TensorFlow network and records every run in MLflow.

    python experiments/train.py --data archive.zip --labels labeled_anomalies.csv

For each spacecraft it
  1. refits the notebook's two Decision Trees, to prove the data and scores are the same as before,
  2. tries a few network settings with cross-validation on the Train channels only,
  3. trains the best setting three times on all Train channels and scores it on the Validation channels.

The Validation channels play no part in choosing the settings. The Holdout channels are never opened.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

from data import causal_features, load_partition, make_windows
from metrics import flag_everything_f1, score
from model import fit, predict

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [42, 43, 44]
FOLDS = 4

COMMON = {"train_stride": 5, "dropout": 0.3, "learning_rate": 1e-3, "epochs": 5}
CANDIDATES = [
    {**COMMON, "window": window, "filters": filters, "relative": relative}
    for window in (50, 100, 200) for filters in (16, 32) for relative in (False, True)
]

# Settings from cell 54B, and the F1 the notebook got on Validation.
TREES = {
    "SMAP": {"baseline": (12, 200, 0.2602), "tuned": (8, 600, 0.2386)},
    "MSL": {"baseline": (12, 200, 0.1571), "tuned": (4, 600, 0.1587)},
}


def log_scores(prefix, scores):
    mlflow.log_metrics({f"{prefix}_{name}": value for name, value in scores.items()})


def log_confusion_matrix(scores, title):
    matrix = np.array([[scores["tn"], scores["fp"]], [scores["fn"], scores["tp"]]])
    figure, axis = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(matrix, display_labels=["Normal", "Anomaly"]).plot(ax=axis, colorbar=False, values_format=",")
    axis.set_title(title)
    figure.tight_layout()
    mlflow.log_figure(figure, "confusion_matrix.png")
    plt.close(figure)


class LogLoss(tf.keras.callbacks.Callback):
    """Sends the training loss to MLflow after every epoch, which gives a live chart."""

    def on_epoch_end(self, epoch, logs=None):
        mlflow.log_metric("train_loss", logs["loss"], step=epoch)


def run_trees(spacecraft, train, validation):
    """Refits the notebook's Decision Trees and stops if they don't give the notebook's result."""
    def table(channels):
        return (np.concatenate([causal_features(c.signal) for c in channels]),
                np.concatenate([c.labels[1:] for c in channels]))

    x, y = table(train)
    x_validation, y_validation = table(validation)
    results = []
    for name, (depth, split, notebook_f1) in TREES[spacecraft].items():
        settings = {"max_depth": depth, "min_samples_split": split, "min_samples_leaf": 100}
        with mlflow.start_run(run_name=f"{spacecraft} decision tree ({name})", nested=True):
            mlflow.set_tags({"spacecraft": spacecraft, "model": "decision_tree", "stage": "reference"})
            mlflow.log_params(settings)
            tree = DecisionTreeClassifier(**settings, class_weight="balanced", random_state=42).fit(x, y)
            scores = score(y_validation, tree.predict_proba(x_validation)[:, 1])
            log_scores("validation", scores)
            log_confusion_matrix(scores, f"{spacecraft} decision tree ({name})")
        if abs(scores["f1"] - notebook_f1) > 0.00006:
            raise RuntimeError(f"{spacecraft} {name} tree: F1 {scores['f1']:.4f}, the notebook had {notebook_f1}")
        results.append({"Spacecraft": spacecraft, "Model": f"Decision Tree ({name})", **scores})
    return results


def cross_validate(channels, settings):
    """Every Train channel is predicted once, by a network that never saw it. Returns the pooled scores."""
    y = np.concatenate([c.labels for c in channels])
    owner = np.concatenate([np.full(len(c.labels), i) for i, c in enumerate(channels)])
    folds = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=42).split(owner, y, owner)
    labels, probabilities = [], []
    for train_rows, test_rows in folds:
        model = fit([channels[i] for i in np.unique(owner[train_rows])], settings, SEEDS[0], make_windows)
        # Every 5th step is enough to compare settings, and five times faster.
        fold_labels, fold_probability = predict(model, [channels[i] for i in np.unique(owner[test_rows])],
                                                settings["window"], make_windows, stride=5)
        labels.append(fold_labels)
        probabilities.append(fold_probability)
    return score(np.concatenate(labels), np.concatenate(probabilities))


def choose_settings(spacecraft, train):
    """The setting with the best cross-validated F1, among those that flag anomalies more often than normal samples."""
    tried = []
    for settings in CANDIDATES:
        name = f"{spacecraft} CNN window={settings['window']} filters={settings['filters']} relative={settings['relative']}"
        with mlflow.start_run(run_name=name, nested=True):
            mlflow.set_tags({"spacecraft": spacecraft, "model": "tensorflow_cnn", "stage": "cross_validation"})
            mlflow.log_params(settings)
            scores = cross_validate(train, settings)
            log_scores("cv", scores)
        print(f"  {name}: F1 {scores['f1']:.4f}, recall {scores['recall']:.3f}, "
              f"false alarms {scores['false_positive_rate']:.3f}", flush=True)
        tried.append((settings, scores))
    useful = [t for t in tried if t[1]["recall"] > t[1]["false_positive_rate"]] or tried
    return max(useful, key=lambda t: t[1]["f1"])


def by_channel(spacecraft, model, validation, window):
    """What the network found and missed in each Validation channel."""
    table = []
    for channel in validation:
        scores = score_one_channel(*predict(model, [channel], window, make_windows))
        table.append({"Spacecraft": spacecraft, "Channel": channel.name, **scores})
    return pd.DataFrame(table)


def score_one_channel(y, probability):
    flagged = probability >= 0.5
    return {
        "Anomalous samples": int((y == 1).sum()), "Found": int((flagged & (y == 1)).sum()),
        "Normal samples": int((y == 0).sum()), "False alarms": int((flagged & (y == 0)).sum()),
    }


def train_final(spacecraft, train, validation, settings):
    """Trains the chosen setting with three random seeds, to show how much of the score is luck."""
    results, channel_tables = [], []
    for seed in SEEDS:
        with mlflow.start_run(run_name=f"{spacecraft} CNN final, seed {seed}", nested=True):
            mlflow.set_tags({"spacecraft": spacecraft, "model": "tensorflow_cnn", "stage": "final"})
            mlflow.log_params({**settings, "seed": seed})
            model = fit(train, settings, seed, make_windows, callbacks=[LogLoss()])
            mlflow.log_param("trainable_weights", model.count_params())
            log_scores("train", score(*predict(model, train, settings["window"], make_windows, stride=5)))
            scores = score(*predict(model, validation, settings["window"], make_windows))
            log_scores("validation", scores)
            log_confusion_matrix(scores, f"{spacecraft} CNN, seed {seed}")
            channel_tables.append(by_channel(spacecraft, model, validation, settings["window"]))
            mlflow.log_table(channel_tables[-1], "validation_by_channel.json")
            example = train[0].signal[:settings["window"]][None].astype(np.float32)
            mlflow.tensorflow.log_model(model, name="model", input_example=example)
        results.append({"Spacecraft": spacecraft, "Model": f"TensorFlow CNN (seed {seed})", **scores})
    return results, channel_tables[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="Kaggle's archive.zip, or the folder it was unzipped to")
    parser.add_argument("--labels", required=True, help="labeled_anomalies.csv from the Telemanom repository")
    parser.add_argument("--quick", action="store_true", help="one setting instead of all, to try the script")
    args = parser.parse_args()
    if args.quick:
        del CANDIDATES[1:]
    tf.keras.config.disable_interactive_logging()

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    if mlflow.get_experiment_by_name("spaceguard") is None:
        mlflow.create_experiment("spaceguard", artifact_location=(ROOT / "mlartifacts").as_uri())
    mlflow.set_experiment("spaceguard")

    results, channel_tables = [], []
    for spacecraft in ("SMAP", "MSL"):
        print(spacecraft, flush=True)
        train = load_partition(args.data, args.labels, spacecraft, "Train")
        validation = load_partition(args.data, args.labels, spacecraft, "Validation")
        with mlflow.start_run(run_name=spacecraft):
            mlflow.set_tags({"spacecraft": spacecraft, "holdout": "not opened"})
            lazy = flag_everything_f1(np.concatenate([c.labels[1:] for c in validation]))
            mlflow.log_metric("flag_everything_f1", lazy)
            results.append({"Spacecraft": spacecraft, "Model": "Flag everything", "f1": lazy})
            results += run_trees(spacecraft, train, validation)
            settings, cv_scores = choose_settings(spacecraft, train)
            mlflow.log_params({f"chosen_{name}": value for name, value in settings.items()})
            log_scores("chosen_cv", cv_scores)
            print("  chosen:", settings, flush=True)
            final, channel_table = train_final(spacecraft, train, validation, settings)
            f1 = [r["f1"] for r in final]
            mlflow.log_metrics({"final_f1_mean": float(np.mean(f1)), "final_f1_min": min(f1), "final_f1_max": max(f1)})
            results += final
            channel_tables.append(channel_table)

    table = pd.DataFrame(results).drop(columns=["tn", "fp", "fn", "tp"]).round(4)
    print("\nValidation channels\n" + table.to_string(index=False))
    if not args.quick:
        table.to_csv(ROOT / "results" / "tensorflow_validation.csv", index=False)
        pd.concat(channel_tables).to_csv(ROOT / "results" / "tensorflow_by_channel.csv", index=False)
    print("\nSee every run:  mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()
