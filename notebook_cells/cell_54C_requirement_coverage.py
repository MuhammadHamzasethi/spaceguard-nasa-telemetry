# ==============================================================================================================
# SPACEGUARD - CELL 54C: DATA CHECKS, CORRELATION HEATMAP, ELBOW CURVE AND CLUSTER ANALYSIS
# ==============================================================================================================
# PURPOSE
#   Add the items that the OEL asks for and the notebook does not have yet:
#   data types, duplicate rows, missing-value chart, correlation heatmap, Elbow Method and cluster plots.
#
# REQUIRES
#   Cell 54A in this same runtime. Cell 54B's saved K-Means models (read from Drive if not in memory).
#
# METHOD
#   - Data checks read the original Train and Validation files. Nothing in them is changed.
#   - Correlation, elbow and cluster analysis use Train only.
#   - The elbow curve fits temporary K-Means models for K = 1 to 10. They are not saved and not used later.
#   - K stays at 4, as selected by silhouette score in Cell 42. The clusters come from the saved models.
#   - Anomaly labels are used only to describe the finished clusters.
#
# DATA POLICY
#   - Does not use Holdout.
#   - Writes only to results/figures/recovery_v1 and results/evaluation/recovery_v1.
# ==============================================================================================================

import io
import json
import os
import zipfile
from datetime import datetime, timezone

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

LINE = "=" * 110
print(LINE)
print("SPACEGUARD - CELL 54C: DATA CHECKS, CORRELATION, ELBOW CURVE AND CLUSTER ANALYSIS")
print(LINE)

# --------------------------------------------------------------------------------------------------------------
# 1. VERIFY REQUIRED OBJECTS
# --------------------------------------------------------------------------------------------------------------
print("\n1. VERIFYING REQUIRED OBJECTS")
print("-" * 110)

required_objects = [
    "model_datasets", "scaled_datasets", "partition_channel_lists", "labels_df",
    "ARCHIVE_PATH", "PROJECT_DIR", "RECOVERY_MODEL_DIR", "RECOVERY_EVAL_DIR"
]
missing_objects = [name for name in required_objects if name not in globals()]
if missing_objects:
    raise RuntimeError(
        "Missing objects: " + ", ".join(missing_objects) + ". Run Cell 54A in this runtime first."
    )

if "fitted_models" in globals():
    saved_models, model_source = fitted_models, "memory"
else:
    model_file = RECOVERY_MODEL_DIR + "/validated_models.joblib"
    if not os.path.exists(model_file):
        raise RuntimeError("The saved models were not found. Run Cell 54B first.")
    saved_models, model_source = joblib.load(model_file)["models"], "Google Drive"

SPACECRAFT = ["SMAP", "MSL"]
PROJECT_K = 4
K_RANGE = list(range(1, 11))
ELBOW_SAMPLE_ROWS = 50000
PLOT_SAMPLE_ROWS = 20000
SEED = 42

# Silhouette scores printed by Cell 42. They are quoted here, not recalculated.
CELL42_SILHOUETTE = {
    "SMAP": {2: 0.481076, 3: 0.367751, 4: 0.489512, 5: 0.463734},
    "MSL": {2: 0.647576, 3: 0.686863, 4: 0.693742, 5: 0.407959}
}

kmeans_by_spacecraft = {s: saved_models[(s, "K-Means", "K-Means")] for s in SPACECRAFT}
print(f"Cell 54A objects: AVAILABLE | K-Means models: AVAILABLE (from {model_source})")

cell54c_checks = []


def cell54c_check(name, passed, details=""):
    """Record one integrity check. Failures are reported together at the end."""
    cell54c_checks.append({"check": name, "status": "PASS" if bool(passed) else "FAIL", "details": str(details)})


cell54c_check("Both K-Means models have K = 4",
              all(m.n_clusters == PROJECT_K for m in kmeans_by_spacecraft.values()))
cell54c_check("Only Train and Validation data are loaded",
              all(set(model_datasets[s]) == {"Train", "Validation"} for s in SPACECRAFT))

# Chart style
INK, MUTED, GRID, BLUE, ORANGE, PALE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#d5d5d5"
CHART_STYLE = {
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#c4c4c4",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white"
}
figures = {}

# --------------------------------------------------------------------------------------------------------------
# 2. DATA TYPES, MISSING VALUES AND DUPLICATE ROWS
# --------------------------------------------------------------------------------------------------------------
print("\n2. DATA TYPES, MISSING VALUES AND DUPLICATE ROWS (ORIGINAL TRAIN AND VALIDATION FILES)")
print("-" * 110)

quality_records, opened_channels = [], []
with zipfile.ZipFile(ARCHIVE_PATH, "r") as archive:
    test_members = {}
    for member in archive.namelist():
        parts = member.split("/")
        if member.endswith(".npy") and len(parts) >= 2 and parts[-2] == "test":
            test_members.setdefault(parts[-1][:-4], member)

    for spacecraft in SPACECRAFT:
        for partition in ["Train", "Validation"]:
            for channel in partition_channel_lists[spacecraft][partition]:
                raw = np.load(io.BytesIO(archive.read(test_members[channel])), allow_pickle=False)
                opened_channels.append(channel)
                frame = pd.DataFrame(raw)
                quality_records.append({
                    "spacecraft": spacecraft, "partition": partition, "channel": channel,
                    "rows": raw.shape[0], "columns": raw.shape[1], "data_type": str(raw.dtype),
                    "values": raw.size, "missing": int(np.isnan(raw).sum()), "infinite": int(np.isinf(raw).sum()),
                    "repeated_rows": int(frame.duplicated().sum()),
                    "same_as_previous_row": int((raw[1:] == raw[:-1]).all(axis=1).sum())
                })

cell54c_quality_df = pd.DataFrame(quality_records)
quality_summary = cell54c_quality_df.groupby(["spacecraft", "partition"], sort=False).agg(
    channels=("channel", "size"), rows=("rows", "sum"), columns=("columns", "first"),
    data_type=("data_type", lambda s: "/".join(sorted(set(s)))), values=("values", "sum"),
    missing=("missing", "sum"), infinite=("infinite", "sum"),
    repeated_rows=("repeated_rows", "sum"), same_as_previous_row=("same_as_previous_row", "sum")
).reset_index()
quality_summary["repeated_%"] = (100 * quality_summary["repeated_rows"] / quality_summary["rows"]).round(1)
print(quality_summary.to_string(index=False))

print("\nLabel file columns and data types:")
print(labels_df.dtypes.to_string())
repeated_labels = labels_df.loc[labels_df["chan_id"].duplicated(keep=False), "chan_id"].unique().tolist()
print(f"Fully duplicated label rows: {int(labels_df.astype(str).duplicated().sum())} | "
      f"channels listed more than once: {repeated_labels}")
print("\nRepeated telemetry rows are kept. They are readings at different times in which nothing changed,")
print("and removing them would break the time order that the lag and rolling features need.")

cell54c_check("Data checks cover the 64 Train and Validation channels only",
              set(opened_channels) == {c for s in SPACECRAFT for p in ["Train", "Validation"]
                                       for c in partition_channel_lists[s][p]} and len(opened_channels) == 64,
              f"{len(opened_channels)} files")
cell54c_check("Original files have no missing or infinite values",
              cell54c_quality_df[["missing", "infinite"]].to_numpy().sum() == 0)

with plt.rc_context(CHART_STYLE):
    fig, ax = plt.subplots(figsize=(9, 3.2))
    names = [f"{r.spacecraft} {r.partition}" for r in quality_summary.itertuples()]
    missing_share = (quality_summary["missing"] + quality_summary["infinite"]) / quality_summary["values"]
    ax.barh(names, 1 - missing_share, height=0.5, color=BLUE, label="Present")
    ax.barh(names, missing_share, left=1 - missing_share, height=0.5, color=ORANGE, label="Missing or infinite")
    for i, r in enumerate(quality_summary.itertuples()):
        ax.text(1.015, i, f"{r.missing + r.infinite:,} missing of {r.values:,}", va="center", color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Share of telemetry values")
    ax.tick_params(axis="y", length=0)
    ax.set_title("Missing-value analysis of the telemetry files", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, borderaxespad=0.2)
    figures["01_missing_values.png"] = fig
    plt.show()

# --------------------------------------------------------------------------------------------------------------
# 3. CORRELATION HEATMAP
# --------------------------------------------------------------------------------------------------------------
print("\n3. CORRELATION HEATMAP (TRAIN)")
print("-" * 110)

correlations, correlation_records = {}, []
for spacecraft in SPACECRAFT:
    data = model_datasets[spacecraft]["Train"]
    feature_names = list(data["feature_names"])
    telemetry = ["original_feature_0"] + [f for f in feature_names if f.startswith("telemetry_")]
    frame = pd.DataFrame(data["X"][:, [feature_names.index(f) for f in telemetry]],
                         columns=[f.replace("telemetry_", "").replace("original_feature_0", "telemetry_value")
                                  for f in telemetry])
    frame["anomaly_label"] = data["y"]
    corr = frame.corr()
    correlations[spacecraft] = corr
    for i, a in enumerate(corr.columns):
        for b in corr.columns[i + 1:]:
            correlation_records.append({"spacecraft": spacecraft, "feature_1": a, "feature_2": b,
                                        "pearson_r": corr.loc[a, b]})

cell54c_correlation_df = pd.DataFrame(correlation_records)
for spacecraft in SPACECRAFT:
    rows = cell54c_correlation_df[cell54c_correlation_df["spacecraft"] == spacecraft]
    with_label = rows[rows["feature_2"] == "anomaly_label"].sort_values("pearson_r", key=abs, ascending=False)
    between = rows[rows["feature_2"] != "anomaly_label"]
    top = with_label.iloc[0]
    print(f"{spacecraft}: {int((between['pearson_r'].abs() > 0.95).sum())} of {len(between)} feature pairs have "
          f"|r| > 0.95 | strongest correlation with the anomaly label: {top['feature_1']} (r = {top['pearson_r']:.3f})")

# How much of the label correlation comes from a few extreme readings?
for spacecraft in SPACECRAFT:
    data = model_datasets[spacecraft]["Train"]
    value, extreme = data["X"][:, 0], np.abs(data["X"][:, 0]) > 10
    if extreme.any():
        with_all = np.corrcoef(value, data["y"])[0, 1]
        without = np.corrcoef(value[~extreme], data["y"][~extreme])[0, 1]
        print(f"{spacecraft}: {int(extreme.sum())} rows have |telemetry value| > 10 (channels "
              f"{sorted(set(data['channel_ids'][extreme]))}). Correlation of the value with the label: "
              f"{with_all:.3f} with these rows, {without:.3f} without them.")

cell54c_check("Correlations are finite", all(np.isfinite(c.to_numpy()).all() for c in correlations.values()))

diverging = LinearSegmentedColormap.from_list("blue_gray_red", ["#1757ac", "#84b9f3", "#f0f0f0", "#f3a0a0", "#c22f30"])
with plt.rc_context(CHART_STYLE):
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.6), layout="constrained")
    for ax, spacecraft in zip(axes, SPACECRAFT):
        corr = correlations[spacecraft]
        image = ax.imshow(corr, cmap=diverging, vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(corr)), corr.columns)
        ax.set_xticks(np.arange(-0.5, len(corr)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(corr)), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
        for i in range(len(corr)):
            for j in range(len(corr)):
                r = corr.iat[i, j]
                ax.text(j, i, f"{r:.2f}".replace("-0.00", "0.00"), ha="center", va="center", fontsize=8,
                        color="white" if abs(r) > 0.75 else INK)
        ax.set_title(f"{spacecraft} Train ({model_datasets[spacecraft]['Train']['X'].shape[0]:,} rows)")
    fig.colorbar(image, ax=axes, shrink=0.75, label="Pearson correlation").outline.set_visible(False)
    fig.suptitle("Correlation of the telemetry features and the anomaly label", x=0.01, ha="left", fontsize=13)
    figures["02_correlation_heatmap.png"] = fig
    plt.show()

# --------------------------------------------------------------------------------------------------------------
# 4. ELBOW METHOD
# --------------------------------------------------------------------------------------------------------------
print("\n4. ELBOW METHOD (TRAIN, TEMPORARY MODELS)")
print("-" * 110)

elbow_records, project_inertia = [], {}
for index, spacecraft in enumerate(SPACECRAFT):
    X_train = np.asarray(scaled_datasets[spacecraft]["Train"]["X"], dtype=np.float64)
    size = min(ELBOW_SAMPLE_ROWS, len(X_train))
    sample = X_train[np.random.default_rng(SEED + index).choice(len(X_train), size, replace=False)]
    for k in K_RANGE:
        inertia = KMeans(n_clusters=k, n_init=5, random_state=SEED).fit(sample).inertia_
        elbow_records.append({"spacecraft": spacecraft, "K": k, "sample_rows": size, "inertia": inertia,
                              "inertia_per_row": inertia / size,
                              "silhouette_cell42": CELL42_SILHOUETTE[spacecraft].get(k)})
    project_inertia[spacecraft] = float(-kmeans_by_spacecraft[spacecraft].score(sample) / size)

cell54c_elbow_df = pd.DataFrame(elbow_records)
cell54c_elbow_df["drop_from_previous_K_%"] = (
    -100 * cell54c_elbow_df.groupby("spacecraft")["inertia"].pct_change())
print(cell54c_elbow_df.round({"inertia": 0, "inertia_per_row": 2, "silhouette_cell42": 4,
                              "drop_from_previous_K_%": 1}).to_string(index=False, na_rep="-"))
for spacecraft in SPACECRAFT:
    curve = cell54c_elbow_df[cell54c_elbow_df["spacecraft"] == spacecraft].set_index("K")["inertia_per_row"]
    print(f"{spacecraft}: inertia per row at K = 4 is {curve[PROJECT_K]:.2f} for the elbow model and "
          f"{project_inertia[spacecraft]:.2f} for the project's MiniBatchKMeans model.")

cell54c_check("Elbow inertia falls at every step", all(
    (np.diff(g["inertia"]) < 0).all() for _, g in cell54c_elbow_df.groupby("spacecraft")))

with plt.rc_context(CHART_STYLE):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    for ax, spacecraft in zip(axes, SPACECRAFT):
        curve = cell54c_elbow_df[cell54c_elbow_df["spacecraft"] == spacecraft]
        at_k4 = float(curve.loc[curve["K"] == PROJECT_K, "inertia_per_row"].iloc[0])
        ax.plot(curve["K"], curve["inertia_per_row"], color=BLUE, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5)
        ax.axvline(PROJECT_K, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=0)
        ax.annotate("K = 4, chosen by\nsilhouette (Cell 42)", (PROJECT_K, at_k4), xytext=(14, 26),
                    textcoords="offset points", color=INK)
        ax.set_ylim(0, None)
        ax.set_xticks(K_RANGE)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Number of clusters (K)")
        ax.set_ylabel("Inertia per row")
        ax.set_title(spacecraft)
    fig.suptitle("Elbow Method on scaled Train features", x=0.01, ha="left", fontsize=13)
    figures["03_elbow_curve.png"] = fig
    plt.show()

# --------------------------------------------------------------------------------------------------------------
# 5. CLUSTER PROFILES
# --------------------------------------------------------------------------------------------------------------
print("\n5. CLUSTER PROFILES (TRAIN)")
print("-" * 110)


def describe_cluster(mean_value, mean_std, command_share):
    """Give a cluster a short descriptive name. The cut-offs are for wording only and affect no result."""
    if abs(mean_value) > 10:
        return "Extreme readings"
    if command_share > 0.9:
        return "Commands active"
    level = "Low" if mean_value < -0.5 else "High" if mean_value > 0.5 else "Mid-range"
    return f"{level}, {'changing' if mean_std >= 0.1 else 'steady'}"


def readable_name(feature):
    """Feature 0 is the telemetry value. The other original features are encoded commands."""
    if feature == "original_feature_0":
        return "telemetry_value"
    return feature.replace("original_feature_", "command_")


profile_records, cluster_labels = [], {}
for spacecraft in SPACECRAFT:
    data = model_datasets[spacecraft]["Train"]
    X_raw, y_train = data["X"], np.asarray(data["y"])
    X_scaled = np.asarray(scaled_datasets[spacecraft]["Train"]["X"], dtype=np.float64)
    feature_names = list(data["feature_names"])
    command_columns = [i for i, f in enumerate(feature_names)
                       if f.startswith("original_feature_") and f != "original_feature_0"]
    command_active = (X_raw[:, command_columns] != 0).any(axis=1)
    rolling_std = X_raw[:, feature_names.index("telemetry_roll_std_10")]
    labels = kmeans_by_spacecraft[spacecraft].predict(X_scaled)
    cluster_labels[spacecraft] = labels
    for cluster in range(PROJECT_K):
        member = labels == cluster
        member_mean = X_scaled[member].mean(axis=0)
        strongest = np.argsort(-np.abs(member_mean))[:2]
        channel_shares = pd.Series(data["channel_ids"][member]).value_counts(normalize=True)
        profile_records.append({
            "spacecraft": spacecraft, "cluster": cluster,
            "description": describe_cluster(X_raw[member, 0].mean(), rolling_std[member].mean(),
                                            command_active[member].mean()),
            "rows": int(member.sum()), "share_%": 100 * member.mean(),
            "channels": len(set(data["channel_ids"][member])),
            "mean_value": X_raw[member, 0].mean(), "mean_rolling_std": rolling_std[member].mean(),
            "command_active_%": 100 * command_active[member].mean(), "anomaly_%": 100 * y_train[member].mean(),
            "largest_channel": channel_shares.index[0], "largest_channel_%": 100 * channel_shares.iloc[0],
            "most_distinctive_features": ", ".join(readable_name(feature_names[i]) for i in strongest),
            "centre_to_member_mean": float(np.linalg.norm(
                kmeans_by_spacecraft[spacecraft].cluster_centers_[cluster] - member_mean))
        })
    print(f"{spacecraft}: overall Train anomaly share {100 * y_train.mean():.1f}%")

cell54c_cluster_df = pd.DataFrame(profile_records)
with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
    print(cell54c_cluster_df.drop(columns="most_distinctive_features").round(3).to_string(index=False))
    print(cell54c_cluster_df[["spacecraft", "cluster", "most_distinctive_features"]].to_string(index=False))

cell54c_check("Every Train row belongs to one cluster", all(
    cell54c_cluster_df.loc[cell54c_cluster_df["spacecraft"] == s, "rows"].sum()
    == len(model_datasets[s]["Train"]["y"]) for s in SPACECRAFT))
cell54c_check("All 8 clusters contain Train rows", len(cell54c_cluster_df) == 8 and (cell54c_cluster_df["rows"] > 0).all())

# --------------------------------------------------------------------------------------------------------------
# 6. CLUSTER VISUALISATION
# --------------------------------------------------------------------------------------------------------------
print("\n6. CLUSTER VISUALISATION (PCA, FOR DISPLAY ONLY)")
print("-" * 110)

pca_variance = {}
with plt.rc_context(CHART_STYLE):
    fig, axes = plt.subplots(2, PROJECT_K, figsize=(15, 7.6), layout="constrained")
    for row, spacecraft in enumerate(SPACECRAFT):
        X_scaled = np.asarray(scaled_datasets[spacecraft]["Train"]["X"], dtype=np.float64)
        pca = PCA(n_components=2, random_state=SEED).fit(X_scaled)
        pca_variance[spacecraft] = float(pca.explained_variance_ratio_.sum())
        points = pca.transform(X_scaled)
        labels = cluster_labels[spacecraft]
        shown = np.random.default_rng(SEED).choice(len(points), min(PLOT_SAMPLE_ROWS, len(points)), replace=False)
        profile = cell54c_cluster_df[cell54c_cluster_df["spacecraft"] == spacecraft].set_index("cluster")
        limits = [(points[:, d].min(), points[:, d].max()) for d in range(2)]
        for cluster, ax in enumerate(axes[row]):
            # Every member of a small cluster is drawn, so that it does not vanish from the sample.
            own = np.flatnonzero(labels == cluster) if (labels == cluster).sum() < 5000 else shown[labels[shown] == cluster]
            ax.scatter(*points[shown].T, s=5, color=PALE, linewidths=0, rasterized=True)
            ax.scatter(*points[own].T, s=9, color=BLUE, linewidths=0, alpha=0.6, rasterized=True)
            ax.set_xscale("symlog")
            ax.set_yscale("symlog")
            ax.set_xlim(limits[0][0] * 1.4, limits[0][1] * 1.4)
            ax.set_ylim(limits[1][0] * 1.4, limits[1][1] * 1.4)
            ax.set_title(f"{spacecraft} cluster {cluster}: {profile.loc[cluster, 'description']}\n"
                         f"{profile.loc[cluster, 'rows']:,} rows ({profile.loc[cluster, 'share_%']:.1f}%)", fontsize=10)
            if cluster == 0:
                ax.set_ylabel("Principal component 2")
            ax.set_xlabel("Principal component 1")
        print(f"{spacecraft}: the two components keep {100 * pca_variance[spacecraft]:.1f}% of the variance.")
    fig.suptitle("K-Means clusters on Train, K = 4 (blue = this cluster, gray = other rows; symmetric log axes)",
                 x=0.01, ha="left", fontsize=13)
    figures["04_cluster_pca.png"] = fig
    plt.show()

    fig, axes = plt.subplots(2, 4, figsize=(15, 5.6), layout="constrained")
    measures = [("share_%", "Share of Train rows (%)", "{:.1f}"), ("mean_rolling_std", "Mean 10-sample rolling std", "{:.2f}"),
                ("command_active_%", "Rows with an active command (%)", "{:.1f}"), ("anomaly_%", "Labelled anomalies (%)", "{:.1f}")]
    for row, spacecraft in enumerate(SPACECRAFT):
        profile = cell54c_cluster_df[cell54c_cluster_df["spacecraft"] == spacecraft]
        names = [f"{r.cluster}: {r.description}" for r in profile.itertuples()]
        overall = 100 * np.mean(model_datasets[spacecraft]["Train"]["y"])
        for column, (ax, (measure, title, pattern)) in enumerate(zip(axes[row], measures)):
            ax.barh(range(PROJECT_K), profile[measure], height=0.55, color=BLUE)
            top = profile[measure].max()
            for i, value in enumerate(profile[measure]):
                ax.text(value + top * 0.03, i, pattern.format(value), va="center", color=INK, fontsize=9,
                        zorder=3, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
            if measure == "anomaly_%":
                ax.axvline(overall, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
                title = f"Labelled anomalies (%), dashed = all rows ({overall:.1f})"
            ax.set_yticks(range(PROJECT_K), names if column == 0 else [""] * PROJECT_K)
            ax.set_ylim(PROJECT_K - 0.5, -0.65)
            ax.set_xlim(0, top * 1.22)
            ax.tick_params(length=0)
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(False)
            ax.set_title(title if column else f"{spacecraft}: {title[0].lower() + title[1:]}", fontsize=10)
    fig.suptitle("What each cluster contains (Train)", x=0.01, ha="left", fontsize=13)
    figures["05_cluster_profiles.png"] = fig
    plt.show()

# --------------------------------------------------------------------------------------------------------------
# 7. AUDIT AND SAVE
# --------------------------------------------------------------------------------------------------------------
print("\n7. INTEGRITY AUDIT")
print("-" * 110)

failed_before_saving = [c["check"] for c in cell54c_checks if c["status"] == "FAIL"]
FIGURE_DIR = PROJECT_DIR + "/results/figures/recovery_v1"
saved_paths = []
if not failed_before_saving:
    os.makedirs(FIGURE_DIR, exist_ok=True)
    for file_name, fig in figures.items():
        saved_paths.append(f"{FIGURE_DIR}/{file_name}")
        fig.savefig(saved_paths[-1], dpi=200, bbox_inches="tight")
    for file_name, table in {
        "data_quality_by_channel.csv": cell54c_quality_df, "feature_correlations.csv": cell54c_correlation_df,
        "elbow_results.csv": cell54c_elbow_df, "cluster_profiles.csv": cell54c_cluster_df
    }.items():
        saved_paths.append(f"{RECOVERY_EVAL_DIR}/{file_name}")
        table.to_csv(saved_paths[-1], index=False)
    saved_paths.append(RECOVERY_EVAL_DIR + "/cell54C_manifest.json")
    with open(saved_paths[-1], "w", encoding="utf-8") as file:
        json.dump({
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "holdout_used": False,
            "project_k": PROJECT_K, "k_changed": False, "random_state": SEED, "elbow_sample_rows": ELBOW_SAMPLE_ROWS,
            "elbow_algorithm": "KMeans, n_init=5", "pca_variance_kept": pca_variance,
            "project_model_inertia_per_row": project_inertia
        }, file, indent=2)
    cell54c_check("Five figures and five data files saved",
                  len(saved_paths) == 10 and all(os.path.getsize(p) > 0 for p in saved_paths))

cell54c_audit_df = pd.DataFrame(cell54c_checks)
for item in cell54c_audit_df.itertuples():
    print(f"[{item.status}] {item.check}" + (f"  ({item.details})" if item.details else ""))

failed_checks = cell54c_audit_df.loc[cell54c_audit_df["status"] == "FAIL", "check"].tolist()
if failed_before_saving:
    print("\nNothing was saved because at least one check failed.")
else:
    cell54c_audit_df.to_csv(RECOVERY_EVAL_DIR + "/cell54C_audit.csv", index=False)
    print("\nSaved to Google Drive:")
    for path in saved_paths:
        print("  " + path)

print("\n" + LINE)
print(f"Checks passed: {len(cell54c_checks) - len(failed_checks)} / {len(cell54c_checks)}")
print("Project models changed: NONE | K changed: NO (K = 4) | Holdout: NOT USED")
print("CELL 54C RESULT:", "PASS" if not failed_checks else "FAIL")
print(LINE)

if failed_checks:
    raise RuntimeError("Cell 54C failed these checks: " + "; ".join(failed_checks))
