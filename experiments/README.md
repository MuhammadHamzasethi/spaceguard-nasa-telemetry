# TensorFlow and MLflow experiment

Would a neural network with a longer memory do better than the Decision Tree? The main README ends with that idea, and this folder tests it.

**Answer: not yet.** With the settings picked by cross-validation, the network scores lower than the Decision Tree on new channels for both spacecraft, so the tree stays the final model.

| F1 on the Validation channels | SMAP | MSL |
|---|---|---|
| **Decision Tree chosen in the notebook** | **0.2602** | **0.1587** |
| TensorFlow network, average of 3 runs | 0.1768 | 0.1052 |
| TensorFlow network, lowest to highest | 0.1745 to 0.1800 | 0.0868 to 0.1287 |
| Flag everything | 0.2300 | 0.1836 |

All scores: [`tensorflow_validation.csv`](../results/tensorflow_validation.csv). For each channel: [`tensorflow_by_channel.csv`](../results/tensorflow_by_channel.csv).

## What was done

1. **Same data, same split.** `data.py` uses the notebook's channel lists. It stops if the number of rows or anomalies is different, and `train.py` stops if the notebook's Decision Trees don't give the notebook's F1 again. All four do.
2. **A small network.** Two 1D convolution layers look at the last 50, 100 or 200 time steps and give the probability that the newest step is anomalous. The tree's features look back 10 steps.
3. **Settings chosen fairly.** 12 settings were compared with 4-fold cross-validation on the Train channels only. A channel is never split between folds.
4. **Three runs of the best setting**, with different random seeds, to see how much is luck.
5. **MLflow** saved the settings, scores, training loss, confusion matrix and model of every run.

The Holdout channels were **not opened**. The notebook scored them once and promised not to change anything after that, so `data.py` refuses to load them.

## Why the network did worse

- **It misses long anomalies.** In SMAP, 91% of the missed samples are in two channels, D-2 and D-12, whose anomalies last for thousands of steps. The chosen SMAP network judges each step against the 100 before it. Once a strange level has lasted 100 steps, it looks normal.
- **Three channels cause most false alarms.** F-1, G-4 and T-3 give 67% of the SMAP false alarms. The network flags almost everything there.
- **Cross-validation was too hopeful.** The best SMAP setting got 0.43 in cross-validation and 0.18 on Validation. Some Train channels are nearly copies of each other (the telemetry of D-1 and D-7 has a correlation of 0.93). When one is used for training and its twin for testing, the score looks better than it should. The score is also mostly decided by a few channels with long anomalies.

It is good at short, sudden changes: in E-2 it found 98% of the anomalous samples, and in P-2 91%.

## A better score that doesn't count

`--quick` runs a setting that cross-validation ranked last for SMAP (window 50, 16 filters, no rescaling). On Validation it got an F1 of 0.26, 0.29 and 0.31, as good as the tree or better. It found 92% of the anomaly in D-12, where the chosen network found 18%, but it still missed D-2. On MSL it was worse than the tree (0.06 to 0.13).

This is not reported as a win. It is only known to be good because the Validation scores were looked at, and picking the winner that way makes a model look better than it is. It does suggest that rescaling each window hurts on SMAP, which is worth testing on new data.

## What to try next

- Give the network the level of the signal at the start of the channel, so a long anomaly still looks different.
- Keep similar channels in the same fold.
- Learn normal behaviour from NASA's anomaly-free `train` files, as Telemanom does.
- Get new data for a final test. The Validation channels have now been used several times.

## Run it

You need Python 3.12 or 3.13 and about 3 GB of free disk space. All 12 settings take about 15 minutes on 2 processor cores, without a graphics card.

1. Download the [dataset from Kaggle](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl) as `archive.zip`, and [`labeled_anomalies.csv`](https://github.com/khundman/telemanom/blob/master/labeled_anomalies.csv) from Telemanom. Put both in a folder called `data` inside the project. Git ignores that folder.
2. In PowerShell, from the project folder:

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -r experiments\requirements.txt
.venv\Scripts\python -m pytest experiments
.venv\Scripts\python experiments\train.py --data data\archive.zip --labels data\labeled_anomalies.csv --quick
```

`--quick` tries one setting in about 2 minutes. Remove it for the full run.

3. Look at the runs:

```powershell
.venv\Scripts\python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open <http://127.0.0.1:5000>, choose **Model training**, then **spaceguard** and **Training runs**. Press the small **+** beside SMAP or MSL to see its runs, tick a few and press **Compare**.

On Linux or a Mac, use `python3 -m venv .venv` and `.venv/bin/python` instead. Scores can differ a little between computers.

The run behind the tables above used a [copy of the dataset on GitHub](https://github.com/imperial-qore/TranAD/tree/main/data/SMAP_MSL), not Kaggle's file. The row counts and all four Decision Tree results match the notebook.

## Files

| File | What it does |
|---|---|
| `data.py` | Loads channels and labels, builds the windows |
| `model.py` | The TensorFlow network, training and predicting |
| `metrics.py` | The notebook's scores |
| `train.py` | Runs everything and records it in MLflow |
| `tests/` | Checks on made-up data |
