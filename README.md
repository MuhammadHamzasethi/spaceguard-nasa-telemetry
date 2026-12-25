# SpaceGuard

Can a simple machine learning model spot trouble in the data a spacecraft sends home?

I built SpaceGuard for my university machine learning project (OEL) to find out. It uses real NASA telemetry from two missions: SMAP, a satellite that observes the Earth, and MSL, the Curiosity rover on Mars. NASA experts have already marked where the anomalies are, so the models can be checked against them.

The short answer is: a little, but not well enough to trust.

| Test on channels the models had never seen | SMAP | MSL |
|---|---|---|
| Final model | Decision Tree (baseline) | Decision Tree (tuned) |
| Precision | 0.2151 | 0.1731 |
| Recall | 0.4578 | 0.2036 |
| **F1** | **0.2927** | **0.1871** |
| False-positive rate | 0.2353 | 0.1148 |
| F1 if you simply flag everything | 0.2198 | 0.1909 |

On SMAP the model finds almost half of the anomalous samples, but about four out of five alarms are false. On MSL it does no better, by F1, than flagging every sample. I would not use either model to watch a real spacecraft.

Accuracy looks much nicer (73% on SMAP and 81% on MSL), but it is misleading. A model that never raises an alarm would score 88% and 89%, because most samples are normal.

## Where to look

- [**The notebook**](SpaceGuard_NASA_Telemetry_OEL.ipynb) has the whole project from start to finish, with its outputs. It is a big file, so GitHub may take a while to show it. If it doesn't open, download it and open it in Colab or Jupyter.
- [**The report**](docs/REPORT.md) explains everything in detail, with all the tables and charts.
- [`results/`](results) has the main result tables as CSV files.
- [`figures/`](figures) has the 16 charts.
- [`notebook_cells/`](notebook_cells) has the final cells (54A to 58) as separate Python files, which are easier to read than the notebook.

## The data

The data was released with the [Telemanom](https://github.com/khundman/telemanom) project. It has 81 labelled channels, 54 from SMAP and 27 from MSL, and 509,555 samples. Only 12.5% of the samples are anomalous.

![How many samples there are, and how the anomalies are spread across channels](figures/12_dataset_distribution.png)

## How it works

**Splitting the data.** I split by whole channels: 48 for training, 16 for validation and 17 held back for the final test. Samples next to each other in time are almost identical. If I had split the rows at random, the models would have been tested on data they had practically seen already.

**Features.** For every sample I added 11 values that describe what the signal has just been doing, such as the last reading, the size of the change, and the average and spread of the last 5 and 10 samples. None of them look into the future.

**Models that learn from the labels.** I trained Logistic Regression and Decision Tree models separately for each spacecraft, first with baseline settings and then with tuned ones.

**Models that don't use the labels.** K-Means grouped similar samples into four clusters, and Isolation Forest looked for unusual ones.

**Choosing the winner.** I picked one model per spacecraft using the validation channels only, then locked it. The held-back channels were scored once, and I changed nothing after seeing the result.

## What I found

### All the models compared

These are F1 scores. The models I chose are in bold.

| Model | SMAP validation | SMAP final test | MSL validation | MSL final test |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.2642 | 0.3016 | 0.1078 | 0.2211 |
| Decision Tree (baseline) | **0.2602** | **0.2927** | 0.1571 | 0.2439 |
| Logistic Regression (tuned) | 0.2655 | 0.3021 | 0.1078 | 0.2211 |
| Decision Tree (tuned) | 0.2386 | 0.2893 | **0.1587** | **0.1871** |
| K-Means | 0.1103 | 0.0640 | 0.0824 | 0.1233 |
| Isolation Forest | 0.1114 | 0.0629 | 0.0715 | 0.1490 |

Some models I didn't choose scored higher in the final test. I kept my original choice, because switching after seeing the final scores would make the test meaningless.

You may also wonder why I didn't take Logistic Regression for SMAP, since its validation score was slightly higher. It wrongly flagged 56% of the normal samples, compared with 30% for the Decision Tree.

### Hits and false alarms

In the chart below, orange marks the real anomalies and blue marks the model's alarms. Blue outside orange is a false alarm.

![Real anomalies and model alarms on every test channel](figures/14_holdout_alarm_timeline.png)

The model raised at least one alarm in all 15 SMAP anomalies and in 6 of the 8 MSL ones. That sounds better than it is, because a single flagged sample counts as a detection.

![Confusion matrices for the final test](figures/07_holdout_confusion_matrices.png)

### Overfitting

This is the biggest weakness. For SMAP, F1 drops from 0.64 on the training channels to 0.29 on new ones. For MSL it drops from 0.49 to 0.19. The trees learned habits of the training channels that don't carry over well.

![Scores on training, validation and test channels](figures/08_train_validation_holdout.png)

### What the clusters showed

K-Means was more useful for understanding the spacecraft than for catching faults. Most clusters simply describe a state, such as "high and steady" or "commands active".

One MSL cluster of extreme readings is different: 82.5% of it is anomalous. But it has only 308 samples, and 61% of them come from a single channel.

![What each cluster contains](figures/05_cluster_profiles.png)

## Things to keep in mind

- The test set is small: 11 channels for SMAP and 6 for MSL. For SMAP, the F1 gain over flagging everything is 0.0729, but its 95% interval runs from −0.0083 to 0.1561. The gain could be zero.
- I used the number of anomalies in every channel, including the test channels, to make the split balanced. No model or threshold was chosen using test results.
- Some channels are closely related. D-3 and D-4 in the test set look like D-1 in the training set. Without those two, SMAP F1 falls to 0.2131, and flagging everything falls to 0.1198.
- I wrote the rule for choosing the models after seeing the validation scores, but before opening the test set.
- The features look back 10 samples at most, so slow drifts are easy to miss.

If I continued, I would try a forecasting model with a longer memory, join nearby alarms together, and test on new data, because this test set has now been used.

## Follow-up: a neural network

A small TensorFlow network that looks back up to 200 samples was added later, with every run tracked in MLflow. With the settings picked by cross-validation, it scored lower than the Decision Tree on the validation channels (F1 0.18 against 0.26 on SMAP, 0.11 against 0.16 on MSL), so the final models stay the same. The held-back channels were not opened again. The [`experiments/`](experiments) folder has the code, the reasons and how to run it.

## Running it yourself

The project was made in Google Colab. The final cells ran on Python 3.13.18, and the library versions are in [`requirements.txt`](requirements.txt).

1. Download the [SMAP and MSL dataset](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl) from Kaggle and name the file `archive.zip`. Get `labeled_anomalies.csv` from the [Telemanom repository](https://github.com/khundman/telemanom).
2. Put both files in your Google Drive:
   ```
   MyDrive/SpaceGuard_OEL/data/raw_archive/archive.zip
   MyDrive/SpaceGuard_OEL/data/labels/labeled_anomalies.csv
   ```
3. Open the notebook in Colab.
4. If you only want the final results, run cells 54A, 54B, 54C, 54, 55, 56, 57 and 58 in that order. They rebuild the data and models themselves, so you can skip the earlier cells. Keep 54A, 54B and 54C in the same session.

The NASA data and the trained models are not in this repository. I also removed eight leftover cells from the notebook: seven failed or temporary attempts, and one that only downloaded files. The code in the other cells is unchanged.

## References

- K. Hundman, V. Constantinou, C. Laporte, I. Colwell and T. Soderstrom, [Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding](https://arxiv.org/abs/1802.04431), KDD 2018
- [Telemanom](https://github.com/khundman/telemanom), the source of the telemetry and labels
