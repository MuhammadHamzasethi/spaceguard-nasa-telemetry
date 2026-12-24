# SpaceGuard: anomaly detection in NASA spacecraft telemetry

SpaceGuard is a university machine learning project (OEL). It tests whether machine learning can find expert-labelled anomalies in real telemetry from two NASA missions: the SMAP satellite and the MSL Curiosity rover.

**Main result:** the final models learned a weak signal that carries over to channels they had never seen. They are not reliable enough to monitor a spacecraft.

| Final test on unseen channels | SMAP | MSL |
|---|---|---|
| Selected model | Baseline Decision Tree | Tuned Decision Tree |
| Precision | 0.2151 | 0.1731 |
| Recall | 0.4578 | 0.2036 |
| **F1** | **0.2927** | **0.1871** |
| False-positive rate | 0.2353 | 0.1148 |
| ROC-AUC | 0.5495 | 0.6657 |
| F1 from flagging every sample | 0.2198 | 0.1909 |

Accuracy was 0.7268 on SMAP and 0.8133 on MSL. It is misleading here, because a model that never raises an alarm would reach 0.877 and 0.894.

## Dataset

The project uses the public SMAP and MSL telemetry released with [Telemanom](https://github.com/khundman/telemanom).

- 81 labelled channels: 54 from SMAP and 27 from MSL
- 509,555 labelled samples, of which 12.5% are anomalous
- 105 labelled intervals, or 104 after overlapping intervals are merged

Whole channels were assigned to Train (48), Validation (16) or Holdout (17). A random split of rows would put nearly identical neighbouring samples in both training and test data.

![Dataset size and anomaly share of each channel](figures/12_dataset_distribution.png)

## Method

1. **Features.** Eleven features were added to the original columns: the previous value, the change and its size, and the mean, standard deviation, minimum and maximum of the last 5 and 10 samples. They use only current and past samples.
2. **Supervised models.** Logistic Regression and Decision Tree, with balanced class weights. They were tuned with 4-fold cross-validation that keeps each channel in one fold.
3. **Unsupervised models.** K-Means (K = 4) to describe operating conditions, and Isolation Forest. Both were also used to flag unusual samples.
4. **Selection.** One model per spacecraft was chosen on Validation and locked, with a decision threshold of 0.5.
5. **Final test.** The locked models were scored once on Holdout. Nothing was changed afterwards.

## Results

### All models

F1 for every model. Bold marks the model selected on Validation. The other Holdout values are for comparison only and did not change the choice.

| Model | SMAP Validation | SMAP Holdout | MSL Validation | MSL Holdout |
|---|---|---|---|---|
| Baseline Logistic Regression | 0.2642 | 0.3016 | 0.1078 | 0.2211 |
| Baseline Decision Tree | **0.2602** | **0.2927** | 0.1571 | 0.2439 |
| Tuned Logistic Regression | 0.2655 | 0.3021 | 0.1078 | 0.2211 |
| Tuned Decision Tree | 0.2386 | 0.2893 | **0.1587** | **0.1871** |
| K-Means | 0.1103 | 0.0640 | 0.0824 | 0.1233 |
| Isolation Forest | 0.1114 | 0.0629 | 0.0715 | 0.1490 |

For SMAP, Logistic Regression had a slightly higher Validation F1, but it wrongly flagged 55.6% of normal samples. The Decision Tree flagged 29.7%.

### What the final models got right and wrong

![Holdout confusion matrices](figures/07_holdout_confusion_matrices.png)

About four of every five alarms are false on both spacecraft. At least one alarm was raised in 15 of 15 labelled SMAP intervals and 6 of 8 MSL intervals, but one flagged sample is enough to count as a detection.

![Labelled anomalies and model alarms on each Holdout channel](figures/14_holdout_alarm_timeline.png)

### Overfitting

F1 falls from 0.6394 on Train to 0.2927 on Holdout for SMAP, and from 0.4879 to 0.1871 for MSL. The models learned patterns of the Train channels that do not carry over well.

![Final models on Train, Validation and Holdout](figures/08_train_validation_holdout.png)

### K-Means clusters

The clusters mostly describe operating conditions, not faults. One exception is a small MSL cluster of extreme readings. It is 82.5% anomalous but has only 308 samples, and 61% of them come from one channel.

![Contents of each K-Means cluster](figures/05_cluster_profiles.png)

All 16 charts are in [`figures/`](figures).

## Limitations

- **No clear gain over the simplest rule.** The SMAP F1 is 0.0729 above flagging every sample, but the 95% interval runs from −0.0083 to 0.1561. The MSL F1 is 0.0038 below it.
- **Few Holdout channels.** There are 11 for SMAP and 6 for MSL, so the uncertainty is large.
- **Label information in the split.** Anomaly counts of all channels, including Holdout, were used to balance the partitions. No model or threshold used Holdout results.
- **Related channels in different partitions.** SMAP channels D-3 and D-4 in Holdout resemble D-1 in Train. Without them, SMAP F1 falls to 0.2131, and the F1 from flagging every sample falls to 0.1198.
- **Selection rule.** It was written after the Validation results were seen, but before Holdout was opened.
- **Short history.** The features cover at most 10 samples, so slow drifts are hard to see.

## Repository contents

| Path | Contents |
|---|---|
| `notebook_cells/` | Code of the final notebook stages, from rebuilding the data to the conclusions |
| `figures/` | Charts produced by those cells |
| `requirements.txt` | Library versions used for the final run |

The NASA data and the trained models are not included.

## Running the code

The code was written for Google Colab and run with Python 3.13.18.

1. Download the [SMAP and MSL dataset](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl) that Telemanom links to, and `labeled_anomalies.csv` from the [Telemanom repository](https://github.com/khundman/telemanom).
2. Put them in Google Drive:
   ```
   MyDrive/SpaceGuard_OEL/data/raw_archive/archive.zip
   MyDrive/SpaceGuard_OEL/data/labels/labeled_anomalies.csv
   ```
3. Paste each file from `notebook_cells/` into its own Colab cell and run them in this order. Cells 54A, 54B and 54C must share one session.

| Cell | Purpose |
|---|---|
| 54A | Rebuild the data, partitions, features and scalers |
| 54B | Fit the models and check them against the original Validation results |
| 54C | Data checks, correlation, elbow curve and cluster analysis |
| 54 | Select and lock one model per spacecraft |
| 55 | Score the locked models once on Holdout |
| 56 | Compare all models |
| 57 | Draw the final charts |
| 58 | Write the conclusions and limitations |

## References

- K. Hundman, V. Constantinou, C. Laporte, I. Colwell and T. Soderstrom, "Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding," KDD 2018. [arXiv:1802.04431](https://arxiv.org/abs/1802.04431)
- [Telemanom repository](https://github.com/khundman/telemanom)
