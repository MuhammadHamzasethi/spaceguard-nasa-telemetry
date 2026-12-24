# SpaceGuard: project report

## Abstract
Spacecraft send thousands of measurements to Earth, and engineers must notice faults early. This project, SpaceGuard, tests whether machine learning can find expert-labelled anomalies in real NASA telemetry from the SMAP satellite and the MSL Curiosity rover. The data has 81 channels and 509,555 samples, of which 12.5% are anomalous.

Whole channels were divided into Train, Validation and Holdout partitions. Eleven features that use only current and past samples were added. Logistic Regression and Decision Tree classifiers were trained and tuned, and K-Means and Isolation Forest were used as unsupervised methods. One model per spacecraft was chosen on Validation, locked, and scored once on Holdout.

On Holdout, the SMAP Decision Tree reached F1 0.2927 with recall 0.4578. The MSL Decision Tree reached F1 0.1871 with recall 0.2036. Both flag anomalous samples more often than normal ones, but they raise many false alarms, and on MSL the F1 is no better than flagging every sample. The project shows a complete and honest workflow. The models are not reliable enough for real monitoring.

## 1. Introduction
A spacecraft sends a constant stream of measurements to Earth, called telemetry. Engineers use it to notice faults early. There are too many channels to watch by hand, so automatic anomaly detection is useful.

SpaceGuard applies machine learning to real NASA telemetry from two missions: SMAP, an Earth-observation satellite, and MSL, the Curiosity rover on Mars. It uses supervised classification to separate normal and anomalous samples, and K-Means clustering to describe how the spacecraft behaves.

**Main result.** The final models find some anomalies on channels they have never seen, but the signal is weak. On SMAP, the Decision Tree reached F1 0.2927, against 0.2198 for flagging every sample. On MSL it reached F1 0.1871, against 0.1909. The models are not reliable enough to monitor a spacecraft.

### Tools used
The project was written in Python in Google Colab. The main libraries are pandas and NumPy for data, scikit-learn for the models, and Matplotlib for the charts. The data and all results are stored in Google Drive. The final cells ran on Python 3.13.18, scikit-learn 1.6.1, NumPy 2.4.6 and pandas 2.2.3.

### Project workflow
**Table 1.** Stages of the project and the notebook cells that carry them out

| Stage | What was done | Notebook cells |
|---|---|---|
| Data loading | Connected Google Drive, extracted the NASA archive, loaded the expert labels | 1 to 12 |
| Data checks and exploration | Checked labels, missing values, repeated rows and extreme readings | 13 to 26, 54C |
| Partition | Divided whole channels into Train, Validation and Holdout | 27 to 30 |
| Features and scaling | Built past-only features and scaled the inputs | 31 to 35 |
| Supervised learning | Trained, tuned and compared the classifiers | 36 to 41 |
| Unsupervised learning | Ran K-Means and Isolation Forest, chose K, described the clusters | 42 to 43, 54C |
| Validation analysis | Compared errors, intervals, false alarms and channels | 44 to 53 |
| Recovery | Rebuilt the data and models after the Colab session was reset | 54A, 54B |
| Final selection | Chose one model per spacecraft and locked it | 54 |
| Final test | Scored the locked models once on Holdout | 55 |
| Comparison and charts | Compared all models and drew the final figures | 56, 57 |
| Conclusions | Wrote the conclusions and limitations from saved results | 58 |

The Colab session was reset during the project, so the trained models were lost. Cells 54A and 54B rebuilt them with the saved settings. All 12 rebuilt model results matched the original Validation results exactly.

## 2. Problem statement
Given the telemetry of one channel up to the current moment, decide whether the current sample is normal or anomalous.

Three things make this hard:

- **Anomalies are rare.** Only 12.5% of the labelled samples are anomalous.
- **Channels differ.** Each channel measures something different, and a useful model must work on channels it was not trained on.
- **False alarms are costly.** A system that raises too many alarms is soon ignored.

## 3. Objectives
1. Check and prepare the NASA telemetry without changing the original files.
1. Build features that use only current and past samples.
1. Train and tune supervised classifiers, and compare them with unsupervised methods.
1. Group the telemetry with K-Means, choose K with evidence, and explain the clusters.
1. Choose the final models on Validation data, then evaluate them once on unseen Holdout data.
1. Report overfitting, class imbalance, reliability and limitations honestly.

## 4. Dataset description
The data is the public NASA SMAP and MSL telemetry released with the Telemanom project [1, 2]. It has 81 labelled channels: 54 from SMAP and 27 from MSL. Experts marked 105 anomalous intervals, which become 104 after overlapping intervals are merged.

Each row is one time step. The first column is the telemetry value. The other columns are 0 or 1 and show which commands were sent or received. SMAP files have 25 columns and MSL files have 55. The NASA archive holds a training file and a test file for each of 82 channels.

**Table 2.** Facts about the expert labels

| Item | Value |
|---|---|
| Rows in the label file | 82 (channel P-2 is listed twice) |
| Labelled channels | 81 (54 SMAP, 27 MSL) |
| Labelled intervals before merging | 105 (62 point, 43 contextual) |
| Intervals after merging overlaps | 104 |
| Shortest, median and longest interval | 11, 121 and 4,218 samples |
| Labelled samples | 509,555 (445,817 normal, 63,738 anomalous) |

A point anomaly is a value that is unusual by itself. A contextual anomaly is a value that is unusual only because of when it happens.

The labels cover only the NASA test files, so this project uses those files and divides them by channel into three partitions. Train is used to fit the models, Validation to choose between them, and Holdout for one final test.

**Table 3.** Channels, samples and anomaly share in each partition

| Spacecraft | Partition | Channels | Samples | Anomalous | Anomaly share |
|---|---|---|---|---|---|
| SMAP | Train | 32 | 256,725 | 33,298 | 13.0% |
| SMAP | Validation | 11 | 88,061 | 11,441 | 13.0% |
| SMAP | Holdout | 11 | 90,986 | 11,233 | 12.3% |
| MSL | Train | 16 | 48,964 | 5,203 | 10.6% |
| MSL | Validation | 5 | 10,686 | 1,080 | 10.1% |
| MSL | Holdout | 6 | 14,052 | 1,483 | 10.6% |

![Dataset size, and the anomaly share of each channel](../figures/12_dataset_distribution.png)

*Figure 1. Dataset size, and the anomaly share of each channel.*

**Table 4.** Channels in each partition

| Spacecraft | Partition | Channels |
|---|---|---|
| SMAP | Train | A-1, A-2, A-3, A-6, A-7, A-8, A-9, B-1, D-1, D-5, D-6, D-7, D-8, D-9, D-11, E-3, E-5, E-7, E-13, F-2, F-3, G-1, G-2, G-6, P-1, P-3, P-4, P-7, R-1, S-1, T-1, T-2 |
| SMAP | Validation | A-5, D-2, D-12, E-1, E-2, E-9, E-12, F-1, G-4, P-2, T-3 |
| SMAP | Holdout | A-4, D-3, D-4, D-13, E-4, E-6, E-8, E-10, E-11, G-3, G-7 |
| MSL | Train | D-14, D-15, F-5, F-7, M-1, M-2, M-3, M-6, M-7, P-10, P-11, P-14, P-15, T-5, T-9, T-13 |
| MSL | Validation | F-8, M-4, T-4, T-8, T-12 |
| MSL | Holdout | C-1, C-2, D-16, F-4, M-5, S-2 |

Holdout is a set of channels held back by this project. It is not an official NASA test set.

## 5. Preprocessing
### Missing values and repeated rows
The Train and Validation channels contain no missing and no infinite values, so nothing was filled in.

**Table 5.** Data quality of the original Train and Validation files

| Spacecraft | Partition | Rows | Columns | Missing | Infinite | Repeated rows |
|---|---|---|---|---|---|---|
| SMAP | Train | 256,757 | 25 | 0 | 0 | 81.2% |
| SMAP | Validation | 88,072 | 25 | 0 | 0 | 89.2% |
| MSL | Train | 48,980 | 55 | 0 | 0 | 66.3% |
| MSL | Validation | 10,691 | 55 | 0 | 0 | 70.3% |

![Missing-value analysis of the Train and Validation files](../figures/01_missing_values.png)

*Figure 2. Missing-value analysis of the Train and Validation files.*

Many rows repeat an earlier row of the same channel: 83% on SMAP and 67% on MSL. They were kept. In telemetry, a repeated value means the signal is steady, and removing it would break the time order.

### Feature engineering
Eleven features were added to the original columns:

**Table 6.** The eleven added features

| Feature | Count | Why it helps |
|---|---|---|
| Previous value | 1 | Gives the model the last reading to compare with |
| Change since the previous value | 1 | Shows a rise or a fall |
| Size of the change | 1 | Shows a sudden jump in either direction |
| Mean of the last 5 and 10 samples | 2 | Shows the recent level |
| Standard deviation of the last 5 and 10 | 2 | Shows how unsteady the signal is |
| Minimum of the last 5 and 10 | 2 | Shows recent low values |
| Maximum of the last 5 and 10 | 2 | Shows recent high values |

They use only current and past samples, so no future information reaches the models. This gives 36 features for SMAP and 66 for MSL. The first row of each channel was dropped, because it has no previous value. This leaves 509,474 samples.

### Splitting and scaling
Whole channels were assigned to Train, Validation or Holdout. A random split of rows would place nearly identical neighbouring samples in both Train and test data and make the results look better than they are.

Values were standardised for Logistic Regression, K-Means and Isolation Forest. The scaler was fitted on Train only, separately for each spacecraft. Decision Trees do not need scaling. The formula is z = (x − mean) / standard deviation, where the mean and standard deviation come from Train.

On MSL, 21 command columns are zero in every partition. They were kept so that the original columns stay complete, but they give the models no information.

## 6. Exploratory data analysis
**No single feature reveals the anomalies.** On Train, the strongest correlation between a feature and the anomaly label is only 0.019 for SMAP and 0.178 for MSL. The telemetry features are strongly correlated with each other. On SMAP, for example, a value and the previous value have a correlation of 0.98.

![Correlation between telemetry features and the anomaly label on Train](../figures/02_correlation_heatmap.png)

*Figure 3. Correlation between telemetry features and the anomaly label on Train.*

**The anomaly share differs a lot between channels.** In Holdout it ranges from 0.6% (S-2) to 38.3% (D-4) of a channel, as Figure 1 shows. A few channels therefore hold most of the anomalous samples and have a strong effect on the overall result.

**Anomalies vary greatly in length.** The shortest labelled interval has 11 samples and the longest has 4,218. Half of them have 121 samples or fewer. Long intervals have the most influence on sample-level scores.

**A few readings are extreme.** Most telemetry values lie between −1 and 1. Channel M-6 on MSL reaches 258.1. These readings were kept, because an extreme reading can be a real sign of a fault. They later form their own K-Means cluster.

## 7. Supervised learning methodology
### Models
Two classifiers were trained separately for each spacecraft:

- **Logistic Regression** multiplies each feature by a weight, adds the results and turns the sum into a probability: p = 1 / (1 + e^(−(w·x + b))). It is simple and a useful starting point. The setting C controls how large the weights may grow.
- **Decision Tree** splits the data with if-then rules. Each split is chosen to make the two groups purer, measured with Gini impurity: 1 − p₀² − p₁². It can follow non-linear patterns and is easy to explain. Depth and minimum leaf size limit how closely it can fit the Train data.

Both models use balanced class weights, so an error on a rare anomalous sample counts more in training. No samples were copied or removed to balance the classes.

### Tuning
Hyperparameters were chosen by 4-fold cross-validation on Train. All samples of a channel stayed in the same fold, and average precision was the score.

**Table 7.** Hyperparameters tried and chosen

| Model | Values tried | Best for SMAP | Best for MSL |
|---|---|---|---|
| Logistic Regression | C = 0.01, 0.1, 1, 10 | C = 10 | C = 1 |
| Decision Tree | Depth 4, 8, 12; leaf 100, 300; split 200, 600 | Depth 8, leaf 100, split 600 | Depth 4, leaf 100, split 600 |

The baseline settings were C = 1 for Logistic Regression, and depth 12, leaf 100 and split 200 for the Decision Tree. The next table shows the best cross-validation scores. For the Decision Trees, the score on the training folds is much higher than on the unseen fold, which is an early sign of overfitting.

**Table 8.** Best cross-validation scores (average precision, 4 folds)

| Spacecraft | Model | Unseen folds | Standard deviation | Training folds |
|---|---|---|---|---|
| SMAP | Logistic Regression | 0.1169 | 0.0253 | 0.1587 |
| SMAP | Decision Tree | 0.2169 | 0.0727 | 0.6789 |
| MSL | Logistic Regression | 0.3642 | 0.1387 | 0.3682 |
| MSL | Decision Tree | 0.2235 | 0.1071 | 0.5115 |

### Decision threshold
A classifier gives a probability, and the threshold decides when it becomes an alarm. All classifiers use a threshold of 0.5. Thresholds chosen on Train, with out-of-fold predictions, were also tried for the tuned models.

**Table 9.** Validation F1 of the tuned models at the default and the Train-chosen threshold

| Spacecraft | Model | F1 at 0.5 | Chosen threshold | F1 at chosen |
|---|---|---|---|---|
| SMAP | Logistic Regression | 0.2655 | 0.419 | 0.2237 |
| SMAP | Decision Tree | 0.2386 | 0.581 | 0.2590 |
| MSL | Logistic Regression | 0.1078 | 0.535 | 0.0979 |
| MSL | Decision Tree | 0.1587 | 0.653 | 0.1587 |

F1 rose for only one of the four models, so 0.5 was kept. Thresholds chosen directly on Validation were tested for the baseline models as well. For example, they raised the SMAP Decision Tree from 0.2602 to 0.3377. That number is too optimistic, because the same data chose and scored the threshold, so it is not used as a result.

### Choosing the final models
Only Validation results were used, in three steps:

1. Drop any model whose recall is not above its false-positive rate, because it is no better than random flagging.
1. Keep the models whose F1 is within 0.01 of the best remaining F1.
1. Choose the one with the lowest false-positive rate.

This gave the **baseline Decision Tree for SMAP** and the **tuned Decision Tree for MSL**. Both were saved and locked before Holdout was opened.

**Table 10.** Validation results of all models at the final settings (bold marks the selected model)

| Spacecraft | Model | Accuracy | Precision | Recall | FPR | F1 |
|---|---|---|---|---|---|---|
| SMAP | Baseline Logistic Regression | 0.4801 | 0.1619 | 0.7185 | 0.5555 | 0.2642 |
| SMAP | **Baseline Decision Tree** | **0.6701** | **0.1836** | **0.4466** | **0.2966** | **0.2602** |
| SMAP | Tuned Logistic Regression | 0.4806 | 0.1626 | 0.7227 | 0.5555 | 0.2655 |
| SMAP | Tuned Decision Tree | 0.6186 | 0.1611 | 0.4600 | 0.3577 | 0.2386 |
| SMAP | K-Means | 0.8194 | 0.1533 | 0.0862 | 0.0711 | 0.1103 |
| SMAP | Isolation Forest | 0.8284 | 0.1702 | 0.0828 | 0.0602 | 0.1114 |
| MSL | Baseline Logistic Regression | 0.6965 | 0.0767 | 0.1815 | 0.2456 | 0.1078 |
| MSL | Baseline Decision Tree | 0.6486 | 0.1037 | 0.3241 | 0.3149 | 0.1571 |
| MSL | Tuned Logistic Regression | 0.6965 | 0.0767 | 0.1815 | 0.2456 | 0.1078 |
| MSL | **Tuned Decision Tree** | **0.7004** | **0.1108** | **0.2796** | **0.2522** | **0.1587** |
| MSL | K-Means | 0.8333 | 0.0929 | 0.0741 | 0.0813 | 0.0824 |
| MSL | Isolation Forest | 0.8737 | 0.1390 | 0.0481 | 0.0335 | 0.0715 |

FPR is the false-positive rate: the share of normal samples that are wrongly flagged.

![Validation results used to choose the final models (blue marks the selected model)](../figures/06_model_selection.png)

*Figure 4. Validation results used to choose the final models (blue marks the selected model).*

## 8. Unsupervised learning methodology
K-Means groups similar samples without using the anomaly labels. The algorithm works in four steps:

1. Place K cluster centres.
1. Assign each sample to its nearest centre.
1. Move each centre to the mean of its samples.
1. Repeat until the centres stop moving much.

It was fitted on scaled Train data only, with the mini-batch version of the algorithm because the dataset is large.

### Choosing the number of clusters
The elbow method plots inertia, the sum of squared distances from each sample to its cluster centre. A good K is where the curve bends and more clusters add little. The curve for SMAP falls smoothly and shows no sharp bend. For MSL it bends at K = 2. The elbow alone does not settle the choice, so the silhouette score was also used. It measures how well separated the clusters are, and higher is better. It was highest at K = 4 on both spacecraft, so K = 4 was used.

**Table 11.** Silhouette score for each tested K (1,500 Train samples)

| Spacecraft | K = 2 | K = 3 | K = 4 | K = 5 |
|---|---|---|---|---|
| SMAP | 0.481 | 0.368 | **0.490** | 0.464 |
| MSL | 0.648 | 0.687 | **0.694** | 0.408 |

![Elbow curves on scaled Train features](../figures/03_elbow_curve.png)

*Figure 5. Elbow curves on scaled Train features.*

### What the clusters mean
The clusters mostly describe operating conditions, not faults.

**Table 12.** K-Means clusters on Train

| Spacecraft | Cluster | Share of samples | Anomalous |
|---|---|---|---|
| SMAP | Low, steady | 43.1% | 14.4% |
| SMAP | Mid-range, changing | 29.2% | 9.7% |
| SMAP | High, steady | 26.3% | 14.8% |
| SMAP | Commands active | 1.4% | 5.1% |
| MSL | High, steady | 42.1% | 12.0% |
| MSL | Low, changing | 37.6% | 6.8% |
| MSL | Commands active | 19.7% | 12.6% |
| MSL | Extreme readings | 0.6% | 82.5% |

One cluster stands out. The MSL "Extreme readings" cluster is 82.5% anomalous, but it has only 308 samples, and 61% of them come from channel M-6.

![The four clusters on the first two principal components. These keep only 34.0% (SMAP) and 23.2% (MSL) of the variance, so the picture is a simplified view](../figures/04_cluster_pca.png)

*Figure 6. The four clusters on the first two principal components. These keep only 34.0% (SMAP) and 23.2% (MSL) of the variance, so the picture is a simplified view.*

![Size, signal variation, command activity and anomaly share of each cluster](../figures/05_cluster_profiles.png)

*Figure 7. Size, signal variation, command activity and anomaly share of each cluster.*

### Using unsupervised methods to flag anomalies
A sample was flagged when it was further from its cluster centre than 95% of the Train samples. Isolation Forest, a second unsupervised method, isolates each sample with random splits. Samples that are isolated quickly are more unusual. It used 200 trees and the same 95% rule on its own score. Labels were used only to score these methods, not to fit them.

## 9. Model evaluation
### Metrics
**Table 13.** Meaning of the evaluation metrics

| Metric | Meaning in this project |
|---|---|
| Accuracy | Share of all samples classified correctly |
| Precision | Share of flagged samples that are really anomalous: TP / (TP + FP) |
| Recall | Share of anomalous samples that are flagged: TP / (TP + FN) |
| F1 | Balance of precision and recall: 2 × precision × recall / (precision + recall) |
| False-positive rate | Share of normal samples that are wrongly flagged: FP / (FP + TN) |
| ROC-AUC | How well the model ranks anomalous above normal samples; 0.5 is random |
| PR-AUC | Precision over all recall levels; random guessing gives the anomaly share |

TP is a true positive, TN a true negative, FP a false positive and FN a false negative. "Positive" means anomalous.

### Final results on unseen data
The two final models were scored once on Holdout, whose channels were never used for training, tuning or model selection.

**Table 14.** Final Holdout results

| Holdout metric | SMAP, baseline Decision Tree | MSL, tuned Decision Tree |
|---|---|---|
| Accuracy | 0.7268 | 0.8133 |
| Precision | 0.2151 | 0.1731 |
| Recall | 0.4578 | 0.2036 |
| F1 | 0.2927 | 0.1871 |
| False-positive rate | 0.2353 | 0.1148 |
| ROC-AUC | 0.5495 | 0.6657 |
| PR-AUC | 0.1830 | 0.1701 |
| F1 from flagging every sample | 0.2198 | 0.1909 |

**Table 15.** Confusion matrix counts on Holdout

| Spacecraft | True negative | False positive | False negative | True positive |
|---|---|---|---|---|
| SMAP | 60,985 | 18,768 | 6,090 | 5,143 |
| MSL | 11,126 | 1,443 | 1,181 | 302 |

On SMAP the model found 5,143 of 11,233 anomalous samples and missed 6,090. It also flagged 18,768 normal samples, so about four of every five alarms are false. On MSL it found 302 of 1,483 anomalous samples.

![Holdout confusion matrices (percentages are shares of each actual class)](../figures/07_holdout_confusion_matrices.png)

*Figure 8. Holdout confusion matrices (percentages are shares of each actual class).*

**Table 16.** 95% confidence intervals on Holdout, from resampling whole channels

| Spacecraft | Metric | Value | Low | High |
|---|---|---|---|---|
| SMAP | F1 | 0.2927 | 0.1454 | 0.4020 |
| SMAP | Recall | 0.4578 | 0.4266 | 0.4806 |
| SMAP | False-positive rate | 0.2353 | 0.1319 | 0.3465 |
| SMAP | Recall minus FPR | 0.2225 | 0.1045 | 0.3294 |
| SMAP | F1 minus flag-every-sample F1 | 0.0729 | −0.0083 | 0.1561 |
| MSL | F1 | 0.1871 | 0.1384 | 0.2766 |
| MSL | Recall | 0.2036 | 0.1378 | 0.3607 |
| MSL | False-positive rate | 0.1148 | 0.0169 | 0.2096 |
| MSL | Recall minus FPR | 0.0888 | 0.0077 | 0.2496 |
| MSL | F1 minus flag-every-sample F1 | −0.0038 | −0.1336 | 0.1437 |

The intervals are wide because there are few Holdout channels.

**Accuracy is misleading.** A model that never raises an alarm would reach 87.7% on SMAP and 89.4% on MSL, which is higher than both final models. Precision, recall and F1 are better measures here.

### Overfitting
F1 falls sharply from Train to unseen channels. The models learned patterns of the Train channels that do not carry over well.

**Table 17.** The final models in each partition

| Spacecraft | Partition | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| SMAP | Train | 0.8814 | 0.5279 | 0.8106 | 0.6394 | 0.9291 | 0.7861 |
| SMAP | Validation | 0.6701 | 0.1836 | 0.4466 | 0.2602 | 0.6864 | 0.2346 |
| SMAP | Holdout | 0.7268 | 0.2151 | 0.4578 | 0.2927 | 0.5495 | 0.1830 |
| MSL | Train | 0.8393 | 0.3689 | 0.7202 | 0.4879 | 0.8622 | 0.4399 |
| MSL | Validation | 0.7004 | 0.1108 | 0.2796 | 0.1587 | 0.5415 | 0.1135 |
| MSL | Holdout | 0.8133 | 0.1731 | 0.2036 | 0.1871 | 0.6657 | 0.1701 |

![The final models on Train, Validation and Holdout](../figures/08_train_validation_holdout.png)

*Figure 9. The final models on Train, Validation and Holdout.*

![ROC and precision-recall curves (dashed line: random guessing; dot: threshold of 0.5)](../figures/13_roc_and_pr_curves.png)

*Figure 10. ROC and precision-recall curves (dashed line: random guessing; dot: threshold of 0.5).*

## 10. Results and discussion
### Comparison of all models
Holdout values of models that were not selected are for comparison only. They did not change the choice.

**Table 18.** F1 of all models (bold marks the selected model)

| Model | SMAP Validation | SMAP Holdout | MSL Validation | MSL Holdout |
|---|---|---|---|---|
| Baseline Logistic Regression | 0.2642 | 0.3016 | 0.1078 | 0.2211 |
| Baseline Decision Tree | **0.2602** | **0.2927** | 0.1571 | 0.2439 |
| Tuned Logistic Regression | 0.2655 | 0.3021 | 0.1078 | 0.2211 |
| Tuned Decision Tree | 0.2386 | 0.2893 | **0.1587** | **0.1871** |
| K-Means | 0.1103 | 0.0640 | 0.0824 | 0.1233 |
| Isolation Forest | 0.1114 | 0.0629 | 0.0715 | 0.1490 |

**Table 19.** All models on Holdout (bold marks the final result; the others are for comparison only)

| Spacecraft | Model | Accuracy | Precision | Recall | FPR | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| SMAP | Baseline Logistic Regression | 0.5254 | 0.1843 | 0.8300 | 0.5175 | 0.3016 | 0.5168 |
| SMAP | **Baseline Decision Tree** | **0.7268** | **0.2151** | **0.4578** | **0.2353** | **0.2927** | **0.5495** |
| SMAP | Tuned Logistic Regression | 0.5257 | 0.1846 | 0.8314 | 0.5174 | 0.3021 | 0.5168 |
| SMAP | Tuned Decision Tree | 0.6941 | 0.2028 | 0.5042 | 0.2792 | 0.2893 | 0.5676 |
| SMAP | K-Means | 0.8108 | 0.0822 | 0.0523 | 0.0823 | 0.0640 | 0.6028 |
| SMAP | Isolation Forest | 0.8017 | 0.0755 | 0.0539 | 0.0930 | 0.0629 | 0.5660 |
| MSL | Baseline Logistic Regression | 0.7683 | 0.1713 | 0.3115 | 0.1778 | 0.2211 | 0.6759 |
| MSL | Baseline Decision Tree | 0.7719 | 0.1876 | 0.3486 | 0.1781 | 0.2439 | 0.5744 |
| MSL | Tuned Logistic Regression | 0.7683 | 0.1713 | 0.3115 | 0.1778 | 0.2211 | 0.6759 |
| MSL | **Tuned Decision Tree** | **0.8133** | **0.1731** | **0.2036** | **0.1148** | **0.1871** | **0.6657** |
| MSL | K-Means | 0.7804 | 0.1065 | 0.1463 | 0.1448 | 0.1233 | 0.5023 |
| MSL | Isolation Forest | 0.8765 | 0.2729 | 0.1025 | 0.0322 | 0.1490 | 0.6413 |

![All models on Holdout (blue: selected before Holdout; gray: comparison only)](../figures/09_holdout_all_models.png)

*Figure 11. All models on Holdout (blue: selected before Holdout; gray: comparison only).*

![Validation and Holdout results of every model](../figures/11_validation_and_holdout.png)

*Figure 12. Validation and Holdout results of every model.*

**The models learned a real but weak signal.** Recall is higher than the false-positive rate by 22.3 points on SMAP (95% interval 10.4 to 32.9) and 8.9 points on MSL (0.8 to 25.0). The models flag anomalous samples more often than normal ones.

**They do not clearly beat the simplest rule.** Compared with flagging every sample, F1 is 0.0729 higher on SMAP, but the 95% interval runs from −0.0083 to 0.1561. On MSL, F1 is 0.0038 lower.

**The SMAP choice is a trade-off.** On Validation, tuned Logistic Regression had a slightly higher F1, but it wrongly flagged 55.6% of normal samples. The Decision Tree flagged 29.7%. The cost is lower recall: 44.7% against 72.3%.

**Supervised models scored higher than unsupervised ones.** The difference between the selected model and the unsupervised methods is clear on SMAP. On MSL it could be due to chance.

**Tuning gave no useful gain.** It changed Holdout F1 by less than 0.004 in three of four cases. In the fourth, the MSL Decision Tree, F1 fell from 0.2439 to 0.1871, although that difference is also not certain.

### Results by channel
Results depend strongly on the channel. Holdout F1 ranges from 0.041 (E-6) to 0.707 (D-13) on SMAP, and from 0.101 (F-4) to 0.522 (S-2) on MSL. Three channels, D-3, D-4 and E-4, give 84% of the anomalous samples found on SMAP.

**Table 20.** Final models on each Holdout channel

| Spacecraft | Channel | Samples | Anomalous | Precision | Recall | FPR | F1 |
|---|---|---|---|---|---|---|---|
| SMAP | A-4 | 8,079 | 111 | 0.030 | 0.775 | 0.345 | 0.058 |
| SMAP | D-13 | 7,662 | 161 | 1.000 | 0.547 | 0.000 | 0.707 |
| SMAP | D-3 | 8,639 | 3,276 | 0.315 | 0.438 | 0.581 | 0.367 |
| SMAP | D-4 | 8,472 | 3,248 | 0.430 | 0.469 | 0.387 | 0.448 |
| SMAP | E-10 | 8,504 | 322 | 0.042 | 0.326 | 0.295 | 0.074 |
| SMAP | E-11 | 8,513 | 295 | 0.048 | 0.373 | 0.266 | 0.085 |
| SMAP | E-4 | 8,353 | 2,812 | 0.583 | 0.486 | 0.177 | 0.530 |
| SMAP | E-6 | 8,299 | 66 | 0.022 | 0.333 | 0.120 | 0.041 |
| SMAP | E-8 | 8,531 | 623 | 0.069 | 0.469 | 0.498 | 0.120 |
| SMAP | G-3 | 7,906 | 51 | 0.500 | 0.196 | 0.001 | 0.282 |
| SMAP | G-7 | 8,028 | 268 | 0.227 | 0.399 | 0.047 | 0.290 |
| MSL | C-1 | 2,263 | 312 | 0.526 | 0.192 | 0.028 | 0.282 |
| MSL | C-2 | 2,050 | 137 | 0.323 | 0.394 | 0.059 | 0.355 |
| MSL | D-16 | 2,190 | 651 | 1.000 | 0.109 | 0.000 | 0.197 |
| MSL | F-4 | 3,421 | 71 | 0.056 | 0.493 | 0.175 | 0.101 |
| MSL | M-5 | 2,302 | 301 | 0.100 | 0.252 | 0.342 | 0.143 |
| MSL | S-2 | 1,826 | 11 | 0.500 | 0.545 | 0.003 | 0.522 |

![Recall and false-positive rate on each Holdout channel](../figures/10_holdout_by_channel.png)

*Figure 13. Recall and false-positive rate on each Holdout channel.*

![Labelled anomalies (orange) and model alarms (blue) on every Holdout channel. Blue outside orange is a false alarm](../figures/14_holdout_alarm_timeline.png)

*Figure 14. Labelled anomalies (orange) and model alarms (blue) on every Holdout channel. Blue outside orange is a false alarm.*

### Anomalous intervals and false alarms
Most anomalous intervals triggered at least one alarm: 15 of 15 on SMAP and 6 of 8 on MSL. The median delay was 9 samples on SMAP and 4 on MSL. This sounds better than it is, because one flagged sample counts as a detection.

**Table 21.** Detection of each labelled Holdout interval

| Spacecraft | Channel | Start | End | Samples flagged | First alarm after |
|---|---|---|---|---|---|
| SMAP | A-4 | 4,550 | 4,660 | 77.5% | 2 |
| SMAP | D-13 | 5,070 | 5,230 | 54.7% | 22 |
| SMAP | D-3 | 5,225 | 8,500 | 43.8% | 0 |
| SMAP | D-4 | 5,225 | 8,472 | 46.9% | 0 |
| SMAP | E-10 | 5,000 | 5,050 | 54.9% | 9 |
| SMAP | E-10 | 5,601 | 5,871 | 28.4% | 10 |
| SMAP | E-11 | 5,000 | 5,050 | 37.3% | 9 |
| SMAP | E-11 | 5,614 | 5,857 | 37.3% | 0 |
| SMAP | E-4 | 5,450 | 8,261 | 48.6% | 5 |
| SMAP | E-6 | 5,610 | 5,675 | 33.3% | 2 |
| SMAP | E-8 | 5,400 | 6,022 | 46.9% | 0 |
| SMAP | G-3 | 4,200 | 4,250 | 19.6% | 12 |
| SMAP | G-7 | 3,650 | 3,750 | 44.6% | 18 |
| SMAP | G-7 | 5,050 | 5,100 | 39.2% | 21 |
| SMAP | G-7 | 7,560 | 7,675 | 36.2% | 34 |
| MSL | C-1 | 550 | 750 | 29.9% | 0 |
| MSL | C-1 | 2,100 | 2,210 | 0.0% | Not detected |
| MSL | C-2 | 290 | 390 | 53.5% | 0 |
| MSL | C-2 | 1,540 | 1,575 | 0.0% | Not detected |
| MSL | D-16 | 600 | 1,250 | 10.9% | 109 |
| MSL | F-4 | 2,700 | 2,770 | 49.3% | 3 |
| MSL | M-5 | 1,250 | 1,550 | 25.2% | 45 |
| MSL | S-2 | 900 | 910 | 54.5% | 5 |

The last column counts samples from the start of the interval.

![Share of each labelled Holdout interval that was flagged, and the delay to the first alarm](../figures/15_holdout_interval_detection.png)

*Figure 15. Share of each labelled Holdout interval that was flagged, and the delay to the first alarm.*

The models also raised 3,617 separate false alarms on SMAP and 111 on MSL. Most SMAP false alarms are short: 75% last five samples or fewer.

**Table 22.** Length of false-alarm episodes on Holdout

| Episode length (samples) | SMAP episodes | SMAP samples | MSL episodes | MSL samples |
|---|---|---|---|---|
| 1 | 1,380 | 1,380 | 5 | 5 |
| 2 to 5 | 1,350 | 3,982 | 25 | 85 |
| 6 to 20 | 788 | 7,481 | 66 | 771 |
| 21 to 100 | 88 | 3,550 | 15 | 582 |
| Over 100 | 11 | 2,375 | 0 | 0 |

![Length of false-alarm episodes on Holdout](../figures/16_false_alarm_episodes.png)

*Figure 16. Length of false-alarm episodes on Holdout.*

## 11. Limitations
- **Few Holdout channels.** There are 11 for SMAP and 6 for MSL, so the confidence intervals are wide.
- **Label information in the split.** Anomaly counts of all channels, including Holdout, were used to balance the partitions. Holdout features were also summarised during data checks. No model or threshold used Holdout results.
- **Related channels in different partitions.** SMAP channels D-3 and D-4 in Holdout resemble D-1 in Train. Without them, SMAP F1 falls to 0.2131. The F1 from flagging every sample also falls, to 0.1198. On MSL, M-3 is in Train and the similar M-4 is in Validation.
- **Selection rule.** It was written after the Validation results were seen, but before Holdout was opened. With an F1 margin of 0.005 or less, it would choose Logistic Regression for SMAP.
- **Short history.** The features cover 10 samples at most, so slow drifts and long unusual patterns are hard to see.
- **Default threshold.** The classifiers use 0.5. This is not matched to a real cost of missed anomalies and false alarms.
- **No real time.** The data has no timestamps, so delays are given in samples, not minutes.

- **Labels are intervals.** Every sample inside a labelled interval counts as anomalous, even if it looks normal. This lowers the measured recall.

## 12. Conclusion
SpaceGuard completed a full machine learning workflow on real NASA telemetry: data checks, features, classification, clustering, model selection and one final test on unseen channels.

The Decision Trees learned a weak signal that carries over to new channels. They are not accurate enough for real monitoring, and on MSL they are no better than flagging every sample by F1. K-Means was more useful for describing operating conditions than for finding anomalies.

The most promising next steps are:

1. Use longer history, for example a forecasting model that flags large prediction errors.
1. Join nearby alarms and ignore very short ones, to reduce false alarms.
1. Keep related channels in the same partition and repeat the split several times.
1. Test any improved system on new data, because this Holdout has now been used.

### Requirements covered
**Table 23.** Where each project requirement is covered

| Requirement | Where |
|---|---|
| Real-world dataset | Section 4 |
| Data preprocessing | Section 5 |
| Exploratory data analysis | Section 6 |
| Supervised classification models | Section 7 |
| Unsupervised learning (K-Means, elbow method) | Section 8 |
| Evaluation metrics and confusion matrix | Section 9 |
| Comparison, results and discussion | Section 10 |
| Limitations and conclusion | Sections 11 and 12 |
| Notebook output and code | [The notebook](../SpaceGuard_NASA_Telemetry_OEL.ipynb) |

## References
[1] K. Hundman, V. Constantinou, C. Laporte, I. Colwell and T. Soderstrom, "Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding," KDD 2018. https://arxiv.org/abs/1802.04431

[2] Telemanom repository, which links to the SMAP and MSL telemetry and the anomaly labels. https://github.com/khundman/telemanom
