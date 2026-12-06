# Predicting Baseball Pitch Outcomes Using Machine Learning

This project uses MLB Statcast pitch-level data to study changes in run expectancy across pitch and game situations, explore clusters of pitch characteristics, and train classifiers for the sign of a pitch's change in run expectancy.

## Objective and guiding questions

The objective of this project is to determine how pitch characteristics, game situations, handedness matchups, and pitch sequences relate to pitch outcomes and changes in run expectancy.

- How do game state, pitch type, pitch characteristics, and prior-pitch information affect the sign of `delta_run_exp`?
- How do run-expectancy changes differ between straight and opposite handedness matchups within the same game situation?
- How do these results vary across broad pitch categories, individual pitch types, and pitch sequences?
- Can supervised machine-learning models classify whether a pitch increases or decreases run expectancy?
- How accurately do the final model and individual pitch-location features predict the binary pitch outcome?
- Do unsupervised clustering methods find natural pitch groups that correspond to known pitch categories or pitch names?

The repository has three related but distinct workflows:

1. A bronze/silver/gold data pipeline for preparing Statcast data.
2. Descriptive run-expectancy comparisons for handedness, pitch types, and pitch sequences, plus unsupervised pitch clustering.
3. Binary classification model comparisons, LightGBM tuning, held-out testing, and feature-importance analysis.

> **Not a pre-pitch model:** classification features include `plate_x` and `plate_z`, the recorded location of the pitch at the plate, as well as release and movement measurements. The model uses measurements observed during or after delivery, so it is not strictly a pre-pitch prediction model.

## Dataset and source

The ingestion script uses [`pybaseball`](https://github.com/jldbc/pybaseball) to retrieve pitch-level Statcast data from [Baseball Savant](https://baseballsavant.mlb.com/statcast_search). It queries regular-season months (March through October), beginning **March 1, 2021** and ending **December 4, 2026**; only rows with `game_type == "R"` are retained. Statcast data is queried on demand, so a later rerun can reflect updates to the source dataset.

Selected fields include game and pitch identifiers, pitch labels, velocity, spin, movement, plate location, batter and pitcher handedness, balls and strikes, outs, base occupancy, inning and score context, `delta_run_exp`, and pitch outcome descriptions. The exact column list is in `src/data_engineering/data_ingestion.py`.

The `data/` folder is not pushed to GitHub because it is too large. The data can be obtained by running the data ingestion pipeline, but ingestion may take substantial time and memory.

### Download project data and model checkpoint

The project datasets and trained model checkpoint are available in this [public Google Drive folder](https://drive.google.com/drive/folders/12B4z8UWxt9B8Ql66DmyNW8-AVwz-dpbU?usp=sharing). Download the data folders into the repository's `data/` directory, preserving their folder structure. Download `lightgbm_final_model.pkl` into `results/final_model/` to use the saved final model.

## Target variable

The classification target is `pitch_outcome`, created in `src/data_engineering/gold_ml_classification.py`:

| Class | Definition | Interpretation |
|---|---|---|
| `1` | `delta_run_exp > 0` | Positive change in run expectancy; favors the offense |
| `0` | `delta_run_exp <= 0` | Zero or negative change in run expectancy |

The task is to classify the sign, not to predict the numerical value of `delta_run_exp`. The raw `delta_run_exp` is retained in the data for reference but explicitly excluded from the model predictors.

## Data preprocessing and feature engineering

### Bronze and silver stages

1. **Bronze ingestion:** retrieve selected Statcast columns, filter to regular-season games, remove duplicate pitches using `game_pk`, `at_bat_number`, and `pitch_number`, then sort by date and pitch order.
2. **Silver cleanup:** remove fully duplicated rows; standardize selected pitch labels (`Split-Finger`/`Forkball` to `Splitter`, `Slow Curve` to `Curveball`) and codes (`FS`/`FO` to `ST`, `SC` to `CU`); parse dates; convert runner IDs to binary base-occupancy indicators; and sort chronologically.

### Classification gold dataset

`src/data_engineering/gold_ml_classification.py` sorts pitches within each at-bat and creates:

- The immediately previous pitch type and release speed.
- Current and previous total movement, where `total_movement = sqrt(pfx_x² + pfx_z²)`.
- Velocity and movement differences between consecutive pitches.
- A same-pitch-type indicator.
- Handedness matchup (`Straight` for same-handed, `Opposite` otherwise).
- The balls-strikes count, runner totals, runners in scoring position, bases-loaded, two-strike, and three-ball indicators.

Rows with unknown/other/pitch-out labels, missing required values, or any remaining missing data are removed. A missing previous-pitch value also removes the first pitch of each at-bat from the classification dataset. The script drops selected metadata and outcome-description columns before saving the classification gold CSV.

Categorical predictors are one-hot encoded with unknown categories ignored at transform time. Numeric features pass through unchanged in the tree-based LightGBM workflow. Logistic regression, elastic net, neural network, and linear SVC workflows standardize their numeric inputs.

### Run-expectancy analysis datasets

The separate `model_1`–`model_5` gold transforms prepare contextual run-expectancy comparisons:

| Dataset | Comparison |
|---|---|
| Model 1 | Same count, outs, and base occupancy; compares straight vs. opposite handedness |
| Model 2 | Adds broad pitch category (Fastball, Breaking, Offspeed) |
| Model 3 | Adds individual pitch type (4-Seam, Sinker, Splitter, etc.) |
| Model 4 | Adds current and previous pitch category |
| Model 5 | Adds current and previous individual pitch type |

### Run Expectancy Adjustments

The run expectancy analyses use adjusted `delta_run_exp` values to account for differences in game situations. A pitch's run value can depend on the number of balls and strikes, outs, and runners on base, so these adjustments provide a more meaningful comparison between pitches in similar situations.

- **Models 2–5:** `delta_run_exp_over_expected` measures the difference between a pitch's actual `delta_run_exp` and the average `delta_run_exp` of all pitches in the same game situation (balls, strikes, outs, and base occupancy). This provides a common baseline for comparing pitch categories, pitch types, and previous-pitch characteristics.
- **Model 1:** `delta_run_exp_above_average_situation` measures the same overall situation-based adjustment. Model 1 also uses `delta_run_exp_above_average_situation_minus_group`, which compares each pitch against the average for the opposite handedness matchup within the same game situation. This allows Straight and Opposite matchups to be compared directly.

These adjusted values are used for descriptive analysis. They are not the classification model's prediction target, which is `pitch_outcome`.

### Clustering gold dataset

The clustering transform retains pitch labels and physical measurements: release speed, release spin rate, horizontal and vertical movement, and spin axis. Horizontal movement is flipped for left-handed pitchers. Clustering scripts represent spin axis with sine and cosine (to handle its circular scale) and standardize the numeric features.

## Training, validation, and metrics

The classification split is made by **game**, not by pitch: `GroupShuffleSplit` holds out 20% of games with `random_state=42` and asserts that no `game_pk` is shared between train and test. The saved split contains **2,521,583 training pitches** and **631,700 test pitches**.

Classifier comparisons and hyperparameter tuning use five-fold `GroupKFold` cross-validation grouped by `game_pk` on the training partition. The threshold-tuning script generates out-of-fold training probabilities and searches thresholds from 0.30 to 0.70 in increments of 0.01. The held-out test data is not used to select the threshold. The final model is fitted on the full training split and evaluated on the held-out test split.

**Primary metric:** F1 for positive class `pitch_outcome = 1`, used to compare classifiers and select the LightGBM threshold. **Secondary metrics:** accuracy, precision, recall, and ROC-AUC. ROC-AUC is calculated from predicted probabilities; comparison accuracy, precision, recall, and F1 use the estimator's default classification threshold. The final test classification metrics use the tuned threshold of 0.46.

## Classifier comparison

The values below are means from the saved 5-fold training cross-validation reports in `results/ml_classification_model/`; they are not held-out test results.

| Classifier | Accuracy | Precision | Recall | F1 (primary) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.563970 | 0.479035 | 0.538724 | 0.507124 | 0.578704 |
| Elastic Net Logistic Regression | 0.564008 | 0.479075 | 0.538773 | 0.507168 | 0.578714 |
| Random Forest | 0.798963 | 0.765356 | 0.745865 | 0.755484 | 0.852662 |
| Gradient Boosting | 0.787668 | 0.787767 | 0.670867 | 0.724600 | 0.838427 |
| Histogram Gradient Boosting | 0.802382 | 0.786782 | 0.720726 | 0.752305 | 0.855242 |
| XGBoost | 0.801305 | 0.789858 | 0.712340 | 0.749098 | 0.854455 |
| LightGBM (initial comparison) | 0.804945 | 0.770369 | 0.757295 | **0.763775** | 0.864386 |
| Multi-Layer Perceptron (MLP) | **0.810403** | 0.811652 | 0.709504 | 0.757046 | **0.867526** |
| Linear SVC | 0.563908 | 0.478957 | 0.538344 | 0.506911 | 0.578778 |

The initial LightGBM configuration had the highest F1 in this comparison; the MLP had the highest accuracy and ROC-AUC. The LightGBM row is the initial 200-tree model, not the later tuned configuration.

## Selected LightGBM model and test results

The LightGBM tuning script evaluates 12 fixed configurations with grouped cross-validation and ranks them by mean F1. Configuration 12 was selected (saved mean CV F1 **0.764238**). Its tuned hyperparameters are:

| Hyperparameter | Value |
|---|---:|
| `n_estimators` | 300 |
| `learning_rate` | 0.10 |
| `max_depth` | 8 |
| `num_leaves` | 31 |
| `min_child_samples` | 50 |
| `subsample` | 0.10 |
| `subsample_freq` | 1 |
| `colsample_bytree` | 0.80 |
| `reg_lambda` | 1.0 |
| `class_weight` | `balanced` |
| `random_state` | 42 |

The threshold search selected **0.46** using out-of-fold training predictions. Its OOF F1 was **0.764967**, compared with **0.764239** at threshold 0.50.

The tuning and threshold scripts write their results to reports. The final training script currently specifies the selected hyperparameters and threshold as constants; it does not parse those reports. The values in that script match the selected configuration and threshold reported here.

The final held-out test metrics, verified against `results/final_model/lightgbm_final_test_results.txt`, are:

| Test metric | Result |
|---|---:|
| Accuracy | 0.801657 |
| Precision | 0.754605 |
| Recall | 0.775603 |
| **F1 (primary)** | **0.764960** |
| ROC-AUC | 0.863978 |

Confusion matrix (rows are actual classes, columns are predicted classes):

|  | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 302,518 | 66,304 |
| Actual 1 | 58,989 | 203,889 |

The final script saves the fitted preprocessing/model pipeline and threshold to `results/final_model/lightgbm_final_model.pkl`, and writes the evaluation report to `results/final_model/lightgbm_final_test_results.txt`.

## Feature importance

The three feature-importance scripts use the saved final LightGBM model. Categorical variables are one-hot encoded; the built-in importance and SHAP summaries aggregate encoded values back to original features.

| Method | Evaluation setup | Leading results |
|---|---|---|
| LightGBM built-in gain and split | Full fitted model; gain is the primary ranking | `plate_x`: 43.10% of total gain; `plate_z`: 37.23%; then `pfx_x` and `pfx_z` |
| Permutation importance | 50,000 sampled test rows; 5 repeats; F1 at threshold 0.46 | `plate_z`: mean F1 decrease 0.181048; `plate_x`: 0.179038; then `pfx_x` and `pfx_z` |
| SHAP (`TreeExplainer`) | 5,000 sampled test rows; class 1 | `plate_z`: mean absolute SHAP 1.033032; `plate_x`: 1.026048; then `pfx_z` and `pfx_x` |

Pitch location dominates all three rankings. Built-in gain reports 80.33% combined for `plate_x` and `plate_z` (43.10% + 37.23%). This is a key reason the model must not be interpreted as a purely pre-pitch predictor. These importance measures describe model associations, not causal effects. SHAP positive values push toward class 1 and negative values toward class 0.

The scripts write text reports and PNG visualizations to `results/feature_importance_final_model/`.

## Run-expectancy analyses: Models 1–5

The names Model 1–5 refer to five **descriptive analyses**, not five trained classification or regression estimators. Their gold-data scripts calculate contextual run-expectancy fields; the corresponding `src/model_N/analysis.py` scripts summarize mean, median, standard deviation, and count, compare straight and opposite handedness, and save plots and CSV reports. For Models 2–5, results use `delta_run_exp_over_expected` (observed change minus the average for the same balls-strikes, outs, and base-occupancy state in the filtered analysis data). Model 1 compares against the opposite handedness group within the same game state.

All reported mean differences below are **straight minus opposite**. Positive adjusted change means run expectancy increased more (or decreased less) on average relative to the stated baseline; it is not evidence that handedness or pitch choice caused the outcome.

### Model 1 — handedness by game state

Model 1 compares handedness matchups across balls-strikes counts, outs, and the occupancy of each base. The analysis value, `delta_run_exp_above_average_situation_minus_group`, compares each pitch with the opposite-handedness matchup in the same game state.

| Matchup | Pitches | Mean adjusted `delta_run_exp` |
|---|---:|---:|
| Straight | 1,924,818 | -0.003406 |
| Opposite | 2,345,598 | +0.003463 |

The overall straight-minus-opposite difference is **-0.006870**. These means aggregate over all game states; the saved CSV contains the group summary and difference.

### Model 2 — handedness by pitch category

Model 2 adds three broad pitch categories: Fastball, Breaking, and Offspeed. The table shows sample counts by matchup and each category's adjusted mean.

| Pitch category | Straight n | Straight mean | Opposite n | Opposite mean | Difference |
|---|---:|---:|---:|---:|---:|
| Fastball | 1,097,207 | -0.002278 | 1,289,211 | +0.002067 | -0.004345 |
| Breaking | 692,537 | -0.002188 | 606,378 | +0.001097 | -0.003284 |
| Offspeed | 131,103 | +0.002694 | 446,277 | +0.000741 | +0.001953 |

The direction of the matchup difference is not uniform across categories: straight-minus-opposite is negative for fastballs and breaking pitches, and positive for offspeed pitches.

### Model 3 — handedness by individual pitch type

Model 3 replaces broad categories with the individual pitch names present in the filtered data. The saved results include 13 pitch types:

| Pitch type | Total n | Straight mean | Opposite mean | Difference |
|---|---:|---:|---:|---:|
| 4-Seam Fastball | 1,388,860 | -0.000737 | +0.001810 | -0.002547 |
| Changeup | 462,665 | +0.002882 | +0.001205 | +0.001677 |
| Curveball | 286,960 | +0.002848 | +0.001252 | +0.001596 |
| Cutter | 328,101 | -0.003532 | +0.001955 | -0.005487 |
| Eephus | 3,820 | +0.050386 | +0.048886 | +0.001500 |
| Knuckle Curve | 84,610 | +0.000605 | -0.000056 | +0.000661 |
| Knuckleball | 1,828 | +0.033468 | +0.013842 | +0.019626 |
| Screwball | 235 | +0.015178 | +0.017528 | -0.002350 |
| Sinker | 669,457 | -0.004089 | +0.002891 | -0.006981 |
| Slider | 645,033 | -0.003035 | +0.000592 | -0.003627 |
| Slurve | 19,669 | -0.003735 | +0.000889 | -0.004624 |
| Splitter | 109,067 | -0.001346 | -0.002876 | +0.001530 |
| Sweeper | 262,408 | -0.003640 | +0.002806 | -0.006446 |

The result varies substantially by pitch type. Rare pitch means, especially Screwball, Eephus, and Knuckleball, have much smaller support than common pitches and should be treated cautiously.

### Model 4 — handedness by current and previous pitch category

Model 4 compares the sequence of the **previous pitch category → current pitch category**, using Fastball, Breaking, and Offspeed. The following table reports the mean adjusted run-expectancy change and sample count for each matchup and sequence.

| Previous → current category | Total n | Straight mean | Opposite mean | Difference |
|---|---:|---:|---:|---:|
| Fastball → Fastball | 1,025,106 | -0.004843 | -0.000266 | -0.004577 |
| Breaking → Fastball | 483,020 | +0.000505 | +0.005855 | -0.005350 |
| Offspeed → Fastball | 213,967 | +0.005899 | +0.006432 | -0.000534 |
| Fastball → Breaking | 502,711 | +0.000128 | +0.004477 | -0.004349 |
| Breaking → Breaking | 385,810 | -0.006046 | -0.003154 | -0.002891 |
| Offspeed → Breaking | 72,995 | -0.003174 | +0.000541 | -0.003715 |
| Fastball → Offspeed | 245,496 | +0.005434 | +0.003937 | +0.001497 |
| Breaking → Offspeed | 105,759 | +0.000143 | -0.000946 | +0.001089 |
| Offspeed → Offspeed | 131,591 | -0.001699 | -0.004071 | +0.002372 |

The handedness difference depends on the sequence: it is negative for six of the nine category transitions and positive for the three sequences ending in Offspeed after Fastball, Breaking, or Offspeed categories, respectively (see table for exact values).

### Model 5 — handedness by current and previous pitch type

Model 5 expands the sequence analysis from broad categories to individual pitch types. It saves summary statistics and straight-minus-opposite differences for every observed current/previous pitch pair. Its charts include sequences with at least 1,000 pitches across both matchups.

| Previous → current pitch | Total n | Straight mean | Opposite mean | Difference |
|---|---:|---:|---:|---:|
| 4-Seam Fastball → 4-Seam Fastball | 465,061 | -0.004390 | -0.002252 | -0.002138 |
| Sinker → Sinker | 186,224 | -0.006304 | +0.001875 | -0.008179 |
| Slider → Slider | 176,911 | -0.006101 | -0.005543 | -0.000558 |
| 4-Seam Fastball → Slider | 162,828 | -0.000719 | +0.003944 | -0.004664 |
| Slider → 4-Seam Fastball | 153,825 | +0.003059 | +0.006312 | -0.003253 |
| 4-Seam Fastball → Changeup | 121,748 | +0.007784 | +0.004510 | +0.003274 |
| Changeup → 4-Seam Fastball | 113,167 | +0.008517 | +0.005548 | +0.002969 |
| Changeup → Changeup | 99,596 | -0.004356 | -0.003240 | -0.001117 |

Among sequences with at least 10,000 pitches, the largest absolute handedness mean difference in the saved report is for **Cutter → Slider**: straight mean -0.004488, opposite mean +0.006640, difference **-0.011128** (14,369 pitches). This is still a descriptive subgroup result, not a causal or significance-tested finding.

Taken together, Models 1–5 show that adjusted group averages differ by matchup, category, pitch type, and sequence; there is no single uniform handedness effect across all breakdowns. All values are averages over observed data and do not control for every relevant factor. The corresponding saved CSVs and plots are under `results/model_1/analysis/` through `results/model_5/analysis/`.

## Pitch clustering

The MiniBatch K-Means, Gaussian Mixture Model (GMM), and DBSCAN scripts cluster the physical measurements in the clustering gold dataset: release speed, release spin rate, pitcher-adjusted horizontal movement, vertical movement, and sine/cosine-transformed spin axis. Numeric features are standardized. MiniBatch K-Means uses the full cleaned dataset; GMM uses a reproducible sample of 100,000 pitches; DBSCAN uses a reproducible sample of 50,000.

K-Means and GMM each test three clusters and 13 clusters (the observed pitch-name count). DBSCAN runs two experiments varying `eps` (0.8 and 1.0), each with `min_samples=10`; the number of clusters is determined by DBSCAN. Silhouette measures geometric cluster separation. ARI and NMI compare cluster assignments with known pitch categories and names; they measure agreement, not predictive accuracy.

| Algorithm / experiment | Sample | Clusters | Silhouette | Category ARI / NMI | Pitch-name ARI / NMI | Noise |
|---|---:|---:|---:|---:|---:|---:|
| MiniBatch K-Means, k=3 | Full cleaned data | 3 | 0.3474 | 0.6791 / 0.6134 | 0.3619 / 0.4694 | — |
| MiniBatch K-Means, pitch-name count | Full cleaned data | 13 | 0.2599 | 0.2253 / 0.4400 | 0.4090 / 0.5360 | — |
| GMM, k=3 | 100,000 | 3 | 0.3186 | 0.6068 / 0.5864 | 0.3547 / 0.4642 | — |
| GMM, pitch-name count | 100,000 | 13 | 0.1243 | 0.1619 / 0.3902 | 0.2276 / 0.4334 | — |
| DBSCAN, eps=0.8 | 50,000 | 1 | — | 0.0056 / 0.0050 | 0.0024 / 0.0093 | 0.53% |
| DBSCAN, eps=1.0 | 50,000 | 3 | 0.5952 | 0.0033 / 0.0044 | 0.0015 / 0.0102 | 0.21% |

MiniBatch K-Means with three clusters has the strongest agreement with the broad pitch categories among these experiments (ARI 0.6791, NMI 0.6134). Increasing the cluster count to 13 improves pitch-name agreement but does not improve agreement with broad categories. DBSCAN's eps=1.0 experiment has a moderate silhouette score but near-zero ARI/NMI agreement with the known categories and pitch names; eps=0.8 produces one cluster, so a silhouette score is not defined. This illustrates that geometrically separated clusters need not correspond to baseball pitch labels. Results and generated cluster plots are in `results/clustering/{kmeans,gmm,dbscan}/`.

## Repository structure

```text
.
├── data/
│   ├── bronze/statcast_data.csv
│   ├── silver/statcast_data.csv
│   └── gold/
│       ├── clustering_statcast_data.csv
│       ├── ml_classification_statcast_data.csv
│       ├── ml_classification_train.csv
│       ├── ml_classification_test.csv
│       └── model_1_statcast_data.csv ... model_5_statcast_data.csv
├── results/
│   ├── clustering/{kmeans,gmm,dbscan}/
│   ├── feature_importance_final_model/
│   ├── final_model/
│   ├── hyperparameter_tuning/
│   ├── ml_classification_model/
│   ├── model_1/ ... model_5/
│   └── threshold_tuning/
├── src/
│   ├── clustering/                         # K-Means, GMM, DBSCAN
│   ├── data_engineering/                  # Ingestion and data transforms
│   ├── feature_importance_final_model/
│   ├── final_model/
│   ├── hyperparameter_tuning/
│   ├── ml_classification_model/
│   ├── model_1/ ... model_5/               # Run-expectancy analysis
│   ├── pipelines/                          # End-to-end final-model pipeline
│   └── threshold_tuning/
├── .gitignore
├── README.md
└── requirement.txt
```

`src/model_1/analysis.py` through `src/model_5/analysis.py` generate descriptive comparison outputs. `results/` contains saved CSV summaries, text reports, and plots; the final-model directory also contains the serialized model. Additional `results/model_2/linear_regression/` tables and plots are present, but there is no corresponding linear-regression training script under `src/`.

## Installation and execution

The repository provides an unpinned `requirements.txt` with its direct Python dependencies. From the repository root, create and activate an environment, then install them:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Run the final model test script with downloaded data

If you downloaded the project data from the public Google Drive folder described earlier and placed it under `data/`, run the final-model test script from the repository root:

```powershell
python src\final_model\light_gbm_final_test.py
```

The script uses the imported `data/gold/ml_classification_train.csv` and `data/gold/ml_classification_test.csv` files to train the final LightGBM model and evaluate it on the test set. It saves the model and test results under `results/final_model/`.

### Run the final model pipeline

To reproduce the final classification model and its test results, run:

```powershell
python src\pipelines\final_model_pipeline.py
```

This retrieves Statcast data, builds the classification datasets and game-level train/test split, trains the selected LightGBM model with the already selected hyperparameters and threshold, and saves the fitted model and test results under `results/final_model/`. It skips hyperparameter and threshold tuning to avoid repeating those longer experiments. On the project computer, it took about **20 minutes** to run. Internet access is required, and runtime can vary with hardware and network conditions.

### Run the complete project

To run every project workflow, including data preparation, EDA, classifier comparisons and tuning, final model evaluation, feature-importance analyses, clustering, and all five run-expectancy analyses, run:

```powershell
python src\pipelines\total_pipeline.py
```

The full pipeline took about **5 hours** on the project computer because of the data volume and computationally intensive analyses. Expect substantial memory use and allow for runtime to vary by computer. This command is intended for running the complete project, while the final model pipeline above is the shorter route for reproducing the main model results.

### Other focused pipelines

The data engineering pipeline creates the Bronze, Silver, and task-specific Gold datasets without running analyses:

```powershell
python src\pipelines\data_ingestion.py
```

Other pipeline entry points are available for focused EDA, classifier comparisons, hyperparameter tuning, threshold tuning, clustering, run-expectancy analysis, and feature importance under `src/pipelines/`.

The pipelines retrieve Statcast data from Baseball Savant. The source may receive stat corrections or other historical updates, so rerunning a pipeline can result in very small differences from the results reported in this README and the project report. Run all commands from the repository root; the scripts use paths relative to it.

## Conclusion and overall takeaways

This project built an end-to-end Statcast workflow that cleans pitch-level data, calculates contextual run-expectancy adjustments, compares handedness and pitch sequences, clusters pitch characteristics, and predicts the sign of change in run expectancy. The descriptive analyses show that adjusted run-expectancy differences vary by pitch category, pitch type, handedness matchup, and sequence, but these observational averages do not establish causal effects.

For classification, LightGBM was selected as the final model after grouped cross-validation and threshold tuning. It achieved **0.801657 accuracy**, **0.754605 precision**, **0.775603 recall**, **0.764960 F1**, and **0.863978 ROC-AUC** on the held-out test set with a 0.46 decision threshold. Pitch location was the dominant predictive signal: `plate_x` and `plate_z` ranked first and second across importance methods. As a result, the model should not be treated as a pre-pitch predictor because it uses pitch-location and other post-release measurements.

The clustering experiments showed that the broad Fastball/Breaking/Offspeed structure is recoverable by K-Means and GMM, particularly with three clusters, but that increasing the cluster count or applying DBSCAN did not clearly reproduce the full set of known pitch names. Overall, the project demonstrates useful predictive and descriptive patterns in MLB pitch data while highlighting the importance of contextual baselines, group-level validation, model interpretation, and cautious conclusions from observational results.

## Limitations and future improvements

- **Not pre-pitch:** `plate_x` and `plate_z` are pitch-location measurements at the plate and dominate importance; a genuinely pre-pitch model should use only information available before pitch release.
- **Binary target:** the classifier collapses numeric run-expectancy changes into positive versus non-positive and does not predict change magnitude or every possible definition of pitch success.
- **Temporal generalization:** game-level grouping prevents a game appearing in both train and test, but the holdout is randomized rather than chronological. A season-based evaluation would better measure future-season performance and drift.
- **Descriptive analyses:** handedness and pitch-sequence comparisons are observational, do not establish causality, and do not report inferential uncertainty. Sparse groups need cautious interpretation.
- **Reproducibility:** ingestion uses a fixed end date of December 4, 2026, data is fetched on demand, and dependency versions are not pinned. A dated data snapshot and versioned environment would improve reproducibility.
- **Further evaluation:** consider probability calibration, temporal and subgroup performance, uncertainty intervals, and a pre-pitch feature set; expand sequence features only when they are available at the intended prediction time.