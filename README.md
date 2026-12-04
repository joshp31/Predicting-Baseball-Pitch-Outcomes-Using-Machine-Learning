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

The classification split is made by **game**, not by pitch: `GroupShuffleSplit` holds out 20% of games with `random_state=42` and asserts that no `game_pk` is shared between train and test. The saved split contains **2,521,830 training pitches** and **631,667 test pitches**.

Classifier comparisons and hyperparameter tuning use five-fold `GroupKFold` cross-validation grouped by `game_pk` on the training partition. The threshold-tuning script generates out-of-fold training probabilities and searches thresholds from 0.30 to 0.70 in increments of 0.01. The held-out test data is not used to select the threshold. The final model is fitted on the full training split and evaluated on the held-out test split.

**Primary metric:** F1 for positive class `pitch_outcome = 1`, used to compare classifiers and select the LightGBM threshold. **Secondary metrics:** accuracy, precision, recall, and ROC-AUC. ROC-AUC is calculated from predicted probabilities; comparison accuracy, precision, recall, and F1 use the estimator's default classification threshold. The final test classification metrics use the tuned threshold of 0.46.

## Classifier comparison

The values below are means from the saved 5-fold training cross-validation reports in `results/ml_classification_model/`; they are not held-out test results.

| Classifier | Accuracy | Precision | Recall | F1 (primary) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.562107 | 0.476365 | 0.538992 | 0.505746 | 0.577652 |
| Elastic Net Logistic Regression | 0.562274 | 0.476530 | 0.538905 | 0.505801 | 0.577654 |
| Random Forest | 0.800462 | 0.778289 | 0.727074 | 0.751809 | 0.852020 |
| Gradient Boosting | 0.786440 | 0.786492 | 0.667417 | 0.722064 | 0.837618 |
| Histogram Gradient Boosting | 0.801948 | 0.785251 | 0.720598 | 0.751534 | 0.854357 |
| XGBoost | 0.801194 | 0.789750 | 0.710997 | 0.748305 | 0.853871 |
| LightGBM (initial comparison) | 0.804515 | 0.769260 | 0.756663 | **0.762909** | 0.863778 |
| Multi-Layer Perceptron (MLP) | **0.809608** | 0.819010 | 0.696132 | 0.752367 | **0.866863** |
| Linear SVC | 0.562126 | 0.476360 | 0.538372 | 0.505467 | 0.577746 |

The initial LightGBM configuration had the highest F1 in this comparison; the MLP had the highest accuracy and ROC-AUC. The LightGBM row is the initial 200-tree model, not the later tuned configuration.

## Selected LightGBM model and test results

The LightGBM tuning script evaluates 12 fixed configurations with grouped cross-validation and ranks them by mean F1. Configuration 12 was selected (saved mean CV F1 **0.763282**). Its tuned hyperparameters are:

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

The threshold search selected **0.46** using out-of-fold training predictions. Its OOF F1 was **0.764077**, compared with **0.763282** at threshold 0.50.

The tuning and threshold scripts write their results to reports. The final training script currently specifies the selected hyperparameters and threshold as constants; it does not parse those reports. The values in that script match the selected configuration and threshold reported here.

The final held-out test metrics, verified against `results/final_model/lightgbm_final_test_results.txt`, are:

| Test metric | Result |
|---|---:|
| Accuracy | 0.800792 |
| Precision | 0.752747 |
| Recall | 0.775016 |
| **F1 (primary)** | **0.763719** |
| ROC-AUC | 0.863345 |

Confusion matrix (rows are actual classes, columns are predicted classes):

|  | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 302,472 | 66,798 |
| Actual 1 | 59,035 | 203,362 |

The final script saves the fitted preprocessing/model pipeline and threshold to `results/final_model/lightgbm_final_model.pkl`, and writes the evaluation report to `results/final_model/lightgbm_final_test_results.txt`.

## Feature importance

The three feature-importance scripts use the saved final LightGBM model. Categorical variables are one-hot encoded; the built-in importance and SHAP summaries aggregate encoded values back to original features.

| Method | Evaluation setup | Leading results |
|---|---|---|
| LightGBM built-in gain and split | Full fitted model; gain is the primary ranking | `plate_x`: 41.66% of total gain; `plate_z`: 38.57%; then `pfx_x` and `pfx_z` |
| Permutation importance | 50,000 sampled test rows; 5 repeats; F1 at threshold 0.46 | `plate_x`: mean F1 decrease 0.180430; `plate_z`: 0.179688; then `pfx_x` and `pfx_z` |
| SHAP (`TreeExplainer`) | 5,000 sampled test rows; class 1 | `plate_x`: mean absolute SHAP 1.038894; `plate_z`: 1.017946; then `pfx_x` and `pfx_z` |

Pitch location dominates all three rankings. Built-in gain reports 80.23% combined for `plate_x` and `plate_z` (41.66% + 38.57%). This is a key reason the model must not be interpreted as a purely pre-pitch predictor. These importance measures describe model associations, not causal effects. SHAP positive values push toward class 1 and negative values toward class 0.

The scripts write text reports and PNG visualizations to `results/feature_importance_final_model/`.

## Run-expectancy analyses: Models 1–5

The names Model 1–5 refer to five **descriptive analyses**, not five trained classification or regression estimators. Their gold-data scripts calculate contextual run-expectancy fields; the corresponding `src/model_N/analysis.py` scripts summarize mean, median, standard deviation, and count, compare straight and opposite handedness, and save plots and CSV reports. For Models 2–5, results use `delta_run_exp_over_expected` (observed change minus the average for the same balls-strikes, outs, and base-occupancy state in the filtered analysis data). Model 1 compares against the opposite handedness group within the same game state.

All reported mean differences below are **straight minus opposite**. Positive adjusted change means run expectancy increased more (or decreased less) on average relative to the stated baseline; it is not evidence that handedness or pitch choice caused the outcome.

### Model 1 — handedness by game state

Model 1 compares handedness matchups across balls-strikes counts, outs, and the occupancy of each base. The analysis value, `delta_run_exp_above_average_situation_minus_group`, compares each pitch with the opposite-handedness matchup in the same game state.

| Matchup | Pitches | Mean adjusted `delta_run_exp` |
|---|---:|---:|
| Straight | 1,924,803 | -0.003435 |
| Opposite | 2,345,583 | +0.003493 |

The overall straight-minus-opposite difference is **-0.006928**. These means aggregate over all game states; the saved CSV contains the group summary and difference.

### Model 2 — handedness by pitch category

Model 2 adds three broad pitch categories: Fastball, Breaking, and Offspeed. The table shows sample counts by matchup and each category's adjusted mean.

| Pitch category | Straight n | Straight mean | Opposite n | Opposite mean | Difference |
|---|---:|---:|---:|---:|---:|
| Fastball | 1,097,271 | -0.002289 | 1,289,237 | +0.002075 | -0.004364 |
| Breaking | 692,479 | -0.002224 | 606,373 | +0.001179 | -0.003403 |
| Offspeed | 131,112 | +0.002744 | 446,260 | +0.000678 | +0.002066 |

The direction of the matchup difference is not uniform across categories: straight-minus-opposite is negative for fastballs and breaking pitches, and positive for offspeed pitches.

### Model 3 — handedness by individual pitch type

Model 3 replaces broad categories with the individual pitch names present in the filtered data. The saved results include 13 pitch types:

| Pitch type | Total n | Straight mean | Opposite mean | Difference |
|---|---:|---:|---:|---:|
| 4-Seam Fastball | 1,388,848 | -0.000752 | +0.001825 | -0.002576 |
| Changeup | 462,685 | +0.003000 | +0.001140 | +0.001861 |
| Curveball | 286,968 | +0.003024 | +0.001409 | +0.001615 |
| Cutter | 328,226 | -0.003604 | +0.001972 | -0.005576 |
| Eephus | 3,779 | +0.050701 | +0.048281 | +0.002420 |
| Knuckle Curve | 84,611 | +0.000951 | +0.000451 | +0.000500 |
| Knuckleball | 1,825 | +0.034179 | +0.014880 | +0.019299 |
| Screwball | 235 | +0.015415 | +0.017107 | -0.001692 |
| Sinker | 669,434 | -0.004076 | +0.002872 | -0.006948 |
| Slider | 646,668 | -0.003099 | +0.000525 | -0.003624 |
| Slurve | 19,672 | -0.003690 | +0.001174 | -0.004864 |
| Splitter | 109,083 | -0.001484 | -0.002916 | +0.001432 |
| Sweeper | 260,698 | -0.003823 | +0.002918 | -0.006741 |

The result varies substantially by pitch type. Rare pitch means, especially Screwball, Eephus, and Knuckleball, have much smaller support than common pitches and should be treated cautiously.

### Model 4 — handedness by current and previous pitch category

Model 4 compares the sequence of the **previous pitch category → current pitch category**, using Fastball, Breaking, and Offspeed. The following table reports the mean adjusted run-expectancy change and sample count for each matchup and sequence.

| Previous → current category | Total n | Straight mean | Opposite mean | Difference |
|---|---:|---:|---:|---:|
| Fastball → Fastball | 1,025,197 | -0.004825 | -0.000255 | -0.004570 |
| Breaking → Fastball | 482,994 | +0.000538 | +0.005925 | -0.005387 |
| Offspeed → Fastball | 213,978 | +0.005782 | +0.006381 | -0.000599 |
| Fastball → Breaking | 502,678 | +0.000135 | +0.004695 | -0.004561 |
| Breaking → Breaking | 385,779 | -0.006155 | -0.003128 | -0.003027 |
| Offspeed → Breaking | 72,991 | -0.003263 | +0.000491 | -0.003754 |
| Fastball → Offspeed | 245,504 | +0.005540 | +0.003883 | +0.001657 |
| Breaking → Offspeed | 105,760 | +0.000258 | -0.001146 | +0.001405 |
| Offspeed → Offspeed | 131,582 | -0.001929 | -0.004359 | +0.002430 |

The handedness difference depends on the sequence: it is negative for six of the nine category transitions and positive for the three sequences ending in Offspeed after Fastball, Breaking, or Offspeed categories, respectively (see table for exact values).

### Model 5 — handedness by current and previous pitch type

Model 5 expands the sequence analysis from broad categories to individual pitch types. It saves summary statistics and straight-minus-opposite differences for every observed current/previous pitch pair. Its charts include sequences with at least 1,000 pitches across both matchups.

| Previous → current pitch | Total n | Straight mean | Opposite mean | Difference |
|---|---:|---:|---:|---:|
| 4-Seam Fastball → 4-Seam Fastball | 465,066 | -0.004274 | -0.002186 | -0.002089 |
| Sinker → Sinker | 186,222 | -0.006243 | +0.001753 | -0.007996 |
| Slider → Slider | 177,457 | -0.006141 | -0.005831 | -0.000310 |
| 4-Seam Fastball → Slider | 162,853 | -0.000668 | +0.004055 | -0.004723 |
| Slider → 4-Seam Fastball | 153,839 | +0.003183 | +0.006531 | -0.003348 |
| 4-Seam Fastball → Changeup | 121,748 | +0.008109 | +0.004359 | +0.003750 |
| Changeup → 4-Seam Fastball | 113,165 | +0.008310 | +0.005592 | +0.002718 |
| Changeup → Changeup | 99,605 | -0.004453 | -0.003493 | -0.000960 |

Among sequences with at least 10,000 pitches, the largest absolute handedness mean difference in the saved report is for **Cutter → Slider**: straight mean -0.004982, opposite mean +0.006490, difference **-0.011472** (14,365 pitches). This is still a descriptive subgroup result, not a causal or significance-tested finding.

Taken together, Models 1–5 show that adjusted group averages differ by matchup, category, pitch type, and sequence; there is no single uniform handedness effect across all breakdowns. All values are averages over observed data and do not control for every relevant factor. The corresponding saved CSVs and plots are under `results/model_1/analysis/` through `results/model_5/analysis/`.

## Pitch clustering

The MiniBatch K-Means, Gaussian Mixture Model (GMM), and DBSCAN scripts cluster the physical measurements in the clustering gold dataset: release speed, release spin rate, pitcher-adjusted horizontal movement, vertical movement, and sine/cosine-transformed spin axis. Numeric features are standardized. MiniBatch K-Means uses the full cleaned dataset; GMM uses a reproducible sample of 100,000 pitches; DBSCAN uses a reproducible sample of 50,000.

K-Means and GMM each test three clusters and 13 clusters (the observed pitch-name count). DBSCAN runs two experiments varying `eps` (0.8 and 1.0), each with `min_samples=10`; the number of clusters is determined by DBSCAN. Silhouette measures geometric cluster separation. ARI and NMI compare cluster assignments with known pitch categories and names; they measure agreement, not predictive accuracy.

| Algorithm / experiment | Sample | Clusters | Silhouette | Category ARI / NMI | Pitch-name ARI / NMI | Noise |
|---|---:|---:|---:|---:|---:|---:|
| MiniBatch K-Means, k=3 | Full cleaned data | 3 | 0.3550 | 0.6982 / 0.6250 | 0.3577 / 0.4696 | — |
| MiniBatch K-Means, pitch-name count | Full cleaned data | 13 | 0.2300 | 0.1750 / 0.4180 | 0.2721 / 0.4999 | — |
| GMM, k=3 | 100,000 | 3 | 0.2676 | 0.5529 / 0.4677 | 0.3069 / 0.3715 | — |
| GMM, pitch-name count | 100,000 | 13 | 0.1499 | 0.1652 / 0.3846 | 0.2364 / 0.4378 | — |
| DBSCAN, eps=0.8 | 50,000 | 2 | 0.6573 | 0.0055 / 0.0054 | 0.0024 / 0.0099 | 0.48% |
| DBSCAN, eps=1.0 | 50,000 | 2 | 0.6218 | 0.0037 / 0.0046 | 0.0016 / 0.0101 | 0.25% |

MiniBatch K-Means with three clusters has the strongest agreement with the broad pitch categories among these experiments (ARI 0.6982, NMI 0.6250). Increasing the cluster count to 13 does not improve category agreement. DBSCAN reports the highest silhouette scores but near-zero ARI/NMI agreement with the known categories and pitch names. This illustrates that geometrically separated clusters need not correspond to baseball pitch labels. Results and generated cluster plots are in `results/clustering/{kmeans,gmm,dbscan}/`.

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

### Run the end-to-end classification pipeline

The pipeline script runs the steps in dependency order: ingestion, bronze-to-silver cleanup, classification gold transformation, game-level train/test split, LightGBM hyperparameter tuning, threshold tuning, and final LightGBM fit/test evaluation.

```powershell
python src\pipelines\final_model_pipeline.py
```

This pipeline downloads fresh data, so it needs internet access and can take substantial time and memory. It stops on the first failed step. It does **not** run the optional model comparisons, run-expectancy analyses, clustering experiments, or feature-importance scripts.

### Run optional analyses

The end-to-end classification pipeline does not build the separate run-expectancy or clustering gold datasets. If `data/silver/statcast_data.csv` is already available, create the relevant gold datasets first:

```powershell
python src\data_engineering\silver_to_gold_model_1.py
python src\data_engineering\silver_to_gold_model_2.py
python src\data_engineering\silver_to_gold_model_3.py
python src\data_engineering\silver_to_gold_model_4.py
python src\data_engineering\silver_to_gold_model_5.py
python src\data_engineering\silver_to_gold_clustering.py
```

If the silver dataset is not present, run ingestion and `bronze_to_silver.py` first. The five run-expectancy analysis scripts then read their corresponding `data/gold/model_N_statcast_data.csv`:

```powershell
python src\model_1\analysis.py
python src\model_2\analysis.py
python src\model_3\analysis.py
python src\model_4\analysis.py
python src\model_5\analysis.py
```

Clustering scripts require `data/gold/clustering_statcast_data.csv`:

```powershell
python src\clustering\kmeans.py
python src\clustering\gmm.py
python src\clustering\dbscan.py
```

To run an individual classifier comparison, use its script under `src/ml_classification_model/` (for example `python src\ml_classification_model\logistic_regression.py`). These scripts require the classification train/test split produced by the pipeline's preprocessing stages. `src/hyperparameter_tuning/hyperparameter_tuning_nn.py` is a separate neural-network tuning experiment.

After running the final-model pipeline, the feature-importance scripts can be run separately:

```powershell
python src\feature_importance_final_model\light_gbm_builtin_importance.py
python src\feature_importance_final_model\light_gbm_permutation_importance.py
python src\feature_importance_final_model\light_gbm_shap_importance.py
```

All scripts should be run from the repository root because their input and output paths are relative to it.

## Conclusion and overall takeaways

This project built an end-to-end Statcast workflow that cleans pitch-level data, calculates contextual run-expectancy adjustments, compares handedness and pitch sequences, clusters pitch characteristics, and predicts the sign of change in run expectancy. The descriptive analyses show that adjusted run-expectancy differences vary by pitch category, pitch type, handedness matchup, and sequence, but these observational averages do not establish causal effects.

For classification, LightGBM was selected as the final model after grouped cross-validation and threshold tuning. It achieved **0.800792 accuracy**, **0.752747 precision**, **0.775016 recall**, **0.763719 F1**, and **0.863345 ROC-AUC** on the held-out test set with a 0.46 decision threshold. Pitch location was the dominant predictive signal: `plate_x` and `plate_z` ranked first and second in built-in gain, permutation importance, and SHAP results. As a result, the model should not be treated as a pre-pitch predictor because it uses pitch-location and other post-release measurements.

The clustering experiments showed that the broad Fastball/Breaking/Offspeed structure is recoverable by K-Means and GMM, particularly with three clusters, but that increasing the cluster count or applying DBSCAN did not clearly reproduce the full set of known pitch names. Overall, the project demonstrates useful predictive and descriptive patterns in MLB pitch data while highlighting the importance of contextual baselines, group-level validation, model interpretation, and cautious conclusions from observational results.

## Limitations and future improvements

- **Not pre-pitch:** `plate_x` and `plate_z` are pitch-location measurements at the plate and dominate importance; a genuinely pre-pitch model should use only information available before pitch release.
- **Binary target:** the classifier collapses numeric run-expectancy changes into positive versus non-positive and does not predict change magnitude or every possible definition of pitch success.
- **Temporal generalization:** game-level grouping prevents a game appearing in both train and test, but the holdout is randomized rather than chronological. A season-based evaluation would better measure future-season performance and drift.
- **Descriptive analyses:** handedness and pitch-sequence comparisons are observational, do not establish causality, and do not report inferential uncertainty. Sparse groups need cautious interpretation.
- **Reproducibility:** ingestion uses a fixed end date of December 4, 2026, data is fetched on demand, and dependency versions are not pinned. A dated data snapshot and versioned environment would improve reproducibility.
- **Further evaluation:** consider probability calibration, temporal and subgroup performance, uncertainty intervals, and a pre-pitch feature set; expand sequence features only when they are available at the intended prediction time.