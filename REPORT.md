# CSE382 – Introduction to Machine Learning: End-to-End Project Report

**Project Title:** City Hotel Booking Demand (`H2`): Regression, Classification, and Unsupervised Clustering  
**Course:** CSE382 – Introduction to Machine Learning (Faculty of Engineering, Ain Shams University)  
**Instructor:** Dr. Alaa Hamdy  
**GitHub Repository:** [https://github.com/Mahmoud9002/hotel-booking-demand](https://github.com/Mahmoud9002/hotel-booking-demand.git)  
**Latest Verified Commit SHA:** `d637236`  
**Dataset:** Hotel Booking Demand — City Hotel (`H2.csv`, 79,330 bookings, 31 source variables)

---

## Team Members & Contributions

| Student Name | University ID | GitHub Username | Primary Contributions (Verified via Git History) |
| :--- | :--- | :--- | :--- |
| **Mahmoud Mohamed** | `24P0042` | `Mahmoud9002` | Repository setup, project structure, shared `PreProcessing.py` pipeline, `XGBoostClassification.py` (Optuna tuning, ROC/CM figures, leakage-aware split), repository merges |
| **Ali Emad Elnahrawy** | `24P0308` | `Alielnahrawy` | EDA/data preparation (`dataPreparation.py`), Regression models (`linear_regression.py`, `decision_tree.py` with GridSearchCV baseline & tuned) |
| **Omar Momen Ahmed** | `24P0036` | `crazycin` | Logistic Regression baseline (`classification.py`), Agglomerative Hierarchical Clustering module (`src/Clustering/agglomerative/`: nested GroupKFold tuning, dendrogram, stability & refinement analysis, `AGGLOMERATIVE.md`) |
| **Hosny Moustafa** | `24P0113` | `HosnyLashin` | Random Forest Regression (`src/regression/regression.py` with RandomizedSearchCV baseline & tuned, training time & CV evaluation) |
| **Kamal Fawzy** | `24P0165` | `okasha606` | Decision Tree Classification (`src/Classification/decision_tree.py` with baseline, PCA `0.95` variance comparison, and RandomizedSearchCV tuning) |
| **Philopatir Cherif** | `24P0083` | `philopatircherifwillam-13` | Clustering models (`kmean_untuned.py`, `kmeans_simple_untuned.py`, `gmm_untuned.py`, `gmm_tuned.py`, `gmm_comparison.py` with 10D PCA & saved artifacts) |

---

## 1. Project Overview & Objectives

This project builds a modular, end-to-end machine learning workflow on the **City Hotel (`H2.csv`)** dataset from António, Almeida, and Nunes (2019). Per the CSE382 specification, **only `H2.csv` is used** (79,330 bookings arriving between July 1, 2015 and August 31, 2017 across 31 source variables); Resort Hotel (`H1.csv`) records are strictly excluded and never merged.

The system addresses three core ML tasks alongside preprocessing, dimensionality reduction, hyperparameter optimization, model comparison, and leakage auditing:

1. **Task A — Regression (`ADR`):** Predict the Average Daily Rate (`ADR`) of a booking.
2. **Task B — Classification (`IsCanceled`):** Predict whether a booking will ultimately be canceled (`1`) or not (`0`).
3. **Task C — Unsupervised Clustering:** Discover natural customer and booking segments without supplying outcome labels (`IsCanceled`, `ADR`, `ReservationStatus`).

---

## 2. Data Understanding & Exploratory Data Analysis (`H2.csv`)

Exploratory inspection of `data/H2.csv` (`src/dataPreparation.py` and direct dataset profiling) confirms the following dataset characteristics using the **exact source variable labels** from Section 4 of the project specification:

| Dataset Property | Observed Value |
| :--- | :--- |
| **Dimensions** | `79,330` rows × `31` columns |
| **Exact Duplicate Rows** | `25,902` rows (retained in tabular modeling because identical group/corporate reservations represent distinct valid bookings, while handled via profile grouping in agglomerative validation) |
| **True `NaN` Missing Values** | `Children`: `4` missing; `Country`: `24` missing |
| **Encoded Pseudo-Null Strings (`"NULL"`)** | `Agent`: `8,131` `"NULL"` entries; `Company`: `75,641` `"NULL"` entries (~95.35% missing/unassigned) |
| **Zero-Guest Anomalies** | `167` rows where `Adults == 0`, `Children == 0`, and `Babies == 0` |
| **Target Balance (`IsCanceled`)** | Not Canceled (`0`): `46,228` (`58.27%`) · Canceled (`1`): `33,102` (`41.73%`) |
| **`ADR` Distribution (EUR)** | Min: `0.00`, Median: `99.90`, Mean: `105.30`, Std: `43.60`, Max: `5,400.00` (`1,208` rows with `ADR <= 0`; `2` extreme outliers with `ADR > 500`) |
| **`LeadTime` Distribution (Days)** | Min: `0`, Median: `74.0`, Mean: `109.74`, Max: `629` |

### Key Source Variable Groups (Original H2 Schema)
- **Targets:** `ADR` (numeric continuous, Task A), `IsCanceled` (binary `0`/`1`, Task B).
- **Temporal Arrival Fields:** `ArrivalDateYear`, `ArrivalDateMonth`, `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth`.
- **Stay & Party Composition:** `LeadTime`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Children`, `Babies`.
- **Channel, Product & Customer Profile:** `Meal`, `Country`, `MarketSegment`, `DistributionChannel`, `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, `ReservedRoomType`, `DepositType`, `Agent`, `Company`, `CustomerType`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests`.
- **Post-Booking / Outcome Fields:** `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, `ReservationStatus`, `ReservationStatusDate`.

---

## 3. Preprocessing Pipeline & Experimental Protocol

To ensure reproducibility (`random_state = 42`) and eliminate data leakage across transformations, all tasks share the modular preprocessing factory `make_preprocessor(numerical_columns, categorical_columns)` defined in `src/PreProcessing.py`:

```python
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", RobustScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(min_frequency=10, handle_unknown="ignore"))
])
```

- **Why `RobustScaler`?** `H2.csv` contains heavy right-skew and outliers (`ADR` up to `5400.0`, `LeadTime` up to `629`, `DaysInWaitingList`, `PreviousCancellations`). Centering/scaling by median and IQR prevents extreme values from distorting linear/distance calculations.
- **Why `OneHotEncoder(min_frequency=10, handle_unknown="ignore")`?** Controls dimensionality blowup on high-cardinality nominal columns (e.g., `Country`, `Agent`, `MarketSegment`) while cleanly handling unseen categories in validation/test folds.
- **Clustering Enhancement (`StandardScaler` + 10D `PCA`):** Because `RobustScaler` leaves zero-IQR sparse count columns (such as `Children`, `Babies`, `PreviousCancellations`, `DaysInWaitingList`) unscaled (`IQR = 0`), GMM (`gmm_untuned.py`, `gmm_tuned.py`) and Agglomerative Clustering (`src/Clustering/agglomerative/`) apply a secondary `StandardScaler` followed by `PCA(n_components=10, random_state=42)` so every feature contributes balanced variance to Euclidean/Gaussian geometry.
- **Supervised Splitting Protocol:** All supervised pipelines encapsulate `make_preprocessor` inside a scikit-learn `Pipeline` fitted **only on training folds**. Regression scripts use an `80/20` train/test split with 3-fold CV on training data; `XGBoostClassification.py` uses a stratified `70/15/15` train/validation/test split (`stratify=y`) with 5-fold `StratifiedKFold` CV (`random_state=42`).

---

## 4. Dedicated Leakage Audit (Section 16 Requirement)

Avoiding direct and indirect target leakage requires explicitly defining the **prediction point** in the hotel booking lifecycle and checking every feature against that boundary.

### 4.1 Task A — `ADR` Regression Leakage Audit
- **Assumed Prediction Point:** **At booking creation / pre-arrival pricing quote**, when the hotel quotes or forecasts the Average Daily Rate from booking characteristics.
- **Direct Target Leakage Excluded:** `ADR` is the target; `ReservationStatus`, `ReservationStatusDate`, and `IsCanceled` are strictly dropped in `linear_regression.py` and `decision_tree.py` (and excluded from `NUMERIC + CATEGORICAL` in `regression.py`) because final cancellation/checkout status occurs *after* stay pricing and leaks cancellation-related zero-`ADR` anomalies.
- **Indirect / Post-Booking Leakage Excluded:**
  - `AssignedRoomType`: Dropped in all three regression scripts because room upgrades/reassignments happen at check-in, *after* `ADR` was set, and `AssignedRoomType != ReservedRoomType` leaks operational pricing/availability states.
  - `BookingChanges`, `DaysInWaitingList`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests`: Excluded in `regression.py` (`RandomForestRegressor`) so the deployed RF model strictly uses pre-confirmation attributes (`LeadTime`, arrival calendar, stay duration, party size, guest history, `Meal`, `Country`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `DepositType`, `Agent`).
  - *Audit Note across Team Scripts:* `linear_regression.py` and `decision_tree.py` retain `BookingChanges`, `DaysInWaitingList`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests`, and `CustomerType` via `DROP_COLUMNS`. If strictly modeling at initial reservation entry, `BookingChanges` and `DaysInWaitingList` carry mild post-booking temporal risk; `regression.py` takes the stricter pre-booking feature subset. Also, `Hotel` is constant across `H2.csv` ("City Hotel") and adds zero signal, so it is safely dropped.

### 4.2 Task B — `IsCanceled` Classification Leakage Audit
- **Assumed Prediction Point:** **At booking confirmation** (estimating cancellation probability before arrival so overbooking/revenue teams can intervene).
- **Direct Outcome Leakage Excluded:**
  - `ReservationStatus` (`Canceled`, `Check-Out`, `No-Show`) and `ReservationStatusDate`: **Deterministic 100% leakage** — `ReservationStatus == "Canceled"` (and `"No-Show"` subsets) directly encodes `IsCanceled`. Dropped across all classification scripts (`classification.py`, `decision_tree.py`, `XGBoostClassification.py`).
- **Indirect Post-Booking Leakage Excluded (`XGBoostClassification.py`):**
  - `AssignedRoomType`: Assigned near or at check-in; canceled bookings rarely receive reassignments, creating strong artificial correlation (`AssignedRoomType` vs. `ReservedRoomType` mismatch almost exclusively signals non-canceled arrivals). Dropped in `XGBoostClassification.py`. *(Note: `classification.py` and `decision_tree.py` still keep `AssignedRoomType` — noted as a refinement item to align all classifiers to `XGBoostClassification.py`'s stricter list.)*
  - `BookingChanges` & `DaysInWaitingList`: Mutate over the booking lifecycle before check-in/cancellation; explicitly dropped in `XGBoostClassification.py` to prevent mid-lifecycle leakage.
  - `ADR`: Kept in `XGBoostClassification.py` as the quoted rate at booking time (though `ADR == 0` complimentary bookings have distinct cancellation rates); excluded in `classification.py` and `decision_tree.py`.
  - `Agent` & `Company`: `Company` (`95.35%` `"NULL"`) and `Agent` are kept in `XGBoostClassification.py` with frequency thresholding (`min_frequency=10`) so travel-agency cancellation patterns are captured without memorizing rare IDs.

### 4.3 Task C — Unsupervised Clustering Leakage Audit
- **Objective:** Discover natural customer/booking segments purely from observable booking attributes without supplying supervised targets or post-stay outcomes.
- **Excluded Variables (`DROP_COLUMNS` in `kmean_untuned.py`, `gmm_untuned.py`, `gmm_tuned.py`, and `agglomerative/`):**
  - `IsCanceled`, `ReservationStatus`, `ReservationStatusDate` — outcome labels/statuses excluded so clusters never group directly on cancellation outcomes (note: `IsCanceled` and `ADR` are inspected **only post-hoc** in `*_profiles.csv` to interpret discovered segments, never fed to fit).
  - `ADR` — excluded from clustering inputs (in `kmean_untuned.py`, `gmm_*.py`, and `agglomerative/`) so segments reflect booking behavior rather than supervised target price.
  - `AssignedRoomType` — excluded to prevent post-arrival room-assignment leakage.
  - `ArrivalDateYear`, `Hotel`, `Country`, `Agent`, `Company` — dropped so clustering discovers generalizable behavioral segments rather than splitting on specific calendar years or high-cardinality agency/country IDs.
  - *Audit Note:* `kmeans_simple_untuned.py` was an initial raw-feature baseline that included `ADR`; the primary clustering suite (`kmean_untuned.py`, `gmm_untuned.py`, `gmm_tuned.py`, `agglomerative/`) strictly excludes `ADR`. Furthermore, **hyperparameter selection in clustering uses exclusively unsupervised criteria** (Silhouette Score and Davies–Bouldin Index), never `IsCanceled` or `ADR`.

### 4.4 Pipeline, PCA, & Test-Set Isolation
- **No Preprocessing Leakage:** `SimpleImputer`, `RobustScaler`, `OneHotEncoder`, `StandardScaler`, and `PCA` are fitted inside `Pipeline` on **training folds only** during cross-validation (`cross_val_score`, `GridSearchCV`, `RandomizedSearchCV`, Optuna CV) and inside each outer/inner fold of `GroupKFold` in agglomerative clustering.
- **Test-Set Discipline:** Hyperparameter search (`GridSearchCV`, `RandomizedSearchCV`, Optuna 40 trials) optimizes strictly on cross-validation folds of the training split; the held-out test set is evaluated once per final model.

---

## 5. Task A — Regression (`ADR` Prediction)

Three distinct regression model families were evaluated on `H2.csv` (`80/20` train/test split, `random_state=42`), each in both **baseline (untuned)** and **tuned** configurations.

| Model | Configuration | Tuning Method & Search Space | Best Hyperparameters | CV RMSE (Train) | Test MAE | Test MSE | Test RMSE | Test R² |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression** | Baseline | Default `LinearRegression()` | `fit_intercept=True` | `31.3104` | `17.9555` | `628.7285` | `25.0745` | `0.5927` |
| **Linear Regression** | Tuned | 3-fold `GridSearchCV` (`fit_intercept: [True, False]`) | `fit_intercept=True` | `31.3104` | `17.9555` | `628.7285` | `25.0745` | `0.5927` |
| **Decision Tree** | Baseline | Default `DecisionTreeRegressor(random_state=42)` | Unbounded depth | — | `9.7336` | `478.3718` | `21.8717` | `0.6901` |
| **Decision Tree** | Tuned | 3-fold `GridSearchCV` (`max_depth: [None, 10, 20]`, `min_samples_leaf: [1, 5]`) | `max_depth=20`, `min_samples_leaf=1` | `28.8985` | `10.9693` | `444.7062` | `21.0881` | `0.7119` |
| **Random Forest** | Baseline | `RandomForestRegressor(n_estimators=100, random_state=42)` (`1.50s` fit) | `max_depth=None`, `max_features=1.0` | `—` *(Train R² `0.9827`)* | **`5.5017`** | `147.5205` | `12.1458` | `0.8940` |
| **Random Forest** | **Tuned** | 3-fold `RandomizedSearchCV` (`20` iters, `21.98s`; `n_estimators`, `max_depth`, `min_samples_split/leaf`, `max_features`) | `n_estimators=100`, `max_depth=20`, `max_features=0.5`, `min_samples_split=2`, `min_samples_leaf=1` | **`12.6279`** *(Train R² `0.9710`)* | `6.0063` | **`146.7944`** | **`12.1159`** | **`0.8945`** |

### Regression Findings & Final Model Selection
- **Linear Regression** captures only linear additive seasonality/room effects (`R² = 0.5927`, `RMSE = 25.07 EUR`) because `fit_intercept=True` is already the default, so tuning yielded identical performance.
- **Decision Tree** captures non-linear interactions (`Meal × MarketSegment × ArrivalDateWeekNumber`), lifting `R²` from `0.5927` to `0.6901` (baseline) and `0.7119` (`max_depth=20` tuned, reducing MSE from `478.37` to `444.71`).
- **Selected Model — Tuned Random Forest Regressor (`regression.py`):** Achieves the lowest test **RMSE (`12.12 EUR`)**, lowest **MSE (`146.79`)**, and highest **R² (`0.8945`)** on the strict pre-booking feature subset. Notice also how capping `max_depth=20` and `max_features=0.5` reduced overfitting gap (`Train R²` dropped from `0.9827` to `0.9710`) while improving held-out test `R²` (`0.8940` → `0.8945`).

---

## 6. Task B — Classification (`IsCanceled` Prediction)

Three classification model families were implemented across `src/Classification/`: **Logistic Regression**, **Decision Tree Classifier**, and **XGBoost Classifier**.

| Model | Configuration | Evaluation Split / Tuning | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** (`classification.py`) | Baseline | `80/20` holdout (`LogisticRegression(max_iter=1000)`) | `0.8083` | `0.8471` | `0.6576` | `0.7404` | — | — |
| **Logistic Regression** (`classification_metrics.csv`) | Baseline (CV + Val) | 5-fold CV mean (`Acc 0.7663`, `F1 0.6954`, `ROC-AUC 0.8553`) + Val | `0.7874` | `0.7826` | `0.6705` | `0.7222` | `0.8736` | `0.8459` |
| **Decision Tree** (`decision_tree.py`) | Baseline, PCA (`0.95`), & Tuned | 5-fold `RandomizedSearchCV` (30 iters, scoring=`f1`) | *Pending run* | *Pending run* | *Pending run* | *Pending run* | *Pending run* | *Pending run* |
| **XGBoost** (`XGBoostClassification.py`) | Baseline (Untuned) | `70/15/15` split; 5-fold Stratified CV ROC-AUC: `0.9397 ± 0.0018` | `0.8650` | `0.8679` | `0.7980` | `0.8315` | `0.9420` | `0.9309` |
| **XGBoost** (`XGBoostClassification.py`) | **Optuna Tuned** | 40 TPE trials, 5-fold Stratified CV ROC-AUC: **`0.9497`** | **`0.8803`** | **`0.8803`** | **`0.8252`** | **`0.8519`** | **`0.9535`** | **`0.9447`** |

### Optuna Hyperparameter Search Space & Best Configuration (`XGBoostClassification.py`)
- **Search Space (40 TPE trials, `seed=42`, maximizing 5-fold Stratified CV ROC-AUC):**  
  `n_estimators` (`200–800`), `max_depth` (`3–10`), `learning_rate` (`1e-3–0.3`, log), `subsample` (`0.6–1.0`), `colsample_bytree` (`0.6–1.0`), `min_child_weight` (`1–10`), `gamma` (`0.0–0.5`), `reg_alpha` (`0.0–1.0`), `reg_lambda` (`1.0–3.0`).
- **Best Configuration Found:**  
  `n_estimators=600`, `max_depth=9`, `learning_rate=0.0846`, `subsample=0.9432`, `colsample_bytree=0.6033`, `min_child_weight=1`, `gamma=0.0352`, `reg_alpha=0.7338`, `reg_lambda=2.2049`.
- **Test Confusion Matrices (`n = 11,900`):**
  - **Untuned XGBoost:** `TN=6,331`, `FP=603`, `FN=1,003`, `TP=3,963`
  - **Tuned XGBoost:** `TN=6,377`, `FP=557`, `FN=868`, `TP=4,098` (cut both false positives by 46 and false negatives by 135)

| Untuned XGBoost Confusion Matrix | Tuned XGBoost Confusion Matrix | Tuned XGBoost ROC Curve |
| :---: | :---: | :---: |
| ![XGBoost Untuned CM](outputs/classification/xgb_untuned_confusion_matrix.png) | ![XGBoost Tuned CM](outputs/classification/xgb_tuned_confusion_matrix.png) | ![XGBoost Tuned ROC](outputs/classification/xgb_tuned_roc_curve.png) |

### Classification Findings & Final Model Selection
- **Selected Model — Optuna-Tuned XGBoost (`XGBoostClassification.py`):** Improves test accuracy from `86.50%` → `88.03%`, F1-score from `0.8315` → `0.8519`, and ROC-AUC from `0.9420` → `0.9535` while strictly excluding post-booking leakage columns (`AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, `ReservationStatus`, `ReservationStatusDate`).
- *(Transparency Note: `src/Classification/decision_tree.py` implements Decision Tree baseline, PCA `0.95` variance, and 5-fold `RandomizedSearchCV` tuning, and `LogisticRegression` currently only has baseline metrics; running `decision_tree.py` and adding a tuned Logistic Regression run will complete the full baseline-vs-tuned classification table before final Milestone 2 lock.)*

---

## 7. Dimensionality Reduction (PCA & LDA)

- **PCA in Unsupervised Clustering:**
  - `gmm_untuned.py` and `gmm_tuned.py` apply `StandardScaler` + `PCA(n_components=10, random_state=42)` across the 79,330 H2 bookings after `make_preprocessor(...)`, retaining **`39.61%`** of standardized variance in 10 orthogonal components. This eliminates zero-IQR scaling distortion and stabilizes GMM covariance estimation.
  - `src/Clustering/agglomerative/` applies the exact same 10-component PCA sequence on the 6,000-row sample (`43.01%` standardized variance across 54 encoded features), plus a 2D PCA visualization projection (`14.51%` variance) for dendrogram/scatter inspection.
- **PCA in Supervised Learning:**
  - `src/Classification/decision_tree.py` compares `DecisionTreeClassifier` **without PCA** (`use_pca=False`) vs. **with PCA** (`use_pca=True`, retaining `95%` variance via `PCA(n_components=0.95, random_state=42)`).
- **Remaining Scope (Section 9 Completion):** Adding **LDA** (`LinearDiscriminantAnalysis`) as a supervised classifier/transformer for `IsCanceled` and comparing `Original vs. PCA vs. LDA` features on at least two supervised models will close out Section 9 of the specification.

---

## 8. Task C — Unsupervised Clustering

Three clustering algorithm families were implemented and evaluated using **unsupervised internal metrics** (Silhouette Score, Davies–Bouldin Index, Calinski–Harabasz Score, and BIC/AIC for GMM):

### 8.1 Cross-Algorithm Summary

| Algorithm | Variant | Feature Representation | Selected Parameters | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–Harabasz ↑ |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **K-Means** (`kmeans_simple_untuned.py`) | Simple Untuned | `make_preprocessor` (raw, includes `ADR`) | `k=4` (fixed) | `0.9267`* | `0.3302`* | `339,957.90`* |
| **K-Means** (`kmean_untuned.py` / `clustering_metrics.csv`) | Baseline Sweep | `make_preprocessor` (no `ADR`, 10k sample) | `k=2..6` (`k=5` max Sil; `k=4` best DB) | `0.1222` | `1.7948` (`k=4`) | `6,885.28` (`k=4`) |
| **GMM** (`gmm_untuned.py`) | Untuned + 10D PCA | `StandardScaler + PCA(10)` (`39.61%` var) | `n_components=4`, `full` cov | `0.1855` | `1.9857` | `9,905.67` |
| **GMM** (`gmm_tuned.py`) | **Tuned + 10D PCA** | `StandardScaler + PCA(10)` (`39.61%` var) | `n_components=8`, `tied` cov | **`0.3177`** | **`0.9387`** | **`18,266.21`** |
| **Agglomerative** (`agglomerative/`) | Untuned (6k sample) | `StandardScaler + PCA(10)` (`43.01%` var) | `k=2`, `ward` linkage | `0.3307` | `1.8205` | `975.14` |
| **Agglomerative** (`agglomerative/`) | **Tuned (6k sample)** | `StandardScaler + PCA(10)` (`43.01%` var) | `k=7`, `ward` linkage (5-fold GroupKFold) | `0.2971` (`0.3101` refined) | `1.2112` (`1.1425` refined) | `1,272.82` |

*\*Note on `kmeans_simple_untuned.py`: Its `0.9267` Silhouette score is an artifact of unscaled zero-IQR outliers—Cluster 0 absorbs `76,443` bookings (`96.4%`) while isolating `75` extreme long-lead (`443` days) bookings into Cluster 3. Applying `StandardScaler + PCA(10)` in GMM and Agglomerative resolves this collapse.*

### 8.2 Gaussian Mixture Model (`gmm_untuned.py` vs. `gmm_tuned.py`)
Both models operate on the **exact same 10D PCA space** across all `79,330` bookings (`gmm_comparison.py`):

- **Tuning Search Space:** `n_components` ∈ `{2, 3, 4, 5, 6, 7, 8}` × `covariance_type` ∈ `{full, tied, diag, spherical}` (28 candidates evaluated on a 10,000-row random sample, `reg_covar=1e-5`), refitted with `n_init=5` on all 79,330 bookings.
- **Comparison Result:** Tuning (`n_components=8`, `covariance_type="tied"`) raised Silhouette by **+71%** (`0.1855` → `0.3177`), cut Davies–Bouldin by **−53%** (`1.9857` → `0.9387`), and raised Calinski–Harabasz by **+84%** (`9,905.67` → `18,266.21`). Meanwhile, the untuned 4-component `full`-covariance model achieved lower BIC (`1,594,377.42` vs. `2,131,946.71`) because each cluster gets its own covariance matrix.
- **Discovered GMM Segments (`gmm_tuned_profiles.csv`, post-hoc interpretation):**
  - **Cluster 1 (`29,820` bookings, `37.6%`):** Core leisure/couple stays (`ADR = 115.38`, `2.01` adults, `0.82` requests, `34%` canceled).
  - **Cluster 7 (`12,369` bookings, `15.6%`):** Long-lead non-refundable / zero-request cancellations (`LeadTime = 222.16` days, `0.00` special requests, **`100%` canceled**).
  - **Cluster 5 (`1,936` bookings, `2.4%`):** Premium high-rate segment (`ADR = 183.67`, `0.80` requests, `41%` canceled).
  - **Cluster 2 (`6,753` bookings, `8.5%`):** Low-cancellation short-lead guests (`LeadTime = 49.36` days, **`18%` canceled**).
  - **Cluster 3 (`3,369` bookings, `4.2%`):** Solo / short-stay business-like bookings (`1.22` adults, `1.49` weeknights, `28.04` days lead, `22%` canceled).

| K-Means Elbow & Silhouette | GMM Tuning Curves | GMM Untuned vs. Tuned Comparison |
| :---: | :---: | :---: |
| ![Elbow & Silhouette](outputs/clustering/elbow_and_silhouette.png) | ![GMM Tuning](outputs/clustering/gmm_tuned_silhouette.png) | ![GMM Comparison](outputs/clustering/gmm_comparison.png) |

### 8.3 Agglomerative Hierarchical Clustering (`src/Clustering/agglomerative/`)
- **Justified Sampling Strategy:** A condensed pairwise distance matrix for all 79,330 bookings would require ~25.2 GB of RAM. Using a stratified/profile-grouped sample of `6,000` bookings (`144 MB`, preserving `17.50%` group bookings vs. `17.62%` in H2) enables exact Ward hierarchical clustering and dendrogram inspection (`AGGLOMERATIVE.md`).
- **Nested Tuning (`3` outer folds × `5`-fold `GroupKFold`):** Searched 4 linkages (`ward`, `complete`, `average`, `single`) × `k ∈ [2..8]` with a predeclared minimum/maximum cluster-size screen (`1%–90%`) to prevent outlier-isolating solutions. **Ward with `k=7`** won every outer fold and the final search (`mean_silhouette = 0.3146`, validation `DBI = 1.1481`, new-tree repeatability `ARI = 0.7812` vs. `0.2725` for default Ward `k=2`).
- **7 Discovered Agglomerative Segments (`outputs/agglomerative/profiles.csv`):**
  - **Group 0 (`317`, `5.3%`):** Short-lead corporate (`7` days lead, `1` night, `73%` Corporate, `36%` repeat guests).
  - **Group 1 (`1,870`, `31.2%`):** Mainstream Online TA + Bed & Breakfast (`62` days lead, `96%` Online TA).
  - **Group 2 (`1,349`, `22.5%`):** Offline TA / Tour Operator parties (`98` days lead, `78%` Transient-Party, `98%` No Deposit).
  - **Group 3 (`522`, `8.7%`):** Direct bookings (`17.5` days lead, `95%` Direct).
  - **Group 4 (`950`, `15.8%`):** Long-lead non-refundable groups (`181.5` days lead, `100%` Non Refund, `62%` Groups).
  - **Group 5 (`827`, `13.8%`):** Online TA self-catering (`50` days lead, `93%` Online TA, `84%` SC meal).
  - **Group 6 (`165`, `2.8%`):** Family Online TA (`88%` with children/babies, `70%` room `F`).

| Agglomerative Dendrogram & 2D PCA | Agglomerative Fold & Stability Comparison |
| :---: | :---: |
| ![Dendrogram & PCA](outputs/agglomerative/dendrogram_pca.png) | ![Agglomerative Comparison](outputs/agglomerative/comparison.png) |

---

## 9. Reproducibility, Artifacts & Remaining Completion Checklist

### Environment Setup
```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```
*(Ensure `data/H2.csv` is placed in `data/`; trained `.joblib` files in `artifacts/` are excluded from submission ZIPs per Section 17 and regenerated locally using the commands below.)*

### Exact Reproduction Commands (from Repository Root)
```powershell
# Regression (Task A)
.\.venv\Scripts\python.exe src/regression/linear_regression.py
.\.venv\Scripts\python.exe src/regression/decision_tree.py
.\.venv\Scripts\python.exe src/regression/regression.py

# Classification (Task B)
.\.venv\Scripts\python.exe src/Classification/classification.py
.\.venv\Scripts\python.exe src/Classification/decision_tree.py
.\.venv\Scripts\python.exe src/Classification/XGBoostClassification.py

# Clustering (Task C)
.\.venv\Scripts\python.exe src/Clustering/gmm_untuned.py
.\.venv\Scripts\python.exe src/Clustering/gmm_tuned.py
.\.venv\Scripts\python.exe src/Clustering/gmm_comparison.py
.\.venv\Scripts\python.exe -m src.Clustering.agglomerative train
.\.venv\Scripts\python.exe -m src.Clustering.agglomerative refine
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_agglomerative.py -v
```

### Local Saved Artifacts Inventory (`artifacts/`)
- Currently generated locally: `artifacts/gmm_untuned_pipeline.joblib`, `artifacts/gmm_tuned_pipeline.joblib`.
- Generated by running the regression, classification, and agglomerative training scripts above: `linear_regression_baseline.joblib`, `linear_regression_tuned.joblib`, `decision_tree_baseline.joblib`, `decision_tree_tuned.joblib`, `artifacts/regression/` Random Forest pipelines, `classification_pipeline.joblib`, `xgb_untuned_pipeline.joblib`, `xgb_tuned_pipeline.joblib`, `decision_tree_pca.joblib`, and `artifacts/agglomerative/`.

### Open Milestone 2 Checklist (Before Final Live Demo)
To satisfy 100% of Section 19 & Section 20 grading rubrics prior to the live discussion:

1. **End-to-End Application (`main.py`):** Implement the runnable CLI or Streamlit/GUI application loading saved `.joblib` artifacts for live `ADR` regression, `IsCanceled` classification, dataset summary, model comparisons, and clustering inspection (`main.py` is currently a placeholder).
2. **Complete `Decision Tree` & `Logistic Regression` Comparisons:** Run `src/Classification/decision_tree.py` to generate `outputs/decision_tree_metrics.csv`, add a tuned `LogisticRegression` experiment (and align `AssignedRoomType` exclusion across all classifiers).
3. **Complete PCA & LDA Experiments (Section 9):** Add `LinearDiscriminantAnalysis` (LDA) and evaluate `Original vs. PCA vs. LDA` on at least one classifier, plus `with vs. without PCA` on a second supervised model.
4. **Tuned K-Means:** Add a tuned K-Means script using `StandardScaler + PCA(10)` alongside `kmean_untuned.py` for an apples-to-apples baseline-vs-tuned comparison across all 3 clustering algorithms.

---

## 10. References

- Nuno António, Ana de Almeida, and Luís Nunes. **"Hotel booking demand datasets."** *Data in Brief*, Volume 22, 2019, pp. 41–49.  
  Original article: https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/  
  Direct `H2.csv` mirror: https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv
