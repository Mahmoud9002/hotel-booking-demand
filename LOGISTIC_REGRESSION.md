# Predicting cancellations at booking confirmation

## Reproduce the experiment

Use Python 3.12 from the repository root in an activated virtual environment.

```bash
python -m pip install -r requirements.txt
python -m src.Classification.logistic_regression
python -m unittest discover -s tests -p 'test_logistic_regression.py' -v
```

Training writes six fitted pipelines under `artifacts/classification/` plus the selected pipeline `logistic_regression_pipeline.joblib`. Keep these local for the discussion. The Models page reads the [results](outputs/classification/logistic_regression_metrics.csv) directly. See the [GUI guide](GUI.md) for the live demo.

## Inputs and leakage audit

The prediction target is eventual cancellation, with class 1 meaning canceled. We assume the hotel knows the following 24 inputs when the booking is confirmed.

| Information available | Source columns | Reason for inclusion |
| --- | --- | --- |
| Planned dates | LeadTime, ArrivalDateYear, ArrivalDateMonth, ArrivalDateWeekNumber, ArrivalDateDayOfMonth | Time until arrival and season affect the opportunity to change plans. |
| Stay and party | StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies | The requested itinerary and number of guests describe the booking. |
| Offer | Meal, ReservedRoomType, DepositType, ADR | The chosen product, commitment and quoted rate describe the terms accepted. |
| Booking origin | Country, MarketSegment, DistributionChannel, Agent, Company | The available sales channel and customer context may explain differences in cancellations. |
| History | IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled | Only stays and cancellations already recorded at confirmation are eligible. |
| Current requests | RequiredCarParkingSpaces, TotalOfSpecialRequests | Requests already made may signal guest commitment. |

Exclude IsCanceled from inputs. ReservationStatus and ReservationStatusDate reveal the outcome or its timing. AssignedRoomType, BookingChanges and DaysInWaitingList may reflect later events. Omit CustomerType to match the team's classifier. H2 has no version history to verify that every stored field matches its confirmation value. In particular, a final billed ADR or requests added later would leak information. Live use requires the actual quoted rate, deposit terms and requests known at that time.

## How the comparison works

- Use all 79,330 H2 bookings and match the XGBoost stratified split with seed 42. Training has 55,531 bookings, validation 11,899 and test 11,900. These rows have also been used in earlier team experiments. The scores are a comparison on shared data, without an independent new cohort.
- Fit the team's `make_preprocessor` inside each training fold. It uses numeric medians, RobustScaler, categorical modes and one-hot encoding with rare levels grouped below ten observations. Apply StandardScaler without centering to equalize feature scales for regularization and PCA while keeping the original representation sparse.
- Compare all 313 encoded columns, PCA retaining at least 95% of variance, and supervised LDA. PCA reduced the fit to 267 dimensions with 95.17% variance retained. The threshold limits information loss while allowing compression. LDA uses the labels inside each training fold to find one discriminating direction for the two classes.
- Use the same five shuffled stratified training folds for each representation. The baseline uses L2 Logistic Regression with C = 1 and no class weighting. GridSearchCV tries C in {0.01, 0.1, 1, 10} with either no weighting or balanced weights. Larger C means weaker regularization. The 3,000 iteration cap allows convergence. The grid includes the baseline, giving 24 settings and 120 fold fits.
- Select the highest mean training-fold ROC-AUC for each representation, then select the overall winner by the same criterion. Ties use the first candidate. ROC-AUC measures ranking across thresholds. Validation is a separate check. All choices are fixed before the test comparison. Apply the same 0.50 cutoff throughout.

## Results

| Representation | Variant | C | Weight | CV AUC ± SD | Validation AUC | Test AUC | Accuracy | Precision | Recall | F1 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Baseline | 1 | None | .9002 ± .0036 | .8992 | .9025 | .8202 | .8281 | .7181 | .7692 |
| Original | Tuned | 10 | Balanced | .9007 ± .0035 | .8995 | .9029 | .8172 | .7792 | .7843 | .7817 |
| PCA | Baseline | 1 | None | .8952 ± .0042 | .8934 | .8966 | .8119 | .8255 | .6965 | .7556 |
| PCA | Tuned | 10 | Balanced | .8963 ± .0039 | .8946 | .8977 | .8089 | .7714 | .7704 | .7709 |
| LDA | Baseline | 1 | None | .8952 ± .0036 | .8937 | .8973 | .8148 | .8113 | .7247 | .7656 |
| LDA | Tuned | .01 | None | .8952 ± .0036 | .8937 | .8973 | .8143 | .8116 | .7227 | .7646 |

**The selected Logistic Regression uses the original features.** The CV gain of .00047 over baseline is small beside the fold standard deviation of .00349. At the fixed threshold it catches 3,895 of 4,966 cancellations, 329 more than baseline. False alarms increase from 740 to 1,104. Recall and F1 improve while accuracy and precision fall. LDA preserves nearly the same ranking under different regularization strengths because it has just one direction. The [team XGBoost comparison](outputs/classification/xgb_comparison.csv) reports a higher CV ROC-AUC of .9497. XGBoost remains the GUI classifier.

**Generalization needs care.** The selected model scores .9039 training and .8995 validation ROC-AUC, a gap of .0044. Of 11,900 test bookings, 4,665 have all 24 raw inputs identical to at least one training row. Among the other 7,235, ROC-AUC falls to .8165. This descriptive subset has a different mix of bookings. The difference cannot be attributed entirely to overfitting. A future assessment could hold out entire profiles or a later booking period across all classifiers.

The [grid](outputs/classification/logistic_grid.csv) contains every fold score. The [metrics](outputs/classification/logistic_regression_metrics.csv) include average precision, confusion counts, fit time and search time in seconds. The [metadata](outputs/classification/logistic_experiment.json) record the source checksum, variance ratios and runtime warnings. On the development Mac, matrix multiplication generated warnings. All six models converged. The local artifact test checks the projections and probabilities independently using direct sums on every row, then reproduces the reported test metrics.

![Test confusion matrices](outputs/classification/logistic_confusion.png)

![Test ROC curves](outputs/classification/logistic_roc.png)
