# City Hotel booking forecasts

This Flask GUI runs on the local machine. The Forecast page calculates both a nightly ADR estimate and the probability that a booking will be canceled. The three other pages expose H2 data analysis, model comparisons, tuning, and agglomerative clustering results. It reads the existing team reports and uses saved pipelines at inference time.

## Setup

Start in the root of the hotel-booking-demand repository with the matching data and output files from the same checkout. Python 3.12 is the tested version.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-gui.txt
python -m src.gui prepare
python -m src.gui check
python -m src.gui
```

Open [City Hotel](http://127.0.0.1:5082). Keep the Terminal window open during the demo. Press Control-C to stop. For a different port use `python -m src.gui --port 5090`. After setup, Mac users can double-click **City Hotel.command** in the project root. The launcher checks .venv, then ../venv, then Python on PATH. On macOS the module looks for the OpenMP runtime bundled with scikit-learn. If XGBoost reports a missing libomp.dylib, install libomp with Homebrew.

The prepare command fits missing pipelines. Use `python -m src.main refresh` to replace both fitted models after a version change. It reuses the committed best settings and the team's training split definitions, without running a new hyperparameter search. Preparation preserves existing artifacts and checks their settings. Use only trusted local artifacts. Trained files remain under artifacts and must stay out of the submission ZIP. After replacing an artifact, restart the local server. The GUI does not retrain on page loads or edits.

## Live discussion

1. Open Forecast. Booking 44747 is a real five-night stay loaded from H2. Only input fields enter the predictors.
2. Click **Save for comparison**. Change **Booked ahead** from 5 to 185. The page automatically sends the edited form after 220 ms of inactivity. No submit click or page refresh is required. The result panel reports the request time separately from that typing delay. A newer edit supersedes an older request.
3. Compare the rate and risk changes. The expected direction and magnitude depend on the saved pipelines. Outputs can vary across library versions. These are model estimates. Editing one field does not establish a causal effect.
4. Edit the quoted rate. The real quote is an input to the cancellation classifier only. The ADR estimate is independent of that field. To illustrate both classes, switch to H2 booking 23969. The classifier uses a 50% probability cutoff. Reset restores the selected example.
5. Dataset filters by market segment and opens an H2 source row using its zero-based index. Results use the historical H2 arrival range, July 2015 through August 2017. Correct any zero-guest or zero-night record before requesting a forecast.
6. Models shows the published baseline and tuned results, selected settings, confusion matrix, ROC curve and 14 Ward cluster counts. The [Logistic Regression comparison](LOGISTIC_REGRESSION.md) covers original, PCA and LDA features. Segments shows the ten final Ward profiles after one reassignment, an example booking that changed groups, and the dendrogram before reassignment alongside the final PCA view. See [the clustering guide](AGGLOMERATIVE.md) to reproduce the search.

## Model boundaries

- The classification models share 24 booking fields and a stratified 70/15/15 split. The Decision Tree table reads all three variants from `outputs/classification/decision_tree_metrics.csv`. Its PCA retains 45 components. The selected XGBoost pipeline uses the quoted rate and the team’s Optuna settings.
- All three ADR regressors use the same 20 pre-quote inputs and an 80/20 split. The Random Forest selected by three-fold CV is stored in `artifacts/regression/regression_tuned.joblib`. The baseline had slightly lower test error. The interface reports both scores.
- The tuned classifier loads from `artifacts/xgb_tuned_pipeline.joblib`. Its threshold is 0.50. The GUI preserves H2 category padding and calculates the study week from the arrival date. Unknown or stale settings require a rebuild and restart.
- Models also shows the K-Means and GMM results and plots from `outputs/clustering`. Their group labels are local to each fit. Open Dataset to inspect skew and outlier counts for the full dataset.
- The interface accepts the trained H2 input ranges, with explicit week and weekend night counts. It checks the form values, but cannot verify that every combination is realistic. Unavailable artifacts produce setup instructions instead of simulated predictions.
- The checks in `python -m src.gui check` cover all views, invalid inputs, missing pipelines, study dates, and predictions compared directly with the original rows for seven examples. The app is intended for a local classroom demonstration.

For standalone unittest discovery on macOS, the application launcher's automatic OpenMP setup does not run. If the scikit-learn wheel contains libomp, use the following equivalent Terminal command from your activated environment.

```bash
export DYLD_FALLBACK_LIBRARY_PATH="$(python -c 'import pathlib, sklearn; print(pathlib.Path(sklearn.__file__).parent / ".dylibs")'):${DYLD_FALLBACK_LIBRARY_PATH:-/usr/local/lib:/usr/lib}"
python -m unittest discover -s tests -v
```
