# City Hotel booking demand

This CSE382 project predicts nightly ADR and cancellation risk and groups historical bookings. It uses the 79,330 City Hotel records in [data/H2.csv](data/H2.csv). [Repository and contribution history](https://github.com/Mahmoud9002/hotel-booking-demand) · [Final report](REPORT.pdf) · [Editable report](REPORT.docx)

Model code and results commit SHA `a09ea0b8e2269c7bc6b5b52e5a7520cc108db109`. In an exported archive the submission commit SHA is `$Format:%H$`. In a checkout, run `git rev-parse HEAD` for the exact revision.

## Run the live application

Use Python 3.12 from the repository root. On macOS or Linux run the following commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-gui.txt
python -m src.main prepare
python -m src.main check
python -m src.main serve
```

On Windows PowerShell, replace the first two lines with `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. Open [City Hotel](http://127.0.0.1:5082/). Try booking 44747, save the forecast, and edit the lead time. The application loads the two fitted pipelines at startup. Editing an input triggers inference. The first preparation fits missing files using published settings. Run `python -m src.main refresh` to rebuild both after changing versions. Stop the server with Ctrl+C before replacing models.

## Reproduce the experiments

Run each command below for the corresponding task, or run `python -m src.main all` once for all four tasks followed by the GUI checks. Full training includes 60 forest cross-validation fits, 150 classification tree search fits, 40 five-fold Optuna trials and the clustering searches. It writes new local artifacts and replaces the experiment outputs.

```bash
python -m src.main eda
python -m src.main regression
python -m src.main classification
python -m src.main clustering
python -m src.main test
```

Tests check the saved prediction scores against the published holdouts. The optional Logistic Regression artifact check runs after classification training. Use `python -m src.main test` on macOS so the bundled OpenMP runtime is located before XGBoost loads. If unavailable, install libomp. The command list and module names for individual models are in [src/main.py](src/main.py).

```bash
python -m src.Clustering.agglomerative tutorial
python -m src.Clustering.agglomerative trace --row 57682
python -m src.Clustering.agglomerative grid
```

## Results and model selection

| Task | Training protocol | Finding |
|---|---|---|
| ADR | Shared 20 pre-quote fields, 80/20 split, three-fold RMSE | Tuned forest had the lowest CV RMSE at 22.7322. Test RMSE was 14.0733 versus 13.9339 for its baseline. |
| Cancellation | Shared 24 confirmation fields, stratified 70/15/15, five-fold ROC-AUC | Tuned XGBoost reached 0.9491 CV AUC and 0.9531 test AUC. |
| K-Means and GMM | Shared standardized ten-component PCA, all H2 rows | Tuned K-Means selected nine groups and GMM eight. Each produced a two-booking group. |
| Ward | 6,000 bookings, grouped folds, one reassignment | All three outer searches selected ten groups. Validation silhouette was 0.3346 and subsample ARI 0.9773. |

The shared [preprocessor](src/PreProcessing.py) runs inside supervised training folds. The report documents exclusions, repeated-profile overlap, original/PCA/LDA comparisons and the limits of retrospective clustering. Results are historical estimates. The H2 rows have been examined in previous development runs. The 1% K-Means rule belongs to the team's tuning sample only. Ward uses no size filter. The tutorial's 2.5 example does not control either model.

See the [GUI instructions](GUI.md), [Ward analysis](AGGLOMERATIVE.md), and [Logistic Regression analysis](LOGISTIC_REGRESSION.md). Current tables and plots are under [EDA](outputs/eda), [regression](outputs/regression), [classification](outputs/classification), [K-Means and GMM](outputs/clustering) and [Ward](outputs/agglomerative). Earlier results in outputs/phase1 do not supply live model comparisons. Numerical libraries and hardware can affect timing and small floating-point differences. Some macOS builds emit matrix multiplication warnings during PCA or LDA. The projection tests check numerical agreement and finite outputs.

## Submission

Keep the trained files locally for discussion. Export the committed revision with the following command. Git expands the revision in this README and excludes local models, virtual environments and IDE settings. The ZIP includes source, reports, dependencies, figures, test data and the H2 dataset.

```bash
git archive --format=zip --prefix=hotel-booking-demand/ -o ../CSE382-Hotel-Booking.zip HEAD
```

## Team

| Contributor | GitHub | Primary work |
|---|---|---|
| Mahmoud Mohamed | Mahmoud9002 | Shared preprocessing, XGBoost and integration |
| Omar Momen | crazycin | Logistic Regression, PCA/LDA, Ward clustering and the live application |
| Ali El Nahrawy | Alielnahrawy | EDA, linear and tree regression |
| Philopatir Cherif | philopatircherifwillam-13 | K-Means and GMM |
| Kamal Fawzy | okasha606 | Decision Tree classification |
| Hosny Lashin | HosnyLashin | Random Forest regression |

Data from António, Almeida and Nunes (2019), [Hotel booking demand datasets](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/). The included file is the [H2 mirror specified in the project](https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv).
