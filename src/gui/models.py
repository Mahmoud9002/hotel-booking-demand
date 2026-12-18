"""Use the team's fitted pipelines and the two committed tuning reports."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/H2.csv"
OUT = ROOT / "outputs"
ART = ROOT / "artifacts"
XGB = OUT / "classification"
RF_REPORT = OUT / "regression/regression_results.json"
ADR_PATH = ART / "regression/regression_tuned.joblib"
CANCEL_PATH = ART / "xgb_tuned_pipeline.joblib"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def prepare():
    """Rebuild missing artifacts only. Reuse the published settings without retuning."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline
    from src.PreProcessing import make_preprocessor
    from src.regression import regression as rf
    from xgboost import XGBClassifier

    ADR_PATH.parent.mkdir(exist_ok=True, parents=True)
    if not ADR_PATH.exists():
        print("Rebuilding the team's saved Random Forest configuration", flush=True)
        data = pd.read_csv(DATA)
        train, _ = train_test_split(data, test_size=.2, random_state=rf.SEED)
        params = read(RF_REPORT)["tuned"]["best_params"]
        model = rf.build_pipeline(RandomForestRegressor(random_state=rf.SEED, n_jobs=-1))
        model.set_params(**params).fit(train[rf.NUMERIC + rf.CATEGORICAL], train[rf.TARGET])
        joblib.dump(model, ADR_PATH, compress=3)
    if not CANCEL_PATH.exists():
        print("Rebuilding the team's saved XGBoost configuration", flush=True)
        # The original script runs 40 Optuna trials on import. Mirror its input
        # ordering here so preparing a demo never reopens the hyperparameter search.
        num = ["LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
               "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
               "PreviousCancellations", "PreviousBookingsNotCanceled", "ADR",
               "RequiredCarParkingSpaces", "TotalOfSpecialRequests"]
        cat = ["ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
               "IsRepeatedGuest", "ReservedRoomType", "DepositType", "Agent", "Company"]
        df = pd.read_csv(DATA)
        train, _ = train_test_split(df, test_size=.30, stratify=df.IsCanceled, random_state=42)
        clf = XGBClassifier(tree_method="hist", eval_metric="logloss", random_state=42,
                            n_jobs=-1, **read(XGB / "xgb_tuning_meta.json")["best_params"])
        model = Pipeline([("preprocessor", make_preprocessor(num, cat)), ("classifier", clf)])
        model.fit(train[num+cat], train.IsCanceled)
        joblib.dump(model, CANCEL_PATH, compress=3)
    print("Saved pipelines are ready. Run python -m src.gui")
