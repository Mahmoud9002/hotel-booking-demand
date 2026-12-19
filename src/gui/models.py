"""Use the team's fitted pipelines and the two committed tuning reports."""
from pathlib import Path
import json
import joblib
import pandas as pd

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


def prepare(refresh=False):
    """Rebuild missing artifacts or explicitly refresh both. Reuse the published settings without retuning."""
    from sklearn.ensemble import RandomForestRegressor
    from src.regression import RandomForrest as rf
    from src.Classification.XGBoostClassification import make_pipeline

    ADR_PATH.parent.mkdir(exist_ok=True, parents=True)
    if refresh or not ADR_PATH.exists():
        print("Rebuilding the team's saved Random Forest configuration", flush=True)
        x, _, y, _ = rf.split()
        params = read(RF_REPORT)["tuned"]["best_params"]
        model = rf.build_pipeline(RandomForestRegressor(random_state=rf.SEED, n_jobs=-1))
        model.set_params(**params).fit(x, y)
        joblib.dump(model, ADR_PATH, compress=3)
    if refresh or not CANCEL_PATH.exists():
        print("Rebuilding the team's saved XGBoost configuration", flush=True)
        from src.Classification.booking import FEATURES, split
        train, _, _ = split(pd.read_csv(DATA))
        model = make_pipeline(**read(XGB / "xgb_tuning_meta.json")["best_params"])
        model.fit(train[FEATURES], train.IsCanceled)
        joblib.dump(model, CANCEL_PATH, compress=3)
    if not check_settings(joblib.load(ADR_PATH), joblib.load(CANCEL_PATH)):
        raise SystemExit("Saved settings have changed. Run python -m src.gui refresh.")
    print("Saved pipelines are ready. Run python -m src.gui")


def check_settings(rate, cancel):
    """Fail clearly if a teammate has local artifacts from a previous experiment."""
    from src.regression.booking import FEATURES as quote_fields
    from src.Classification.booking import FEATURES as confirmation_fields

    params = read(RF_REPORT)["tuned"]["best_params"]
    classifier_params = read(XGB / "xgb_tuning_meta.json")["best_params"]
    return (list(rate.feature_names_in_) == quote_fields
            and list(cancel.feature_names_in_) == confirmation_fields
            and all(rate.get_params().get(k) == v for k, v in params.items())
            and all(cancel["classifier"].get_params().get(k) == v
                    for k, v in classifier_params.items()))
