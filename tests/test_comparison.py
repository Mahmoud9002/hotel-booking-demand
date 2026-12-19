"""Check that the published comparisons and the inference pipelines agree."""
import json
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.Classification import booking
from src.regression import booking as quote
from src.gui.models import DATA, OUT, ADR_PATH, CANCEL_PATH


class TestComparison(unittest.TestCase):
    def test_eligibility_and_selection(self):
        self.assertEqual(len(quote.FEATURES), 20)
        self.assertFalse(set(quote.FEATURES) & {"ADR", "IsCanceled", "AssignedRoomType",
                                                 "BookingChanges", "DaysInWaitingList",
                                                 "ReservationStatus", "ReservationStatusDate"})
        for name in ["regression", "linear_regression", "decision_tree"]:
            path = OUT / "regression"
            records = json.loads((path / f"{name}_results.json").read_text())
            grid = pd.read_csv(path / ("forest_search.csv" if name == "regression"
                                      else name + "_search.csv"))
            self.assertAlmostEqual(-grid.mean_test_score.max(), records["tuned"]["cv_rmse"])
            for row in records.values():
                self.assertGreater(row["train_seconds"], 0)
                self.assertAlmostEqual(row["test"]["RMSE"]**2, row["test"]["MSE"])
        path = OUT / "classification"
        dt = pd.read_csv(path / "decision_tree_metrics.csv")
        self.assertTrue((dt[["TN", "FP", "FN", "TP"]].sum(axis=1) == 11900).all())
        grid = pd.read_csv(path / "decision_tree_search.csv")
        self.assertEqual(len(grid), 30)
        self.assertAlmostEqual(grid.mean_test_roc_auc.max(), dt.CV_AUC.iloc[-1])
        self.assertEqual(len(pd.read_csv(path / "xgb_trials.csv")), 40)

    def test_full_data_clusters(self):
        for algorithm, candidates in [("kmeans", 36), ("gmm", 28)]:
            path = OUT / "clustering"
            results = pd.read_csv(path / f"{algorithm}_comparison.csv")
            self.assertEqual(len(results), 2)
            grid = pd.read_csv(path / f"{algorithm}_tuned_search_results.csv")
            self.assertEqual(len(grid), candidates)
            for i, variant in enumerate(["untuned", "tuned"]):
                profile = pd.read_csv(path / f"{algorithm}_{variant}_profiles.csv")
                self.assertEqual(profile.BookingCount.sum(), 79330)
                count = "n_clusters" if algorithm == "kmeans" else "n_components"
                self.assertEqual(len(profile), results[count].iloc[i])
                self.assertGreater(results.fit_seconds.iloc[i], 0)

    @unittest.skipUnless(ADR_PATH.exists() and CANCEL_PATH.exists(), "Run GUI preparation")
    def test_deployed_scores(self):
        _, x, _, y = quote.split()
        rate = joblib.load(ADR_PATH)
        report = json.loads((OUT / "regression/regression_results.json").read_text())
        rmse = np.sqrt(np.mean((rate.predict(x) - y)**2))
        self.assertAlmostEqual(rmse, report["tuned"]["test"]["RMSE"], places=5)
        _, _, test = booking.split(pd.read_csv(DATA))
        cancel = joblib.load(CANCEL_PATH)
        risk = cancel.predict_proba(test[booking.FEATURES])[:, 1]
        expected = json.loads((OUT / "classification/xgb_tuned_metrics.json").read_text())
        self.assertAlmostEqual(roc_auc_score(test.IsCanceled, risk), expected["roc_auc"], places=6)
