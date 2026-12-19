"""Regression checks for the published cancellation experiment and local pipelines."""
import ast
import hashlib
import json
import unittest
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from src.Classification import logistic_regression as lr


class TestLogistic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(lr.DATA)
        cls.train, cls.val, cls.test = lr.split(cls.data)
        cls.metrics = pd.read_csv(lr.OUT / "logistic_regression_metrics.csv")
        cls.grid = pd.read_csv(lr.OUT / "logistic_grid.csv")
        cls.meta = json.loads((lr.OUT / "logistic_experiment.json").read_text())

    def test_same_inputs_and_rows_as_xgboost(self):
        # Importing the team's training script would run an entire Optuna study.
        tree = ast.parse((lr.ROOT / "src/Classification/XGBoostClassification.py").read_text())
        fields = {node.targets[0].id: ast.literal_eval(node.value)
                  for node in tree.body if isinstance(node, ast.Assign)
                  and isinstance(node.targets[0], ast.Name)
                  and node.targets[0].id in {"DROP_COLS", "NUMERICAL", "CATEGORICAL"}}
        self.assertEqual(lr.NUMERICAL, fields["NUMERICAL"])
        self.assertEqual(lr.CATEGORICAL, fields["CATEGORICAL"])
        self.assertEqual(set(lr.FEATURES), set(self.data) - set(fields["DROP_COLS"]))
        self.assertFalse(set(lr.FEATURES) & {"ReservationStatus", "ReservationStatusDate",
                         "IsCanceled", "AssignedRoomType", "BookingChanges", "DaysInWaitingList"})
        self.assertEqual(self.meta["features"], lr.FEATURES)
        self.assertEqual(self.meta["source_sha256"], hashlib.sha256(lr.DATA.read_bytes()).hexdigest())
        y = self.data.IsCanceled
        train, rest = train_test_split(y, test_size=.3, stratify=y, random_state=42)
        val, test = train_test_split(rest, test_size=.5, stratify=rest, random_state=42)
        for part, expected in zip((self.train, self.val, self.test), (train, val, test)):
            pd.testing.assert_index_equal(part.index, expected.index)
        profiles = pd.util.hash_pandas_object(self.data[lr.FEATURES], index=False)
        seen = profiles.loc[test.index].isin(profiles.loc[train.index])
        self.assertEqual((~seen).sum(), self.meta["n_test_unseen"])

    def test_cv_selection(self):
        self.assertEqual(len(self.metrics), 6)
        self.assertEqual(len(self.grid), 24)
        folds = self.grid[[f"fold_{i}" for i in range(1, 6)]]
        self.assertTrue(np.isfinite(folds).all().all())
        np.testing.assert_allclose(folds.mean(axis=1), self.grid.cv_auc)
        np.testing.assert_allclose(folds.std(axis=1, ddof=0), self.grid["std"])
        for view in lr.VIEWS:
            subset = self.grid[self.grid.view == view]
            self.assertEqual(len(subset), 8)
            self.assertEqual(subset.selected.sum(), 1)
            winner = subset[subset.selected].iloc[0]
            self.assertAlmostEqual(winner.cv_auc, subset.cv_auc.max())
            tuned = self.metrics[self.metrics.model == view.lower() + "_tuned"].iloc[0]
            self.assertEqual((winner.C, winner.weight), (tuned.C, tuned.weight))
            self.assertAlmostEqual(winner.cv_auc, tuned.cv_auc)
        self.assertEqual(self.metrics[self.metrics.selected].model.tolist(), [self.meta["selected"]])
        self.assertEqual(self.metrics.loc[self.metrics.cv_auc.idxmax(), "model"], self.meta["selected"])

    def test_dimensions_and_metrics(self):
        ratios = self.meta["pca_ratios"]
        self.assertGreaterEqual(sum(ratios), .95)
        self.assertLess(sum(ratios[:-1]), .95)
        for row in self.metrics.itertuples():
            expected = {"PCA": len(ratios), "LDA": 1, "Original": row.input_dim}
            self.assertEqual(row.components, expected[row.view])
            self.assertAlmostEqual(row.gap_auc, row.train_auc - row.validation_roc_auc)
            tp, fp, fn, tn = row.test_tp, row.test_fp, row.test_fn, row.test_tn
            self.assertEqual(tp + fp + fn + tn, len(self.test))
            self.assertEqual(tp + fn, self.test.IsCanceled.sum())
            self.assertAlmostEqual(row.test_accuracy, (tp + tn) / len(self.test))
            self.assertAlmostEqual(row.test_precision, tp / (tp + fp))
            self.assertAlmostEqual(row.test_recall, tp / (tp + fn))
            self.assertAlmostEqual(row.test_f1, 2 * tp / (2 * tp + fn + fp))

    def test_pipeline_on_training_sample(self):
        frame = self.train.iloc[:1250]
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.simplefilter("once", RuntimeWarning)
            for view in lr.VIEWS:
                model = lr.pipeline(view).fit(frame[lr.FEATURES], frame.IsCanceled)
                self.assertEqual(model["scale"].n_samples_seen_, len(frame))
                lr.audit_projection(model, self.val[lr.FEATURES].iloc[:20])

    @unittest.skipUnless((lr.ART / "logistic_regression_pipeline.joblib").exists(),
                         "Run the Logistic Regression experiment to check local artifacts")
    def test_saved_pipelines(self):
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.simplefilter("once", RuntimeWarning)
            selected = joblib.load(lr.ART / "logistic_regression_pipeline.joblib")
            x = self.test[lr.FEATURES]
            for row in self.metrics.itertuples():
                model = joblib.load(lr.ART / (row.model + ".joblib"))
                self.assertLess(model["classifier"].n_iter_[0], model["classifier"].max_iter)
                for start in range(0, len(self.data), 2000):
                    lr.audit_projection(model, self.data.iloc[start:start+2000][lr.FEATURES])
                prob = model.predict_proba(x)[:, 1]
                for key, value in lr.measure(self.test.IsCanceled, prob).items():
                    self.assertAlmostEqual(value, getattr(row, "test_" + key))
                if row.selected:
                    np.testing.assert_allclose(selected.predict_proba(x)[:, 1], prob)
