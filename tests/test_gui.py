"""Run after python -m src.gui prepare. These tests never fit a model."""
import unittest
from unittest.mock import patch
from pathlib import Path
import calendar
import pandas as pd
import numpy as np
import joblib
from src.gui import web
from src.gui.models import DATA, ADR_PATH, CANCEL_PATH, prepare
from src.regression.RandomForrest import NUMERIC, CATEGORICAL


class TestHotel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_csv(DATA)

        cls.client = web.create_app().test_client()
        cls.options = {k: {v.strip():v for v in cls.raw[k].dropna().unique()} for k in web.CATEGORIES}

    def sample(self, i):
        r = self.raw.loc[i]
        d = {k: str(r[k]).strip() for k in list(web.LIMITS)+web.CATEGORIES}
        if pd.isna(r.Country):
            d['Country'] = 'Unknown'
        if pd.isna(r.Children):
            d['Children'] = '0'
        month = list(calendar.month_name).index(r.ArrivalDateMonth)
        d["arrival"] = f"{r.ArrivalDateYear}-{month:02d}-{r.ArrivalDateDayOfMonth:02d}"
        return d

    @unittest.skipUnless(ADR_PATH.exists() and CANCEL_PATH.exists(), "Prepare GUI pipelines first")
    def test_prepare_reuses_saved_pipelines(self):
        with patch("src.gui.models.pd.read_csv") as read_csv, patch("src.gui.models.joblib.dump") as dump:
            prepare()
            read_csv.assert_not_called()
            dump.assert_not_called()

    def test_views(self):
        for page in ["/", "/?row=23969", "/models", "/data", "/data?segment=Direct",
                     "/segments", "/figure/selection", "/figure/lr_matrix", "/figure/lr_roc", "/figure/roc", "/figure/matrix", "/figure/stability", "/figure/tree"]:
            with self.client.get(page) as response:
                self.assertEqual(response.status_code,200,page)
        self.assertIn(b"Logistic Regression", self.client.get("/models").data)
        self.assertEqual(self.client.get("/?row=999999").status_code,400)
        self.assertEqual(self.client.get("/figure/other").status_code,404)

    def test_cancellation_tree_results(self):
        page = self.client.get("/models").get_data(as_text=True)
        section = page.split('id="cancellation-tree"', 1)[1].split("</section>", 1)[0]
        rows = pd.read_csv(web.XGB / "decision_tree_metrics.csv")
        self.assertEqual(section.count("<tr>"), len(rows) + 1)
        self.assertIn("70/15/15", section)
        for _, row in rows.iterrows():
            self.assertIn(f"<td>{row.Model}</td><td>{row.Accuracy:.4f}</td>", section)
            self.assertIn(f"<td>{row['ROC-AUC']:.4f}</td>", section)

    def test_final_comparison_and_analysis(self):
        page = self.client.get("/models").get_data(as_text=True)
        for chart in ("eda", "tree_cm", "kmeans_tuned", "kmeans_untuned", "gmm_tuned", "gmm_untuned"):
            with self.client.get("/figure/" + chart) as response:
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.mimetype, "image/png")
        for family in ("kmeans", "gmm"):
            scores = pd.read_csv(web.OUT / "clustering" / (family + "_comparison.csv"))
            for value in scores.Silhouette:
                self.assertIn(f"{value:.4f}", page)
        for family in ("regression", "decision_tree", "linear_regression"):
            report = web.read(web.OUT / "regression" / (family + "_results.json"))
            self.assertIn(f"{report['tuned']['test']['RMSE']:.4f}", page)

    def test_selected_ward_model(self):
        page = self.client.get("/segments").get_data(as_text=True)
        models = self.client.get("/models").get_data(as_text=True)
        self.assertEqual(page.count('class="profile"'), 10)
        self.assertIn("338 bookings",page)
        self.assertIn("57682",page)
        self.assertIn("group 2 to group 8",page)
        self.assertIn("14 settings, 5 folds", models)
        self.assertIn("0.33909",models)
        self.assertIn("0.9773",models)
        self.assertNotIn("Eligible folds", models)
        for label in web.SEGMENTS:
            self.assertIn(label, page)

    def test_study_week_numbers(self):
        dates = self.raw.drop_duplicates(["ArrivalDateYear","ArrivalDateMonth","ArrivalDateDayOfMonth"])
        base = self.sample(44747)
        for i,week in dates.ArrivalDateWeekNumber.items():
            base["arrival"] = self.sample(i)["arrival"]
            self.assertEqual(web.fields(base,self.options)["ArrivalDateWeekNumber"], week)

    def test_invalid(self):
        for change in [dict(LeadTime=-1),dict(Adults=0),dict(Country='???'),
                       dict(ADR='NaN'),dict(Children=1.3),dict(arrival='2017-02-30'),
                       dict(BookingChanges=-1),dict(DaysInWaitingList=392),dict(CustomerType='invalid'),
                       dict(StaysInWeekNights=0,StaysInWeekendNights=0)]:
            response = self.client.post("/predict",data={**self.sample(44747),**change})
            self.assertEqual(response.status_code,400)

    def test_no_fabricated_fallback(self):
        with patch.object(web,"ADR_PATH",Path("missing.joblib")):
            client = web.create_app().test_client()
        self.assertEqual(client.post("/predict",data=self.sample(44747)).status_code,503)
        self.assertIn(b"Setup needed",client.get("/").data)

    @unittest.skipUnless(ADR_PATH.exists() and CANCEL_PATH.exists(), "Prepare GUI pipelines first")
    def test_live_predictions_match_original_records(self):
        rate, cancel = joblib.load(ADR_PATH), joblib.load(CANCEL_PATH)
        ids = [44747,23969,57682,865,1,4831,540]
        self.assertEqual(list(rate.feature_names_in_),NUMERIC + CATEGORICAL)
        expected = rate.predict(self.raw.loc[ids,rate.feature_names_in_])
        risks = cancel.predict_proba(self.raw.loc[ids,cancel.feature_names_in_])[:,1]
        actual = [self.client.post("/predict",data=self.sample(i)).get_json() for i in ids]
        np.testing.assert_allclose([v["rate"] for v in actual],expected,atol=.0051)
        np.testing.assert_allclose([v["risk"] for v in actual],risks,atol=1e-6)
        self.assertEqual([v["canceled"] for v in actual],list(risks>=.5))
        changed = self.client.post("/predict",data=dict(self.sample(44747), ADR=460)).get_json()
        self.assertEqual(actual[0]["rate"],changed["rate"])
        self.assertNotEqual(actual[0]["risk"],changed["risk"])

    def test_all_live_versions(self):
        """Compare form results to direct file inference on the original rows."""
        from src.gui.models import ART
        from src.regression.booking import FEATURES as quote
        from src.Classification.booking import FEATURES as confirm

        if not (ART / "agglomerative/tuned.joblib").is_file():
            self.skipTest("Train all three tasks to test the full set of live predictions")
        ids = [44747, 865, 23969, 57682, 33624, 24421, 55079]
        raw = self.raw.loc[ids].copy()
        results = []
        for i in ids:
            response = self.client.post("/predict", data=self.sample(i))
            self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
            results.append(response.get_json()["results"])
            self.assertEqual(len(results[-1]), 18)

        clean = raw.copy()
        for col in clean.select_dtypes(exclude="number"):
            clean[col] = clean[col].str.strip()
        for variant, stage in [("baseline", "untuned"), ("tuned", "tuned")]:
            for key, stem in [("linear","linear_regression"), ("tree_rate","decision_tree"),
                              ("forest","regression")]:
                direct = joblib.load(ART / "regression" / f"{stem}_{variant}.joblib")
                values = [r[f"{key}_{variant}"]["rate"] for r in results]
                np.testing.assert_allclose(values, direct.predict(raw[quote]), atol=.00501)
            for key, name in [("logistic", f"classification/original_{variant}"),
                              ("tree_risk", f"classification/decision_tree_{variant}"),
                              ("xgb", f"xgb_{stage}_pipeline")]:
                direct = joblib.load(ART / (name + ".joblib"))
                scores = direct.predict_proba(raw[confirm])[:,1]
                items = [r[f"{key}_{variant}"] for r in results]
                np.testing.assert_allclose([x["risk"] for x in items], scores, atol=1e-6)
                np.testing.assert_array_equal([x["canceled"] for x in items], scores >= .5)

            for key in ["kmeans", "gmm", "ward"]:
                if key == "ward":
                    pipe = joblib.load(ART / "agglomerative" / f"{stage}.joblib")
                    coords = pipe[:-1].transform(clean[pipe.feature_names_in_])
                    tree = pipe["cluster"]
                    # Verify the Ward cost independently of the project's attach helper.
                    costs = []
                    for j in range(tree.n_clusters):
                        members = tree.training_[tree.labels_ == j]
                        squared = np.sum((coords - members.mean(axis=0))**2, axis=1)
                        costs.append(squared * len(members)/(len(members)+1))
                    expected = np.argmin(costs, axis=0)
                    count = tree.n_clusters
                else:
                    bundle = joblib.load(ART / f"{key}_{stage}_pipeline.joblib")
                    prep = bundle["preprocessor"]
                    x = prep.transform(clean[prep.feature_names_in_])
                    if hasattr(x, "toarray"):
                        x = x.toarray()
                    z = bundle["pca"].transform(bundle["scaler"].transform(x))
                    expected = bundle["model"].predict(z)
                    count = bundle["n_clusters" if key == "kmeans" else "n_components"]
                items = [r[f"{key}_{variant}"] for r in results]
                np.testing.assert_array_equal([x["group"] for x in items], expected)
                self.assertTrue(all(x["count"] == count and x["description"] for x in items))
        self.assertEqual(results[1]["ward_tuned"]["description"], "Families with children")
        self.assertEqual(results[3]["ward_tuned"]["group"], 8)
        self.assertEqual(results[4]["ward_tuned"]["group"], 3)
        self.assertFalse(results[5]["logistic_baseline"]["canceled"])
        self.assertTrue(results[5]["logistic_tuned"]["canceled"])

    def test_clustering_history_does_not_leak(self):
        def run(**changes):
            return self.client.post("/predict",data=dict(self.sample(44747), **changes)).get_json()["results"]

        original = run()
        amended = run(CustomerType="Group", BookingChanges=3, DaysInWaitingList=14)
        quote = run(ADR=460)
        for key, item in original.items():
            if "group" not in item:
                self.assertEqual(item, amended[key], key)
            if "risk" not in item:
                self.assertEqual(item, quote[key], key)
