"""Run after python -m src.gui prepare. These tests never fit a model."""
import unittest
from unittest.mock import patch
from pathlib import Path
import calendar
import pandas as pd
import numpy as np
import joblib
from src.gui import web
from src.gui.models import DATA, ADR_PATH, CANCEL_PATH
from src.regression.regression import NUMERIC, CATEGORICAL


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

    def test_views(self):
        for page in ["/", "/?row=23969", "/models", "/data", "/data?segment=Direct",
                     "/segments", "/figure/selection", "/figure/lr_matrix", "/figure/lr_roc", "/figure/roc", "/figure/matrix", "/figure/stability", "/figure/tree"]:
            with self.client.get(page) as response:
                self.assertEqual(response.status_code,200,page)
        self.assertIn(b"Logistic Regression", self.client.get("/models").data)
        self.assertEqual(self.client.get("/?row=999999").status_code,400)
        self.assertEqual(self.client.get("/figure/other").status_code,404)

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
