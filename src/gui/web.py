"""Local, read-only web interface for H2 results and booking predictions."""
import calendar
from datetime import date

import joblib
import pandas as pd
from flask import Flask, abort, jsonify, render_template, request, send_file

from .live import TASKS, load_models, predict_booking
from .models import DATA, OUT, XGB, RF_REPORT, ADR_PATH, CANCEL_PATH, check_settings, read

AGG = OUT / "agglomerative"
CATEGORIES = ["Meal", "Country", "MarketSegment", "DistributionChannel", "ReservedRoomType",
              "DepositType", "Agent", "Company", "CustomerType"]
LIMITS = dict(LeadTime=629, StaysInWeekendNights=16, StaysInWeekNights=41, Adults=4,
              Children=3, Babies=10, IsRepeatedGuest=1, PreviousCancellations=21,
              PreviousBookingsNotCanceled=72, RequiredCarParkingSpaces=3,
              TotalOfSpecialRequests=5, ADR=5400, BookingChanges=21, DaysInWaitingList=391)
SEGMENTS = [
    "Online stays · room A", "Advance, non-refundable", "Agency party bookings",
    "Direct bookings", "Short corporate stays", "Online self-catering",
    "Families with children", "Frequent returning guests", "Online stays · room D",
    "Long-lead half-board parties",
]

def fields(values, categories):
    arrival = date.fromisoformat(str(values.get("arrival", "")))
    if not date(2015, 7, 1) <= arrival <= date(2017, 8, 31):
        raise ValueError("Choose a date in the H2 study period.")
    # H2 counts Sunday-based weeks, including a partial first week.
    week = 1 + ((arrival.timetuple().tm_yday-1) + (date(arrival.year, 1, 1).weekday()+1)%7)//7
    row = dict(ArrivalDateYear=arrival.year, ArrivalDateMonth=calendar.month_name[arrival.month],
               ArrivalDateDayOfMonth=arrival.day, ArrivalDateWeekNumber=week)
    for key, limit in LIMITS.items():
        value = float(values[key])
        if not 0 <= value <= limit or (key != "ADR" and not value.is_integer()):
            raise ValueError(f"Check {key}. Expected a value from 0 to {limit}.")
        row[key] = value if key == "ADR" else int(value)
    if row["Adults"] + row["Children"] + row["Babies"] < 1:
        raise ValueError("Include at least one guest.")
    if row["StaysInWeekendNights"] + row["StaysInWeekNights"] < 1:
        raise ValueError("Include at least one night.")
    for key in CATEGORIES:
        # The classifier learned the original padded H2 strings.
        row[key] = categories[key][values[key]]
    return row


def create_app():
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=16384, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
    ready = ADR_PATH.is_file() and CANCEL_PATH.is_file()
    if ready:
        forest, classifier = joblib.load(ADR_PATH), joblib.load(CANCEL_PATH)
        ready = check_settings(forest, classifier)
    models_by_key, descriptions = load_models(forest, classifier, SEGMENTS) if ready else ({}, {})
    df = pd.read_csv(DATA)
    categories = {k: {v.strip(): v for v in df[k].dropna().unique()} for k in CATEGORIES}
    categories["Country"]["Unknown"] = float("nan")
    options = {k: sorted(v, key=lambda x: (x != "NULL",len(x),x)) for k,v in categories.items()}
    dt = pd.to_datetime(dict(year=df.ArrivalDateYear, day=df.ArrivalDateDayOfMonth,
                             month=df.ArrivalDateMonth.map({m:i for i,m in enumerate(calendar.month_name)})))
    df["month"] = dt.dt.strftime("%Y-%m")
    df["nights"] = df.StaysInWeekNights + df.StaysInWeekendNights
    rf_report = read(RF_REPORT)
    xgb_report = {k: read(XGB/f"xgb_{k}_metrics.json") for k in ["untuned","tuned"]}
    agg = pd.read_csv(AGG/"summary.csv").to_dict("records")
    profiles = pd.read_csv(AGG/"profiles.csv").query("model == 'Tuned'").to_dict("records")
    selected = next(row for row in agg if row["model"] == "Tuned")
    moves = pd.read_csv(AGG/"refinement/assignments.csv").query("Cut != Refined")
    example = moves.iloc[0].to_dict() if not moves.empty else None
    grid = pd.read_csv(AGG/"final_grid.csv").to_dict("records")
    figures = {"selection": AGG/"selection.png", "tree": AGG/"dendrogram_pca.png", "stability": AGG/"comparison.png",
               "lr_roc": XGB/"logistic_roc.png", "lr_matrix": XGB/"logistic_confusion.png",
               "roc": XGB/"xgb_tuned_roc_curve.png", "matrix": XGB/"xgb_tuned_confusion_matrix.png"}

    figures["eda"] = OUT / "eda/distributions.png"
    figures["tree_cm"] = XGB / "decision_tree_confusion.png"
    for family in ("gmm", "kmeans"):
        for variant in ("untuned", "tuned"):
            key = f"{family}_{variant}"
            figures[key] = OUT / f"clustering/{key}_pca.png"

    @app.context_processor
    def context():
        return dict(ready=ready, count=len(df), rf=rf_report, xgb=xgb_report)

    @app.get("/")
    def booking():
        samples = {44747:"Online stay", 865:"Family stay", 23969:"Advance booking", 57682:"Party booking",
                   33624:"Direct booking", 24421:"Three adults", 55079:"Long stay"}
        try:
            idx = int(request.args.get("row",44747))
            if not 0 <= idx < len(df):
                raise ValueError
        except ValueError:
            abort(400, "Use an H2 row number from 0 to 79329.")
        defaults = {k: str(df.at[idx,k]).strip() for k in CATEGORIES}
        if pd.isna(df.at[idx,"Country"]):
            defaults["Country"] = "Unknown"
        defaults.update({k: df.at[idx,k] if k=="ADR" else int(df.at[idx,k])
                         for k in LIMITS if pd.notna(df.at[idx,k])})
        defaults.setdefault("Children",0)
        defaults["arrival"] = dt.iloc[idx].date().isoformat()
        samples.setdefault(idx,"Custom sample")
        return render_template("booking.html", options=options, defaults=defaults,
                               limits=LIMITS, samples=samples, idx=idx, tasks=TASKS,
                               available=list(models_by_key))

    @app.post("/predict")
    def forecast():
        if not ready:
            return jsonify(error="Run python -m src.gui refresh, then restart the app."),503
        try:
            # Older clients sent only the two supervised tasks' inputs.
            values = {"BookingChanges": "0", "DaysInWaitingList": "0", "CustomerType": "Transient",
                      **request.form.to_dict()}
            row = fields(values, categories)
            return jsonify(predict_booking(row, models_by_key, descriptions))
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            return jsonify(error=str(exc) if isinstance(exc, ValueError) else "Check the booking fields."),400

    @app.get("/data")
    def explore():
        segment = request.args.get("segment","")
        if segment and segment not in options["MarketSegment"]:
            abort(400)
        data = df[df.MarketSegment == segment] if segment else df
        by_month = data.groupby("month").IsCanceled.agg(["size","sum"])
        top = data.MarketSegment.value_counts() if not segment else data.Meal.str.strip().value_counts()
        return render_template("data.html", data=data, monthly=by_month, top=top,
                               segment=segment, markets=options["MarketSegment"])

    @app.get("/models")
    def models():
        cancellation_tree = pd.read_csv(XGB/"decision_tree_metrics.csv")
        tree_columns = ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV_AUC", "fit_seconds"]
        cluster_results = {}
        for key in ("kmeans", "gmm"):
            base = OUT / "clustering"
            cluster_results[key] = dict(
                rows=pd.read_csv(base / f"{key}_comparison.csv").to_dict("records"),
                profiles=pd.read_csv(base / f"{key}_tuned_profiles.csv").to_dict("records"),
            )
        return render_template("models.html",
                               linear=read(OUT/"regression/linear_regression_results.json"),
                               tree=read(OUT/"regression/decision_tree_results.json"),
                               cluster_results=cluster_results, tree_meta=read(XGB/"decision_tree_meta.json"),
                               cancellation_tree=cancellation_tree[tree_columns].values.tolist(),
                               logistic=pd.read_csv(XGB/"logistic_regression_metrics.csv").to_dict("records"),
                               lr_meta=read(XGB/"logistic_experiment.json"),
                               xmeta=read(XGB/"xgb_tuning_meta.json"),
                               agg=agg, grid=grid, selected=selected)

    @app.get("/segments")
    def segments():
        return render_template("segments.html", profiles=profiles, names=SEGMENTS, selected=selected,
                               sample_count=sum(row["count"] for row in profiles), example=example)

    @app.get("/figure/<name>")
    def figure(name):
        if name not in figures:
            abort(404)
        return send_file(figures[name])

    return app
