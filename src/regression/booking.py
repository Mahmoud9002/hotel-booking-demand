"""Pre-quote fields shared by all ADR estimators and the demo."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data/H2.csv"
SEED = 42
ARTIFACT_DIR = BASE_DIR / "artifacts" / "regression"
OUTPUT_DIR = BASE_DIR / "outputs" / "regression"

NUMERIC = [
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
]
CATEGORICAL = [
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "DepositType",
    "Agent",
]
TARGET = "ADR"
FEATURES = NUMERIC + CATEGORICAL


def split():
    df = pd.read_csv(DATA_PATH)
    return train_test_split(df[FEATURES], df[TARGET], test_size=0.2, random_state=SEED)
