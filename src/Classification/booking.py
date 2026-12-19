"""Confirmation-time inputs and split shared by Logistic Regression and the GUI.

These reproduce the team's XGBoostClassification.py without running its Optuna study.
"""
from sklearn.model_selection import train_test_split

SEED = 42
NUMERICAL = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
    "PreviousCancellations", "PreviousBookingsNotCanceled", "ADR",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
]
CATEGORICAL = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
    "IsRepeatedGuest", "ReservedRoomType", "DepositType", "Agent", "Company",
]
FEATURES = NUMERICAL + CATEGORICAL


def split(data):
    train, rest = train_test_split(data, test_size=.30, stratify=data.IsCanceled, random_state=SEED)
    validation, test = train_test_split(rest, test_size=.5, stratify=rest.IsCanceled, random_state=SEED)
    return train, validation, test
