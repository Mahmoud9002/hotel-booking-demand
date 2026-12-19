import sys
from pathlib import Path
from sklearn.linear_model import LinearRegression

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.regression.comparison import run


if __name__ == "__main__":
    run("linear_regression", LinearRegression(),
        {"model__fit_intercept": [True, False]})
