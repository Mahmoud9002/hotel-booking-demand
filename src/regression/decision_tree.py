import sys
from pathlib import Path
from sklearn.tree import DecisionTreeRegressor

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.regression.comparison import run
from src.regression.booking import SEED


if __name__ == "__main__":
    run("decision_tree", DecisionTreeRegressor(random_state=SEED),
        {"model__max_depth": [None, 10, 20], "model__min_samples_leaf": [1, 5]})
