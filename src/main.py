"""Run the project from the repository root, including OpenMP setup on macOS."""
import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STEPS = {
    "eda": ["dataPreparation"],
    "regression": ["regression.linear_regression", "regression.decision_tree",
                   "regression.RandomForrest"],
    "classification": ["Classification.logistic_regression", "Classification.decision_tree",
                       "Classification.XGBoostClassification"],
    "clustering": ["Clustering.kmean_untuned", "Clustering.kmeans_tuned",
                   "Clustering.kmeans_comparison", "Clustering.gmm_untuned",
                   "Clustering.gmm_tuned", "Clustering.gmm_comparison",
                   "Clustering.agglomerative train"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="serve",
                        choices=["all", "check", "serve", "prepare", "refresh", "test", *STEPS])
    action = parser.parse_args().action
    if sys.platform == "darwin":
        lib = Path(importlib.util.find_spec("sklearn").origin).parent / ".dylibs"
        if (lib / "libomp.dylib").exists():
            key = "DYLD_FALLBACK_LIBRARY_PATH"
            os.environ[key] = str(lib) + ":" + os.environ.get(key, "/usr/local/lib:/usr/lib")
    for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    os.environ.setdefault("MPLBACKEND", "Agg")
    if action == "test":
        subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                       cwd=ROOT, check=True)
        return
    if action == "all":
        tasks = [module for group in STEPS.values() for module in group] + ["gui check"]
    elif action in STEPS:
        tasks = STEPS[action]
    else:
        tasks = ["gui " + action]
    for task in tasks:
        print(f"Running src.{task}", flush=True)
        subprocess.run([sys.executable, "-m", *("src." + task).split()], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
