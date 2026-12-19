import sys
from pathlib import Path
import pandas as pd
import joblib
from sklearn.inspection import permutation_importance
from pathlib import Path
from scipy import sparse
from scipy.stats import randint

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    cross_val_score
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import FunctionTransformer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
# ==========================================
# 1. Load Dataset
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data" / "H2.csv"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.PreProcessing import make_preprocessor

df = pd.read_csv(DATA_PATH)

col_drop = [
    "IsCanceled",
    "Hotel",
    "ReservationStatus",
    "ReservationStatusDate",
    "Agent",
    "Country",
    "Company",
    "ADR",
    "ArrivalDateYear"
]

features = df.drop(columns=col_drop, errors="ignore")
target = df["IsCanceled"]

numerical_columns = features.select_dtypes(
    include="number"
).columns.tolist()

categorical_columns = features.select_dtypes(
    exclude="number"
).columns.tolist()


X_train, X_test, y_train, y_test = train_test_split(
    features,
    target,
    test_size=0.2,
    random_state=42,
    stratify=target
)
def convert_to_dense(X):

    if sparse.issparse(X):
        return X.toarray()

    return X

def create_decision_tree_pipeline(use_pca=False):

    steps = [
        (
            "preprocessor",
            make_preprocessor(
                numerical_columns,
                categorical_columns
            )
        )
    ]

    if use_pca:

        steps.extend([
            (
                "to_dense",
                FunctionTransformer(convert_to_dense)
            ),
            (
                "pca",
                PCA(
                    n_components=0.95,
                    random_state=42
                )
            )
        ])

    steps.append(
        (
            "classifier",
            DecisionTreeClassifier(random_state=42)
        )
    )

    return Pipeline(steps)



decision_tree = create_decision_tree_pipeline(
    use_pca=False
)

decision_tree_pca = create_decision_tree_pipeline(
    use_pca=True
)


decision_tree.fit(X_train, y_train)

print("Baseline training completed!")

decision_tree_pca.fit(X_train, y_train)

print("PCA training completed!")

def evaluate_model(model, X_test, y_test, model_name):

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    print("\n" + "=" * 45)
    print(model_name)
    print("=" * 45)

    print("Accuracy:", acc)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("ROC-AUC:", roc_auc)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    return {
        "Model": model_name,
        "Accuracy": acc,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC-AUC": roc_auc
    }

baseline_metrics = evaluate_model(
    decision_tree,
    X_test,
    y_test,
    "Decision Tree without PCA"
)


pca_metrics = evaluate_model(
    decision_tree_pca,
    X_test,
    y_test,
    "Decision Tree with PCA"
)



print("\n overfit check")

train_accuracy = decision_tree.score(X_train, y_train)
test_accuracy = decision_tree.score(X_test, y_test)

tree = decision_tree.named_steps["classifier"]

print("Training Accuracy:", train_accuracy)
print("Testing Accuracy:", test_accuracy)
param_distributions = {
    "classifier__criterion": [
        "gini",
        "entropy",
        "log_loss"
    ],

    "classifier__max_depth": [
        5, 10, 15, 20, 25, 30, None
    ],

    "classifier__min_samples_split": randint(2, 50),

    "classifier__min_samples_leaf": randint(1, 30),

    "classifier__max_features": [
        None,
        "sqrt",
        "log2"
    ]
}

random_search = RandomizedSearchCV(
    estimator=decision_tree,
    param_distributions=param_distributions,
    n_iter=30,
    scoring="f1",
    cv=5,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("\nStarting Hyperparameter Tuning...")
random_search.fit(X_train, y_train)
print("\nHyperparameter Tuning completed!")
print("\nBest Parameters:")
print(random_search.best_params_)
print("\nBest Cross-Validation F1 Score:")
print(random_search.best_score_)
# ==========================================
# 15. Evaluate Tuned Decision Tree
# ==========================================

best_tree = random_search.best_estimator_

tuned_metrics = evaluate_model(
    best_tree,
    X_test,
    y_test,
    "Tuned Decision Tree"
)


# ==========================================
# 16. Tuned Model Overfitting Analysis
# ==========================================

print("\n Tuned Model Overfit check ==========")

print("Training Accuracy:", best_tree.score(X_train, y_train))
print("Testing Accuracy:", best_tree.score(X_test, y_test))

tuned_tree = best_tree.named_steps["classifier"]

# ==========================================
# 17. Baseline Cross Validation
# ==========================================

print("\nStarting Baseline Cross Validation...")

baseline_cv_scores = cross_val_score(
    decision_tree,
    X_train,
    y_train,
    scoring="f1",
    cv=5,
    n_jobs=-1
)

print("\nBaseline Cross Validation F1:")
print("Scores:", baseline_cv_scores)
print("Mean:", baseline_cv_scores.mean())


# ==========================================
# 18. Compare Cross Validation Results
# ==========================================

print("\n========== Cross Validation Comparison ==========")

print("Baseline CV F1:", baseline_cv_scores.mean())

print("Tuned CV F1:", random_search.best_score_)

print("CV F1 Improvement:",
      random_search.best_score_ - baseline_cv_scores.mean()
)


ARTIFACTS_DIR = BASE_DIR / "artifacts/classification"

ARTIFACTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(
    decision_tree,
    ARTIFACTS_DIR / "decision_tree_baseline.joblib"
)

joblib.dump(
    decision_tree_pca,
    ARTIFACTS_DIR / "decision_tree_pca.joblib"
)

joblib.dump(
    best_tree,
    ARTIFACTS_DIR / "decision_tree_tuned.joblib"
)

OUTPUTS_DIR = BASE_DIR / "outputs/classification"

OUTPUTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

metrics_df = pd.DataFrame([
    baseline_metrics,
    pca_metrics,
    tuned_metrics
])
metrics_df.to_csv(
    OUTPUTS_DIR / "decision_tree_metrics.csv",
    index=False
)
print(metrics_df)