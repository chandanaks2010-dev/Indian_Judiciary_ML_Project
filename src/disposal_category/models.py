from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from .config import RANDOM_STATE

MODEL_NAMES = {
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "lightgbm": "LightGBM",
}


def build_estimators() -> dict:
    """Fixed, untuned hyperparameters; imbalance handled with class weights (no SMOTE)."""
    return {
        "decision_tree": DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=50, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150, max_depth=20, min_samples_leaf=20, class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=50,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        ),
    }


def build_baseline() -> DummyClassifier:
    return DummyClassifier(strategy="most_frequent")
