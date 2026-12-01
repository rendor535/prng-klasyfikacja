from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier

from src.experiments.common import ALL_FEATURES, create_models, create_pipeline
from src.experiments.feature_selection import FEATURE_SETS
from src.experiments.knn_parameters import NEIGHBORS_VALUES


DATA_PATH = Path(__file__).resolve().parent / "data" / "processed" / "miejscowosci.csv"
N_SPLITS = 5
SCORING = {
    "accuracy": "accuracy",
    "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
}


def print_scores(name, model, features, data, target, folds):
    scores = cross_validate(
        create_pipeline(model, features),
        data[features],
        target,
        cv=folds,
        scoring=SCORING,
        error_score="raise",
    )
    print(
        f"{name:20s} | Średnie accuracy: {scores['test_accuracy'].mean():.4f}"
        f" | Średnie F1 macro: {scores['test_f1_macro'].mean():.4f}",
        flush=True,
    )


def main():
    data = pd.read_csv(DATA_PATH)
    target = data["klasa"]
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    folds = list(splitter.split(data, target, groups=data["nazwa_grupa"]))

    print(f"Walidacja krzyżowa ({N_SPLITS} foldów, grupowanie po nazwie)", flush=True)
    for set_name, features in FEATURE_SETS.items():
        print(f"\n{set_name}", flush=True)
        for name, model in create_models().items():
            print_scores(name, model, features, data, target, folds)

    print("\nk-NN – porównanie liczby sąsiadów dla wszystkich cech", flush=True)
    for k in NEIGHBORS_VALUES:
        model = KNeighborsClassifier(n_neighbors=k)
        print_scores(f"k = {k}", model, ALL_FEATURES, data, target, folds)


if __name__ == "__main__":
    main()
