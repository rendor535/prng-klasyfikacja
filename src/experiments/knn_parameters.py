import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier

from .common import (
    ALL_FEATURES,
    classification_scores,
    create_pipeline,
    save_plot,
    save_results,
)


NEIGHBORS_VALUES = [1, 3, 5, 7, 9, 11, 15]


def run(train, test, results_dir):
    print("\nEKSPERYMENT 3 - K-NN")
    X_train, y_train = train[ALL_FEATURES], train["klasa"]
    X_test, y_test = test[ALL_FEATURES], test["klasa"]
    rows = []

    for k in NEIGHBORS_VALUES:
        pipeline = create_pipeline(KNeighborsClassifier(n_neighbors=k), ALL_FEATURES)
        pipeline.fit(X_train, y_train)
        scores = classification_scores(y_test, pipeline.predict(X_test))
        rows.append({"n_neighbors": k, **scores})
        print(
            f"k = {k} | Accuracy: {scores['Accuracy']:.4f}"
            f" | Macro F1: {scores['Macro F1']:.4f}"
        )

    results = save_results(rows, results_dir / "knn_parameters_results.csv", "WYNIKI K-NN")
    _, axes = plt.subplots(figsize=(8, 5))
    axes.plot(results["n_neighbors"], results["Macro F1"], marker="o")
    axes.set(
        xlabel="Liczba sąsiadów",
        ylabel="Macro F1",
        title="Wpływ liczby sąsiadów na skuteczność k-NN",
        xticks=NEIGHBORS_VALUES,
        ylim=(0, 1),
    )
    axes.grid()
    save_plot(axes, results_dir / "knn_parameters.png")
    return results
