from .common import (
    CATEGORICAL_FEATURES,
    classification_scores,
    create_models,
    create_pipeline,
    save_plot,
    save_results,
)


SUFFIX_FLAGS = ["czy_ow", "czy_owo"]
BASIC_FEATURES = SUFFIX_FLAGS + ["dlugosc_nazwy", "liczba_wyrazow"]
FEATURE_SETS = {
    "A - koncowki ow owo": SUFFIX_FLAGS,
    "B - cechy podstawowe": BASIC_FEATURES,
    "C - wszystkie cechy": BASIC_FEATURES + CATEGORICAL_FEATURES,
}


def run(train, test, results_dir):
    print("\nEKSPERYMENT 2 - FEATURE SELECTION")
    y_train, y_test = train["klasa"], test["klasa"]
    rows = []

    for set_name, features in FEATURE_SETS.items():
        print("\nZestaw:", set_name)
        X_train, X_test = train[features], test[features]

        for name, model in create_models().items():
            pipeline = create_pipeline(model, features)
            pipeline.fit(X_train, y_train)
            scores = classification_scores(y_test, pipeline.predict(X_test))
            rows.append({"Zestaw cech": set_name, "Model": name, **scores})
            print(
                f"{name} | Accuracy: {scores['Accuracy']:.4f}"
                f" | Macro F1: {scores['Macro F1']:.4f}"
            )

    results = save_results(
        rows, results_dir / "feature_selection_results.csv", "WYNIKI FEATURE SELECTION"
    )
    comparison = results.pivot(index="Zestaw cech", columns="Model", values="Macro F1")
    axes = comparison.plot(kind="bar", figsize=(10, 6))
    axes.set(
        title="Wpływ zestawu cech na Macro F1",
        ylabel="Macro F1",
        xlabel="Zestaw cech",
        ylim=(0, 1),
    )
    axes.legend(title="Model")
    save_plot(axes, results_dir / "feature_selection_comparison.png")
