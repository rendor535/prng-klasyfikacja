from time import perf_counter

from sklearn.metrics import classification_report

from .common import (
    ALL_FEATURES,
    classification_scores,
    create_models,
    create_pipeline,
    save_plot,
    save_results,
)


def run(train, test, results_dir):
    print("\nEKSPERYMENT 1 - BASELINE")
    X_train, y_train = train[ALL_FEATURES], train["klasa"]
    X_test, y_test = test[ALL_FEATURES], test["klasa"]
    rows = []

    for name, model in create_models().items():
        pipeline = create_pipeline(model, ALL_FEATURES)

        start = perf_counter()
        pipeline.fit(X_train, y_train)
        train_time = perf_counter() - start

        start = perf_counter()
        predictions = pipeline.predict(X_test)
        predict_time = perf_counter() - start

        scores = classification_scores(y_test, predictions)
        rows.append({
            "Model": name,
            **scores,
            "Czas uczenia": train_time,
            "Czas predykcji": predict_time,
        })

        print("\nModel:", name)
        print("Accuracy:", scores["Accuracy"])
        print("Macro F1:", scores["Macro F1"])
        print("\nClassification report:")
        print(classification_report(y_test, predictions, zero_division=0))

    results = save_results(rows, results_dir / "baseline_results.csv", "WYNIKI BASELINE")
    plots = [
        ("Accuracy", "Porównanie dokładności modeli", "accuracy_comparison.png"),
        ("Macro F1", "Porównanie Macro F1 modeli", "f1_comparison.png"),
    ]
    for metric, title, filename in plots:
        axes = results.plot(x="Model", y=metric, kind="bar", legend=False)
        axes.set(title=title, ylabel=metric, xlabel="Model", ylim=(0, 1))
        save_plot(axes, results_dir / filename)

    return results
