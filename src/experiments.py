
import os
import time
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from sklearn.model_selection import GroupShuffleSplit


# =====================================================
# 1. WCZYTANIE DANYCH
# =====================================================

df = pd.read_csv("../data/processed/miejscowosci.csv")

print("Wymiary danych:", df.shape)
print("\nPierwsze rekordy:")
print(df.head())

print("\nKolumny:")
print(df.columns.tolist())


# =====================================================
# 2. PRZYGOTOWANIE KATALOGU WYNIKOW
# =====================================================

os.makedirs("results", exist_ok=True)


# =====================================================
# 3. PODZIAŁ NA ZBIÓR TRENINGOWY I TESTOWY
# =====================================================

target = df["klasa"]
groups = df["nazwa_grupa"]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(df, target, groups)
)

train = df.iloc[train_idx].copy()
test = df.iloc[test_idx].copy()

print("\nTrening:", len(train))
print("Test:", len(test))

print(
    "Wspólne grupy:",
    set(train["nazwa_grupa"]) &
    set(test["nazwa_grupa"])
)


# =====================================================
# 4. DEFINICJA CECH
# =====================================================

numeric_features = [
    "dlugosc_nazwy",
    "liczba_wyrazow",
    "czy_ow",
    "czy_owo"
]

categorical_features = [
    "koncowka_2",
    "koncowka_3",
    "koncowka_4"
]

features = numeric_features + categorical_features

X_train = train[features]
y_train = train["klasa"]

X_test = test[features]
y_test = test["klasa"]


# =====================================================
# 5. PREPROCESSING
# =====================================================

def create_preprocessor(categorical_cols):

    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical_cols
            )
        ],
        remainder="passthrough"
    )


# =====================================================
# 6. DEFINICJA MODELI
# =====================================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "k-NN": KNeighborsClassifier(
        n_neighbors=5
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
}


# =====================================================
# 7. EKSPERYMENT 1 - BASELINE
# =====================================================

print("\n===================================")
print("EKSPERYMENT 1 - BASELINE")
print("===================================")

baseline_results = []
baseline_reports = {}

for name, model in models.items():

    pipeline = Pipeline([
        (
            "preprocessing",
            create_preprocessor(categorical_features)
        ),
        ("model", model)
    ])

    start = time.perf_counter()

    pipeline.fit(X_train, y_train)

    train_time = time.perf_counter() - start

    start = time.perf_counter()

    predictions = pipeline.predict(X_test)

    predict_time = time.perf_counter() - start

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    baseline_results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro F1": f1,
        "Czas uczenia": train_time,
        "Czas predykcji": predict_time
    })

    baseline_reports[name] = classification_report(
        y_test,
        predictions,
        zero_division=0
    )

    print("\nModel:", name)
    print("Accuracy:", accuracy)
    print("Macro F1:", f1)
    print("\nClassification report:")
    print(baseline_reports[name])


baseline_df = pd.DataFrame(baseline_results)

print("\nWYNIKI BASELINE:")
print(baseline_df)

baseline_df.to_csv(
    "results/baseline_results.csv",
    index=False
)


# =====================================================
# 8. WYKRES - PORÓWNANIE MODELI
# =====================================================

baseline_df.plot(
    x="Model",
    y="Accuracy",
    kind="bar",
    legend=False
)

plt.title("Porównanie dokładności modeli")
plt.ylabel("Accuracy")
plt.xlabel("Model")
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    "results/accuracy_comparison.png",
    dpi=300
)

plt.show()


baseline_df.plot(
    x="Model",
    y="Macro F1",
    kind="bar",
    legend=False
)

plt.title("Porównanie Macro F1 modeli")
plt.ylabel("Macro F1")
plt.xlabel("Model")
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    "results/f1_comparison.png",
    dpi=300
)

plt.show()


# =====================================================
# 9. EKSPERYMENT 2 - FEATURE SELECTION
# =====================================================

print("\n===================================")
print("EKSPERYMENT 2 - FEATURE SELECTION")
print("===================================")

feature_sets = {

    "A - koncowki ow owo": [
        "czy_ow",
        "czy_owo"
    ],

    "B - cechy podstawowe": [
        "czy_ow",
        "czy_owo",
        "dlugosc_nazwy",
        "liczba_wyrazow"
    ],

    "C - wszystkie cechy": [
        "czy_ow",
        "czy_owo",
        "dlugosc_nazwy",
        "liczba_wyrazow",
        "koncowka_2",
        "koncowka_3",
        "koncowka_4"
    ]
}


feature_results = []

for set_name, selected_features in feature_sets.items():

    selected_categorical = [
        col for col in selected_features
        if col in categorical_features
    ]

    print("\nZestaw:", set_name)

    for model_name, model in models.items():

        pipeline = Pipeline([
            (
                "preprocessing",
                create_preprocessor(selected_categorical)
            ),
            ("model", model)
        ])

        pipeline.fit(
            train[selected_features],
            y_train
        )

        predictions = pipeline.predict(
            test[selected_features]
        )

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        feature_results.append({
            "Zestaw cech": set_name,
            "Model": model_name,
            "Accuracy": accuracy,
            "Macro F1": f1
        })

        print(
            model_name,
            "| Accuracy:", round(accuracy, 4),
            "| Macro F1:", round(f1, 4)
        )


feature_df = pd.DataFrame(feature_results)

print("\nWYNIKI FEATURE SELECTION:")
print(feature_df)

feature_df.to_csv(
    "results/feature_selection_results.csv",
    index=False
)


# =====================================================
# 10. WYKRES - WPŁYW ZESTAWU CECH
# =====================================================

feature_pivot = feature_df.pivot(
    index="Zestaw cech",
    columns="Model",
    values="Macro F1"
)

feature_pivot.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Wpływ zestawu cech na Macro F1")
plt.ylabel("Macro F1")
plt.xlabel("Zestaw cech")
plt.ylim(0, 1)
plt.legend(title="Model")
plt.tight_layout()

plt.savefig(
    "results/feature_selection_comparison.png",
    dpi=300
)

plt.show()


# =====================================================
# 11. EKSPERYMENT 3 - PARAMETRY K-NN
# =====================================================

print("\n===================================")
print("EKSPERYMENT 3 - K-NN")
print("===================================")

knn_results = []

neighbors_values = [1, 3, 5, 7, 9, 11, 15]

for k in neighbors_values:

    pipeline = Pipeline([
        (
            "preprocessing",
            create_preprocessor(categorical_features)
        ),

        (
            "model",
            KNeighborsClassifier(
                n_neighbors=k
            )
        )
    ])

    pipeline.fit(
        X_train,
        y_train
    )

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    knn_results.append({
        "n_neighbors": k,
        "Accuracy": accuracy,
        "Macro F1": f1
    })

    print(
        "k =", k,
        "| Accuracy:", round(accuracy, 4),
        "| Macro F1:", round(f1, 4)
    )


knn_df = pd.DataFrame(knn_results)

print("\nWYNIKI K-NN:")
print(knn_df)

knn_df.to_csv(
    "results/knn_parameters_results.csv",
    index=False
)


# =====================================================
# 12. WYKRES - WPŁYW LICZBY SĄSIADÓW
# =====================================================

plt.figure(figsize=(8, 5))

plt.plot(
    knn_df["n_neighbors"],
    knn_df["Macro F1"],
    marker="o"
)

plt.xlabel("Liczba sąsiadów")
plt.ylabel("Macro F1")
plt.title("Wpływ liczby sąsiadów na skuteczność k-NN")
plt.xticks(neighbors_values)
plt.ylim(0, 1)
plt.grid()

plt.tight_layout()

plt.savefig(
    "results/knn_parameters.png",
    dpi=300
)

plt.show()


# =====================================================
# 13. PODSUMOWANIE
# =====================================================

print("\n===================================")
print("PODSUMOWANIE EKSPERYMENTÓW")
print("===================================")

best_model = baseline_df.loc[
    baseline_df["Macro F1"].idxmax()
]

best_knn = knn_df.loc[
    knn_df["Macro F1"].idxmax()
]

print("\nNajlepszy model baseline:")
print(best_model)

print("\nNajlepszy parametr k-NN:")
print(best_knn)

print("\nWszystkie wyniki zapisano w katalogu results/")
