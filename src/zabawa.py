import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit


# =====================================================
# 1. WCZYTANIE DANYCH
# =====================================================

df = pd.read_csv("../data/processed/miejscowosci.csv")

print("Wymiary danych:", df.shape)
print("Kolumny:", df.columns.tolist())


# =====================================================
# 2. PODZIAŁ NA ZBIÓR TRENINGOWY I TESTOWY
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


# =====================================================
# 3. DEFINICJA CECH I FUNKCJA EKSTRAKCJI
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


def extract_features(nazwa: str) -> pd.DataFrame:
    """Zamienia nazwę miejscowości na wiersz cech zgodny z modelem."""
    clean_name = nazwa.strip()
    lower_name = clean_name.lower()

    row = {
        "dlugosc_nazwy": len(clean_name),
        "liczba_wyrazow": len(clean_name.split()),
        "czy_ow": int(lower_name.endswith("ów") or lower_name.endswith("ow")),
        "czy_owo": int(lower_name.endswith("owo")),
        "koncowka_2": lower_name[-2:] if len(lower_name) >= 2 else lower_name,
        "koncowka_3": lower_name[-3:] if len(lower_name) >= 3 else lower_name,
        "koncowka_4": lower_name[-4:] if len(lower_name) >= 4 else lower_name,
    }
    return pd.DataFrame([row])[features]


# =====================================================
# 4. PREPROCESSING I TRENING MODELI
# =====================================================

def create_preprocessor(categorical_cols):
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_cols
            )
        ],
        remainder="passthrough"
    )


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

trained_pipelines = {}
best_model_name = None
best_score = -1.0

for name, model in models.items():
    pipeline = Pipeline([
        ("preprocessing", create_preprocessor(categorical_features)),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    acc = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro", zero_division=0)

    trained_pipelines[name] = pipeline
    print(f"{name:20s} | Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f}")

    if macro_f1 > best_score:
        best_score = macro_f1
        best_model_name = name

best_pipeline = trained_pipelines[best_model_name]
print(f"\nWybrany model do predykcji: {best_model_name} (Macro F1: {best_score:.4f})")


# =====================================================
# 5. ZGADYWANIE KLASY DLA PODANEJ MIEJSCOWOŚCI
# =====================================================

print("\nWpisz nazwę miejscowości (lub wpisz 'wyjscie', aby zakończyć):")

while True:
    nazwa_miejscowosci = input("\nNazwa miejscowości: ").strip()

    if nazwa_miejscowosci.lower() in {"wyjscie", "wyjście", "exit", "quit"}:
        break

    if not nazwa_miejscowosci:
        print("Podaj niepustą nazwę miejscowości.")
        continue

    X_input = extract_features(nazwa_miejscowosci)
    predicted_class = best_pipeline.predict(X_input)[0]

    print(f"Przewidywana klasa dla '{nazwa_miejscowosci}': {predicted_class}")

    if hasattr(best_pipeline, "predict_proba"):
        probs = best_pipeline.predict_proba(X_input)[0]
        classes = best_pipeline.classes_
        prob_str = ", ".join(
            f"{cls}: {prob:.1%}"
            for cls, prob in sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
        )
        print(f"Prawdopodobieństwa: {prob_str}")