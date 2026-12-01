import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


NUMERIC_FEATURES = ["dlugosc_nazwy", "liczba_wyrazow", "czy_ow", "czy_owo"]
CATEGORICAL_FEATURES = ["koncowka_2", "koncowka_3", "koncowka_4"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_split(data_path):
    data = pd.read_csv(data_path)
    print("Wymiary danych:", data.shape)
    print("\nPierwsze rekordy:")
    print(data.head())
    print("\nKolumny:")
    print(data.columns.tolist())

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_indices, test_indices = next(
        splitter.split(data, data["klasa"], data["nazwa_grupa"])
    )
    train, test = data.iloc[train_indices], data.iloc[test_indices]

    print("\nTrening:", len(train))
    print("Test:", len(test))
    print("Wspólne grupy:", set(train["nazwa_grupa"]) & set(test["nazwa_grupa"]))
    return train, test


def create_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "k-NN": KNeighborsClassifier(n_neighbors=5),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
    }


def create_pipeline(model, features):
    categorical = [column for column in features if column in CATEGORICAL_FEATURES]
    preprocessor = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), categorical)],
        remainder="passthrough",
    )
    return Pipeline([("preprocessing", preprocessor), ("model", model)])


def classification_scores(y_test, predictions):
    return {
        "Accuracy": accuracy_score(y_test, predictions),
        "Macro F1": f1_score(y_test, predictions, average="macro", zero_division=0),
    }


def save_results(rows, path, title):
    results = pd.DataFrame(rows)
    print(f"\n{title}:")
    print(results)
    results.to_csv(path, index=False)
    return results


def save_plot(axes, path):
    figure = axes.figure
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.show()
    plt.close(figure)
