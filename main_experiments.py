from pathlib import Path

from src.experiments import baseline, feature_selection, knn_parameters
from src.experiments.common import load_split


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "processed" / "miejscowosci.csv"
RESULTS_DIR = PROJECT_DIR / "src" / "results"


def main():
    train, test = load_split(DATA_PATH)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    baseline_results = baseline.run(train, test, RESULTS_DIR)
    feature_selection.run(train, test, RESULTS_DIR)
    knn_results = knn_parameters.run(train, test, RESULTS_DIR)

    print("\nPODSUMOWANIE EKSPERYMENTÓW")
    print("\nNajlepszy model baseline:")
    print(baseline_results.loc[baseline_results["Macro F1"].idxmax()])
    print("\nNajlepszy parametr k-NN:")
    print(knn_results.loc[knn_results["Macro F1"].idxmax()])
    print(f"\nWszystkie wyniki zapisano w katalogu {RESULTS_DIR}")


if __name__ == "__main__":
    main()
