import pandas as pd

from src.data import load_and_preprocess_data
from src.model import build_models
from src.evaluate import evaluate_model
from src.visualize import plot_confusion_matrices
from src.utils import load_config, PROJECT_ROOT


def main():
    config = load_config()

    (X_train, X_test, y_train, y_test), df = load_and_preprocess_data(
        config,
        PROJECT_ROOT
    )

    print("Dataset shape:", df.shape)
    print("Training data shape:", X_train.shape)
    print("Testing data shape:", X_test.shape)

    models = build_models(config)

    results = {}
    confusion_matrices = {}

    for name, model in models.items():
        print("\nTraining", name)

        metrics, matrix = evaluate_model(
            model,
            X_train,
            X_test,
            y_train,
            y_test
        )

        results[name] = metrics
        confusion_matrices[name] = matrix

        print("Results:", metrics)
        print("Confusion Matrix:")
        print(matrix)

    results_df = pd.DataFrame(results).T

    results_dir = PROJECT_ROOT / config["results"]["directory"]
    results_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = results_dir / config["results"]["metrics_file"]
    results_df.to_csv(metrics_path)

    plot_path = results_dir / config["results"]["confusion_matrix_plot"]

    plot_confusion_matrices(
        confusion_matrices,
        plot_path
    )

    print("\nModel Comparison:")
    print(results_df)

    best_model = results_df["F1 Score"].idxmax()
    print("\nBest Model:", best_model)


if __name__ == "__main__":
    main()