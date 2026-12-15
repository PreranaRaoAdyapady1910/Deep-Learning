import matplotlib.pyplot as plt
import seaborn as sns


def plot_confusion_matrices(confusion_matrices, output_path):
    fig, axes = plt.subplots(1, len(confusion_matrices), figsize=(12, 5))

    if len(confusion_matrices) == 1:
        axes = [axes]

    for ax, (name, matrix) in zip(axes, confusion_matrices.items()):
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Benign", "Malignant"],
            yticklabels=["Benign", "Malignant"],
            ax=ax
        )

        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.show()