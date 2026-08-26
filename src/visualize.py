import torch
import matplotlib.pyplot as plt

from src.config import CHECKPOINT_DIR, FIGURE_DIR


def load_history(model_name):
    """
    Load training history from the best checkpoint.
    """

    checkpoint_path = (
        CHECKPOINT_DIR / f"{model_name}_best.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    return checkpoint["history"]


def plot_metric(
    densenet_values,
    deit_values,
    ylabel,
    title,
    filename,
):
    """
    Compare one metric between DenseNet201 and DeiT.
    """

    densenet_epochs = range(
        1,
        len(densenet_values) + 1,
    )

    deit_epochs = range(
        1,
        len(deit_values) + 1,
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        densenet_epochs,
        densenet_values,
        marker="o",
        label="DenseNet201",
    )

    plt.plot(
        deit_epochs,
        deit_values,
        marker="o",
        label="DeiT Base Distilled",
    )

    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)

    plt.xticks(
        range(
            1,
            max(
                len(densenet_values),
                len(deit_values),
            ) + 1,
        )
    )

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    save_path = FIGURE_DIR / filename

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()

    print(f"Saved -> {save_path}")


def plot_all_results():

    densenet_history = load_history(
        "densenet201"
    )

    deit_history = load_history(
        "deit"
    )

    # --------------------------------------------------------
    # Validation Accuracy
    # --------------------------------------------------------

    plot_metric(
        densenet_history["val_accuracy"],
        deit_history["val_accuracy"],
        ylabel="Validation Accuracy",
        title="Validation Accuracy Comparison",
        filename="validation_accuracy.png",
    )

    # --------------------------------------------------------
    # Validation Loss
    # --------------------------------------------------------

    plot_metric(
        densenet_history["val_loss"],
        deit_history["val_loss"],
        ylabel="Validation Loss",
        title="Validation Loss Comparison",
        filename="validation_loss.png",
    )

    # --------------------------------------------------------
    # Train Accuracy
    # --------------------------------------------------------

    plot_metric(
        densenet_history["train_accuracy"],
        deit_history["train_accuracy"],
        ylabel="Train Accuracy",
        title="Train Accuracy Comparison",
        filename="train_accuracy.png",
    )

    # --------------------------------------------------------
    # Train Loss
    # --------------------------------------------------------

    plot_metric(
        densenet_history["train_loss"],
        deit_history["train_loss"],
        ylabel="Train Loss",
        title="Train Loss Comparison",
        filename="train_loss.png",
    )