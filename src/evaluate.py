import gc

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from src.config import DEVICE, CHECKPOINT_DIR
from src.models import create_model


def evaluate_model(model, dataloader):
    """
    Evaluate a model on a dataset.

    Returns:
        average_loss
        accuracy
    """

    model.eval()

    criterion = nn.CrossEntropyLoss()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    progress_bar = tqdm(
        dataloader,
        desc="Testing",
        leave=False,
    )

    with torch.no_grad():

        for images, labels in progress_bar:

            images = images.to(
                DEVICE,
                non_blocking=True,
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True,
            )

            logits = model(images)

            loss = criterion(
                logits,
                labels,
            )

            batch_size = images.size(0)

            running_loss += (
                loss.item() * batch_size
            )

            predictions = torch.argmax(
                logits,
                dim=1,
            )

            correct_predictions += (
                predictions == labels
            ).sum().item()

            total_samples += batch_size

            current_loss = (
                running_loss / total_samples
            )

            current_accuracy = (
                correct_predictions / total_samples
            )

            progress_bar.set_postfix(
                loss=f"{current_loss:.4f}",
                acc=f"{current_accuracy * 100:.2f}%",
            )

    average_loss = (
        running_loss / total_samples
    )

    accuracy = (
        correct_predictions / total_samples
    )

    return average_loss, accuracy


def evaluate_checkpoint(
    model_name,
    test_loader,
):
    """
    Load the best checkpoint of a model
    and evaluate it on the test set.
    """

    checkpoint_path = (
        CHECKPOINT_DIR
        / f"{model_name}_best.pth"
    )

    print("=" * 60)
    print(f"Evaluating model : {model_name}")
    print(f"Checkpoint       : {checkpoint_path}")
    print(f"Device           : {DEVICE}")
    print("=" * 60)

    # Create model architecture
    model = create_model(
        model_name
    )

    # Load checkpoint
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    # Test evaluation
    test_loss, test_accuracy = evaluate_model(
        model,
        test_loader,
    )

    print()
    print(f"Test Loss     : {test_loss:.4f}")
    print(
        f"Test Accuracy : "
        f"{test_accuracy * 100:.2f}%"
    )
    print("=" * 60)

    # Free GPU memory
    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": model_name,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
    }