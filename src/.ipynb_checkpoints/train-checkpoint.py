import torch
import torch.nn as nn

from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm.auto import tqdm

from src.config import (
    DEVICE,
    NUM_EPOCHS,
    LEARNING_RATE,
    LR_FACTOR,
    MIN_LR,
    CHECKPOINT_DIR,
)


# ============================================================
# Train one epoch
# ============================================================

def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
):
    """
    Train model for one epoch.

    Returns:
        average_loss
        accuracy
    """

    model.train()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    progress_bar = tqdm(
        dataloader,
        desc="Training",
        leave=False,
    )

    for images, labels in progress_bar:

        images = images.to(
            DEVICE,
            non_blocking=True,
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True,
        )

        # Clear old gradients
        optimizer.zero_grad()

        # Forward pass
        logits = model(images)

        # Calculate loss
        loss = criterion(
            logits,
            labels,
        )

        # Backpropagation
        loss.backward()

        # Update trainable parameters
        optimizer.step()

        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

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


# ============================================================
# Validation
# ============================================================

def validate_one_epoch(
    model,
    dataloader,
    criterion,
):
    """
    Evaluate model on validation data.

    No gradients or parameter updates are performed.

    Returns:
        average_loss
        accuracy
    """

    model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    progress_bar = tqdm(
        dataloader,
        desc="Validation",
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

            # Forward pass
            logits = model(images)

            # Calculate validation loss
            loss = criterion(
                logits,
                labels,
            )

            # ------------------------------------------------
            # Statistics
            # ------------------------------------------------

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


# ============================================================
# Save checkpoint
# ============================================================

def save_checkpoint(
    model,
    optimizer,
    epoch,
    val_loss,
    val_accuracy,
    history,
    model_name,
):
    """
    Save model checkpoint.
    """

    checkpoint_path = (
        CHECKPOINT_DIR
        / f"{model_name}_best.pth"
    )

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "history": history,
    }

    torch.save(
        checkpoint,
        checkpoint_path,
    )

    return checkpoint_path


# ============================================================
# Full training loop
# ============================================================

def train_model(
    model,
    train_loader,
    val_loader,
    model_name,
    num_epochs=NUM_EPOCHS,
    learning_rate=LEARNING_RATE,
):
    """
    Fine-tune model and evaluate it after every epoch.

    Best model is selected based on validation accuracy.
    """

    # --------------------------------------------------------
    # Move model to device
    # --------------------------------------------------------

    model = model.to(DEVICE)

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss()

    # --------------------------------------------------------
    # Only optimize trainable parameters
    # --------------------------------------------------------

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = Adam(
        trainable_parameters,
        lr=learning_rate,
    )

    # --------------------------------------------------------
    # Learning-rate scheduler
    # --------------------------------------------------------

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=LR_FACTOR,
        min_lr=MIN_LR,
    )

    # --------------------------------------------------------
    # Training history
    # --------------------------------------------------------

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "learning_rate": [],
    }

    best_val_accuracy = 0.0
    best_epoch = 0
    best_checkpoint = None

    print("=" * 70)
    print(f"Training model : {model_name}")
    print(f"Device         : {DEVICE}")
    print(f"Epochs         : {num_epochs}")
    print(f"Learning rate  : {learning_rate}")
    print("=" * 70)

    # ========================================================
    # Epoch loop
    # ========================================================

    for epoch in range(1, num_epochs + 1):

        print()
        print(f"Epoch {epoch}/{num_epochs}")

        # ----------------------------------------------------
        # Training
        # ----------------------------------------------------

        train_loss, train_accuracy = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        val_loss, val_accuracy = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
        )

        # ----------------------------------------------------
        # Learning-rate scheduler
        # ----------------------------------------------------

        scheduler.step(
            val_loss
        )

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        # ----------------------------------------------------
        # Save history
        # ----------------------------------------------------

        history["train_loss"].append(
            train_loss
        )

        history["train_accuracy"].append(
            train_accuracy
        )

        history["val_loss"].append(
            val_loss
        )

        history["val_accuracy"].append(
            val_accuracy
        )

        history["learning_rate"].append(
            current_lr
        )

        # ----------------------------------------------------
        # Print epoch results
        # ----------------------------------------------------

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy * 100:.2f}%"
        )

        print(
            f"Val Loss  : {val_loss:.4f} | "
            f"Val Acc  : {val_accuracy * 100:.2f}%"
        )

        print(
            f"Learning Rate: {current_lr:.2e}"
        )

        # ----------------------------------------------------
        # Save best model
        # ----------------------------------------------------

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy
            best_epoch = epoch

            best_checkpoint = save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                val_loss=val_loss,
                val_accuracy=val_accuracy,
                history=history,
                model_name=model_name,
            )

            print(
                f"Best model saved -> {best_checkpoint}"
            )

    # ========================================================
    # Training finished
    # ========================================================

    print()
    print("=" * 70)
    print("Training finished")
    print(f"Best epoch        : {best_epoch}")
    print(
        f"Best val accuracy : "
        f"{best_val_accuracy * 100:.2f}%"
    )
    print(
        f"Best checkpoint   : "
        f"{best_checkpoint}"
    )
    print("=" * 70)

    return history