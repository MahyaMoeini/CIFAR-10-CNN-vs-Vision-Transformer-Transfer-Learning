import torch

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.config import (
    DATA_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
    NUM_WORKERS,
    SEED,
    DEVICE,
    VAL_RATIO,
)


# ============================================================
# ImageNet normalization
# ============================================================

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ============================================================
# Transforms
# ============================================================

def get_transforms():
    """
    Create training and evaluation transforms.

    CIFAR-10 images are 32x32, while our pretrained models
    expect 224x224 images.
    """

    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.RandomHorizontalFlip(),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])

    return train_transform, eval_transform


# ============================================================
# Dataset creation
# ============================================================

def create_datasets():
    """
    Download CIFAR-10 and create:
        train dataset
        validation dataset
        test dataset
    """

    train_transform, eval_transform = get_transforms()

    # Download dataset once
    base_train_dataset = datasets.CIFAR10(
        root=DATA_DIR,
        train=True,
        download=True,
    )

    total_size = len(base_train_dataset)

    val_size = int(VAL_RATIO * total_size)
    train_size = total_size - val_size

    # Fixed random split for reproducibility
    generator = torch.Generator().manual_seed(SEED)

    indices = torch.randperm(
        total_size,
        generator=generator,
    ).tolist()

    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    # Train dataset uses augmentation
    train_dataset_full = datasets.CIFAR10(
        root=DATA_DIR,
        train=True,
        transform=train_transform,
        download=False,
    )

    # Validation dataset does NOT use augmentation
    val_dataset_full = datasets.CIFAR10(
        root=DATA_DIR,
        train=True,
        transform=eval_transform,
        download=False,
    )

    train_dataset = Subset(
        train_dataset_full,
        train_indices,
    )

    val_dataset = Subset(
        val_dataset_full,
        val_indices,
    )

    # Official CIFAR-10 test set
    test_dataset = datasets.CIFAR10(
        root=DATA_DIR,
        train=False,
        transform=eval_transform,
        download=True,
    )

    return train_dataset, val_dataset, test_dataset


# ============================================================
# DataLoaders
# ============================================================

def create_dataloaders():
    """
    Create DataLoaders for training, validation and testing.
    """

    train_dataset, val_dataset, test_dataset = create_datasets()

    pin_memory = DEVICE.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader