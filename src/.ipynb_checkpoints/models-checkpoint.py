import torch
import torch.nn as nn

from torchvision.models import (
    densenet201,
    DenseNet201_Weights,
)

from transformers import DeiTModel

from src.config import NUM_CLASSES


# ============================================================
# General utilities
# ============================================================

def freeze_model(model):
    """
    Freeze all parameters of a model.
    """

    for parameter in model.parameters():
        parameter.requires_grad = False


def unfreeze_module(module):
    """
    Make all parameters of a specific module trainable.
    """

    for parameter in module.parameters():
        parameter.requires_grad = True


def count_parameters(model):
    """
    Count total and trainable parameters.

    Returns
    -------
    total_params : int
        Number of all parameters in the model.

    trainable_params : int
        Number of parameters that will be updated during training.
    """

    total_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_params = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return total_params, trainable_params


def print_parameter_summary(model, model_name="Model"):
    """
    Print total, trainable and frozen parameter counts.
    """

    total_params, trainable_params = count_parameters(model)

    frozen_params = total_params - trainable_params

    print("=" * 60)
    print(model_name)
    print("=" * 60)

    print(f"Total parameters     : {total_params:,}")
    print(f"Trainable parameters : {trainable_params:,}")
    print(f"Frozen parameters    : {frozen_params:,}")

    trainable_percentage = (
        100 * trainable_params / total_params
    )

    print(
        f"Trainable percentage : "
        f"{trainable_percentage:.2f}%"
    )

    print("=" * 60)


# ============================================================
# DenseNet201
# ============================================================

def create_densenet201():
    """
    Create pretrained DenseNet201 for CIFAR-10.

    Steps:
    1. Load ImageNet pretrained DenseNet201.
    2. Freeze the complete network.
    3. Unfreeze the final DenseNet block.
    4. Unfreeze final normalization layer.
    5. Replace ImageNet classifier with a CIFAR-10 classifier.
    """

    # --------------------------------------------------------
    # Load pretrained weights
    # --------------------------------------------------------

    weights = DenseNet201_Weights.IMAGENET1K_V1

    model = densenet201(
        weights=weights
    )

    # --------------------------------------------------------
    # Freeze complete pretrained model
    # --------------------------------------------------------

    freeze_model(model)

    # --------------------------------------------------------
    # Unfreeze final DenseNet block
    # --------------------------------------------------------

    unfreeze_module(
        model.features.denseblock4
    )

    # --------------------------------------------------------
    # Unfreeze final normalization layer
    # --------------------------------------------------------

    unfreeze_module(
        model.features.norm5
    )

    # --------------------------------------------------------
    # Get number of features before classifier
    # --------------------------------------------------------

    in_features = model.classifier.in_features

    # --------------------------------------------------------
    # Replace ImageNet classifier
    # --------------------------------------------------------

    model.classifier = nn.Sequential(

        nn.Linear(
            in_features,
            256,
        ),

        nn.ELU(),

        nn.Dropout(
            p=0.5
        ),

        nn.Linear(
            256,
            NUM_CLASSES,
        ),
    )

    return model


# ============================================================
# DeiT Base Distilled
# ============================================================

class DeiTClassifier(nn.Module):
    """
    DeiT Base Distilled classifier for CIFAR-10.

    Trainable parts:
        - Last Transformer block
        - Final LayerNorm
        - New CIFAR-10 classification head
    """

    def __init__(self):
        super().__init__()

        # ----------------------------------------------------
        # Load pretrained DeiT backbone
        # ----------------------------------------------------

        self.backbone = DeiTModel.from_pretrained(
            "facebook/deit-base-distilled-patch16-224",
            use_safetensors=True,
            add_pooling_layer=False,
        )

        # ----------------------------------------------------
        # Freeze complete pretrained backbone
        # ----------------------------------------------------

        freeze_model(self.backbone)

        # ----------------------------------------------------
        # Unfreeze last Transformer block
        # ----------------------------------------------------

        unfreeze_module(
            self.backbone.layers[-1]
        )

        # ----------------------------------------------------
        # Unfreeze final LayerNorm
        # ----------------------------------------------------

        unfreeze_module(
            self.backbone.layernorm
        )

        # ----------------------------------------------------
        # Hidden dimension of DeiT Base
        # ----------------------------------------------------

        hidden_size = self.backbone.config.hidden_size

        # ----------------------------------------------------
        # New CIFAR-10 classifier
        # ----------------------------------------------------

        self.classifier = nn.Sequential(
            nn.Linear(
                hidden_size,
                256,
            ),

            nn.ELU(),

            nn.Dropout(
                p=0.5
            ),

            nn.Linear(
                256,
                NUM_CLASSES,
            ),
        )

    def forward(self, pixel_values):
        """
        Forward pass.

        Token 0 -> CLS token
        Token 1 -> Distillation token
        """

        outputs = self.backbone(
            pixel_values=pixel_values
        )

        hidden_states = outputs.last_hidden_state

        # Classification token
        cls_token = hidden_states[:, 0]

        # Distillation token
        distillation_token = hidden_states[:, 1]

        # Combine both representations
        features = (
            cls_token + distillation_token
        ) / 2

        logits = self.classifier(
            features
        )

        return logits


def create_deit():
    """
    Create DeiT Base Distilled model.
    """

    model = DeiTClassifier()

    return model


# ============================================================
# Generic model creator
# ============================================================

def create_model(model_name):
    """
    Create a model using its name.

    Supported models:
        densenet201
        deit
    """

    model_name = model_name.lower()

    if model_name == "densenet201":

        return create_densenet201()

    elif model_name == "deit":

        return create_deit()

    else:

        raise ValueError(
            f"Unknown model: {model_name}. "
            "Available models: densenet201, deit"
        )


# ============================================================
# Debug / direct execution
# ============================================================

if __name__ == "__main__":

    print("\nCreating DenseNet201...\n")

    densenet_model = create_densenet201()

    print_parameter_summary(
        densenet_model,
        model_name="DenseNet201",
    )

    print("\nCreating DeiT Base Distilled...\n")

    deit_model = create_deit()

    print_parameter_summary(
        deit_model,
        model_name="DeiT Base Distilled",
    )