# CIFAR-10 CNN vs Vision Transformer Transfer Learning

This project compares the transfer-learning performance of a convolutional neural network and a Vision Transformer on the CIFAR-10 image-classification dataset.

The two evaluated models are:

- **DenseNet201** — CNN
- **DeiT Base Distilled** — Vision Transformer

Both models use ImageNet pretrained weights. During fine-tuning, most of each pretrained network is frozen and only the final block, final normalization layer, and the new CIFAR-10 classification head are trainable.

## Dataset

The project uses **CIFAR-10**, which contains 60,000 RGB images from 10 classes.

Experimental split:

| Split | Samples |
|---|---:|
| Train | 40,000 |
| Validation | 10,000 |
| Test | 10,000 |

The dataset is not included in the project archive.

Official CIFAR-10 page:

https://www.cs.toronto.edu/~kriz/cifar.html

Direct download of the Python version:

https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz

The dataset can also be downloaded automatically by `torchvision.datasets.CIFAR10`.

## Preprocessing

CIFAR-10 images are originally `32×32`. They are resized to `224×224` to match the input size expected by the pretrained models.

Training preprocessing:

- Resize to `224×224`
- Random horizontal flip
- Convert to tensor
- ImageNet normalization

Validation and test preprocessing:

- Resize to `224×224`
- Convert to tensor
- ImageNet normalization

## Pretrained Checkpoints

The best fine-tuned model checkpoints are available through the GitHub release.

| Model | Download |
|---|---|
| DenseNet201 | [Download `densenet201_best.pth`](https://github.com/MahyaMoeini/CIFAR-10-CNN-vs-Vision-Transformer-Transfer-Learning/releases/download/v1.0.0/densenet201_best.pth) |
| DeiT Base Distilled | [Download `deit_best.pth`](https://github.com/MahyaMoeini/CIFAR-10-CNN-vs-Vision-Transformer-Transfer-Learning/releases/download/v1.0.0/deit_best.pth) |

These checkpoints contain the best models selected according to validation accuracy.

## Fine-Tuning Strategy

### DenseNet201

The first three DenseNet blocks are frozen. The final DenseNet block, final normalization layer, and new classifier are trainable.

```text
Input
  ↓
Dense Blocks 1–3      Frozen
  ↓
Dense Block 4         Trainable
  ↓
Final Norm            Trainable
  ↓
CIFAR-10 Classifier   Trainable
  ↓
10 Classes
```

### DeiT Base Distilled

The first eleven Transformer blocks are frozen. The final Transformer block, final LayerNorm, and new classifier are trainable.

```text
Input Image
   ↓
Patch Embeddings
   ↓
Transformer Blocks 1–11   Frozen
   ↓
Transformer Block 12      Trainable
   ↓
Final LayerNorm           Trainable
   ↓
CIFAR-10 Classifier       Trainable
   ↓
10 Classes
```

For classification, the implementation combines the final representations of the **CLS token** and the **distillation token**.

## Training Configuration

- Loss: `CrossEntropyLoss`
- Optimizer: `Adam`
- Learning rate: `1e-4`
- Scheduler: `ReduceLROnPlateau`
- Best checkpoint criterion: highest validation accuracy
- Fine-tuning epochs used in the reported experiment: `3`

## Results

### Final Comparison

| Model | Best Validation Accuracy | Best Validation Loss | Test Accuracy | Test Loss |
|---|---:|---:|---:|---:|
| DenseNet201 | 93.16% | 0.2052 | 92.73% | 0.2154 |
| DeiT Base Distilled | **97.06%** | **0.0900** | **96.86%** | **0.1038** |

DeiT Base Distilled outperformed DenseNet201 by:

- **3.90 percentage points** on validation accuracy
- **4.13 percentage points** on test accuracy

The test results are consistent with the validation results and show a clear advantage for DeiT under the experimental setup used in this project.

## Training Curves

### Validation Accuracy

![Validation Accuracy](outputs/figures/validation_accuracy.png)

### Validation Loss

![Validation Loss](outputs/figures/validation_loss.png)

### Training Accuracy

![Training Accuracy](outputs/figures/train_accuracy.png)

### Training Loss

![Training Loss](outputs/figures/train_loss.png)

## Comparison with the Referenced Paper

The referenced paper reports the following validation accuracies:

| Model | Paper Validation Accuracy | Our Validation Accuracy |
|---|---:|---:|
| DenseNet201 | 94.757% | 93.16% |
| DeiT Base Distilled | 96.450% | **97.06%** |

The overall trend is consistent with the paper: the selected Vision Transformer achieves higher validation accuracy than DenseNet201 when only a limited final part of each pretrained model is fine-tuned.

Exact numerical differences are expected because the implementation may differ in dataset split, random seed, optimizer, classification head, pretrained checkpoint, framework version, and other training details.

## Analysis

DenseNet201 reached a validation accuracy of 93.16% and a test accuracy of 92.73%, showing that pretrained CNN features transfer effectively to CIFAR-10 even when most of the backbone is frozen.

DeiT Base Distilled achieved substantially stronger results, reaching 97.06% validation accuracy and 96.86% test accuracy. This suggests that, under the current experimental setup, the pretrained Transformer representations transferred more effectively to CIFAR-10 than the DenseNet201 representations.

An interesting observation occurred between epochs 2 and 3 of DeiT. Validation accuracy increased from 96.90% to 97.06%, while validation loss increased from 0.0900 to 0.1006. This is possible because accuracy only measures whether the predicted class is correct, while cross-entropy loss is also sensitive to the confidence of each prediction.

## Project Structure

```text
cifar10_cnn_vit_transfer_learning/
│
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   ├── visualize.py
│   └── check_env.py
│
├── outputs/
│   ├── checkpoints/
│   │   ├── densenet201_best.pth
│   │   └── deit_best.pth
│   └── figures/
│       ├── validation_accuracy.png
│       ├── validation_loss.png
│       ├── train_accuracy.png
│       └── train_loss.png
│
└── cifar10_cnn_vit_transfer_learning_report_best_models.ipynb
```

## Notebook

The notebook uses the saved **best checkpoints**.

It:

1. Loads the dataset and preprocessing pipeline.
2. Loads the saved checkpoint histories.
3. Displays the training and validation curves.
4. Evaluates the best DenseNet201 and DeiT checkpoints on the test set.
5. Compares the results.
6. Compares validation accuracy with the referenced paper.
7. Provides a final analysis.

## References

1. Touvron et al., **Training data-efficient image transformers & distillation through attention (DeiT)**  
   https://arxiv.org/abs/2012.12877

2. **Investigating Transfer Learning Capabilities of Vision Transformers and CNNs by Fine-Tuning a Single Trainable Block**  
   https://arxiv.org/abs/2110.05270

3. CIFAR-10 Dataset  
   https://www.cs.toronto.edu/~kriz/cifar.html
