# CIFAR-10 Image Classification: ResNet56 vs. Vision Transformer (ViT)

## Project Overview
This project explores and compares the performance of two prominent deep learning architectures—ResNet56 (a Convolutional Neural Network) and a Vision Transformer (ViT)—on the CIFAR-10 image classification dataset. The goal is to train both models from scratch and analyze their accuracy, training dynamics, and generalization capabilities.

## Dataset
The project utilizes the **CIFAR-10** dataset, which consists of 60,000 32x32 color images in 10 classes, with 6,000 images per class. There are 50,000 training images and 10,000 test images.

**Data Preprocessing:**
-   **Training Data:** Random cropping (32x32 with 4-pixel padding), random horizontal flips, conversion to PyTorch tensors, and normalization using the CIFAR-10 mean and standard deviation.
-   **Test Data:** Conversion to PyTorch tensors and normalization.

## Model Architectures

### 1. ResNet56 (Residual Network)
A custom implementation of ResNet56, a deep convolutional neural network known for its use of residual connections to enable the training of much deeper networks. The architecture consists of:
-   An initial convolutional layer.
-   Three layers of BasicBlocks, with 9 blocks in each layer, progressively increasing feature map dimensions and reducing spatial resolution.
-   Batch Normalization and ReLU activations throughout.
-   An average pooling layer and a final linear layer for classification.

### 2. Vision Transformer (ViT)
A Vision Transformer model implemented from scratch. ViT applies the Transformer architecture, originally designed for natural language processing, directly to image classification by treating image patches as sequences.
-   **Patch Embedding:** Input images are divided into 4x4 non-overlapping patches, flattened, and projected into a higher-dimensional embedding space.
-   **Positional Embeddings:** Learnable positional embeddings are added to patch embeddings to retain spatial information.
-   **Class Token:** A learnable \`[CLS]\` token is prepended to the sequence of patch embeddings, whose final representation is used for classification.
-   **Transformer Encoder:** Composed of 6 Transformer Encoder Layers, each with multi-head self-attention and a feed-forward network.
-   **MLP Head:** A linear layer that maps the \`[CLS]\` token's output to the 10 CIFAR-10 classes.

## Training Details
Both models were trained with the following parameters:
-   **Epochs:** 50
-   **Optimizer:** AdamW (with weight decay of 1e-4)
-   **Loss Function:** Cross-Entropy Loss
-   **Learning Rate Scheduler:** StepLR (step_size=30, gamma=0.1)
-   **Device:** CUDA (if available), otherwise CPU

**Specific Learning Rates:**
-   ResNet56: 1e-3
-   ViT: 1e-4

## Key Results and Comparison

| Aspect                     | ResNet56 (CNN)           | Vision Transformer (ViT)        | Comment                                  |
| :------------------------- | :----------------------- | :------------------------------ | :--------------------------------------- |
| **Architecture Type**      | Convolutional Neural Network | Transformer-based Attention         | —                                        |
| **Optimizer Used**         | AdamW (LR=1e-3)          | AdamW (LR=1e-4)                     | Stable training for both                 |
| **Scheduler**              | StepLR(30, 0.1)          | StepLR(30, 0.1)                     | Equalized learning dynamics              |
| **Final Test Accuracy**    | **≈90.06%**              | **≈79.79%**                         | ResNet clearly ahead (expected)          |
| **Training Accuracy**      | 97.30%                   | 83.95%                              | CNN converges faster and achieves higher training accuracy |
| **Overfitting Level**      | Mild                     | Minimal                             | ViT more regularized by nature           |
| **Training Stability**     | Very smooth              | Smooth, slightly slower convergence | Consistent with ViT behavior             |
| **Generalization**         | Excellent                | Good                                | CNN learns better inductive priors       |
| **Performance Bottleneck** | Overfitting              | Underfitting (data-limited)         | Classic ViT limitation on CIFAR-10       |

### Observations:
-   **ResNet56** achieved significantly higher test accuracy (approx. 90%) compared to the ViT (approx. 80%) on CIFAR-10 when trained from scratch.
-   The ResNet56 demonstrated strong generalization and efficient learning on this dataset, likely due to its inductive biases (e.g., locality, translation equivariance) that are well-suited for image data.
-   The Vision Transformer, while showing promising results, appears to underfit the CIFAR-10 dataset when trained from scratch without extensive pre-training or a very large dataset. This is a known characteristic of ViTs, which typically require more data to fully leverage their attention mechanisms.
-   The training curves indicated smoother and faster convergence for ResNet56.

## Conclusion
For smaller datasets like CIFAR-10, traditional CNNs such as ResNet56 continue to outperform Vision Transformers when both are trained from scratch. ViTs, despite their powerful attention mechanisms, typically necessitate larger datasets and/or pre-training to achieve competitive performance in computer vision tasks. This project highlights the trade-offs between inductive biases inherent in CNNs and the data-hungry nature of pure Transformer architectures for image recognition.
