# ResNets from Scratch

Part of the "Build in Public" series deconstructing core AI architectures from first principles in pure PyTorch.

This project implements Residual Networks (ResNets) from the ground up—the architecture that introduced skip connections and enabled training of networks with hundreds of layers.

## Structure

*   `residual.py`: The core building blocks (ResidualBlock, BottleneckBlock, BasicBlock) with identity skip connections.
*   `resnet.py`: Complete ResNet architectures including ResNet-18/34/50/101/152 and SmallResNet variants for CIFAR-10.
*   `train.py`: Training loop for CIFAR-10 image classification, along with visualization code to inspect activations and feature maps.

## Running the Code

1.  Make sure you have PyTorch, torchvision, NumPy, and Matplotlib installed.
2.  Run the training script (trains on CIFAR-10 with data augmentation):
    ```bash
    python train.py
    ```
    This will train the ResNet for 50 epochs.
3.  Upon completion, it saves:
    *   `train.log`: Training progression with loss and accuracy metrics.
    *   `training_curves.png`: Learning curves showing train/test loss and accuracy over epochs.
    *   `activations.png`: Visualization of activation statistics through network layers.
    *   `feature_maps.png`: Feature map activations from early residual blocks.

## The Series

*   **Part 1: The Math of Residual Learning** — Understanding the degradation problem, identity skip connections, and why deeper networks should work.
*   **Part 2: Pure PyTorch Implementation** — Building residual blocks, bottleneck blocks, and complete ResNet architectures from scratch.
*   **Part 3: Training and Analyzing Deep Networks** — Benchmarking on CIFAR-10 and visualizing how skip connections enable gradient flow.
