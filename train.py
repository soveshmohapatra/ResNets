import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
import numpy as np
import logging
from resnet import ResNet18, SmallResNet18, ResNet50

# Setup logging
logging.basicConfig(
    filename='train.log',
    filemode='w',
    format='%(asctime)s - %(levelname)s - %(message)s',
    level=logging.INFO
)

logger = logging.getLogger(__name__)


def load_cifar10(batch_size: int = 128, subset_size: int = None):
    """Load CIFAR-10 dataset with data augmentation.
    
    Args:
        batch_size: Batch size for data loaders.
        subset_size: If set, use only this many training samples (test uses subset_size//5).
    """
    # Training transforms with augmentation
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), 
                           (0.2470, 0.2435, 0.2616)),
    ])
    
    # Test transforms (no augmentation)
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), 
                           (0.2470, 0.2435, 0.2616)),
    ])
    
    train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, 
                                     transform=train_transform)
    test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, 
                                    transform=test_transform)
    
    # Use a subset for faster CPU training
    if subset_size is not None:
        train_indices = torch.randperm(len(train_dataset))[:subset_size]
        test_indices = torch.randperm(len(test_dataset))[:subset_size // 5]
        train_dataset = Subset(train_dataset, train_indices)
        test_dataset = Subset(test_dataset, test_indices)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                             num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, 
                            num_workers=0)
    
    return train_loader, test_loader


def load_mnist(batch_size: int = 128):
    """Load MNIST dataset for simpler experiments."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, 
                                   transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, 
                                  transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)
    
    avg_loss = total_loss / len(train_loader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy


def evaluate(model, test_loader, criterion, device):
    """Evaluate model on test set."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            total_loss += criterion(output, target).item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
    
    avg_loss = total_loss / len(test_loader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy


def visualize_residual_connection(model, device):
    """Visualize the effect of residual connections."""
    model.eval()
    
    # Create a sample input
    x = torch.randn(1, 3, 32, 32).to(device)
    
    # Track activations through layers
    activations = {
        'input': x.cpu().numpy().mean(axis=(0, 1)),  # Average over batch and channels
    }
    
    # Forward hook to capture layer outputs
    def make_hook(name):
        def hook(module, input, output):
            activations[name] = output.cpu().numpy().mean(axis=(0, 1))
        return hook
    
    # Register hooks
    hooks = []
    layer_names = ['layer1', 'layer2', 'layer3', 'layer4']
    
    for name in layer_names:
        if hasattr(model, name):
            layer = getattr(model, name)
            hook = layer.register_forward_hook(make_hook(name))
            hooks.append(hook)
    
    # Forward pass
    with torch.no_grad():
        _ = model(x)
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    # Plot activation statistics
    fig, ax = plt.subplots(figsize=(10, 6))
    
    layer_names = list(activations.keys())
    activation_means = [activations[name].mean() for name in layer_names]
    activation_stds = [activations[name].std() for name in layer_names]
    
    x_pos = np.arange(len(layer_names))
    
    ax.bar(x_pos, activation_means, yerr=activation_stds, capsize=5, alpha=0.7)
    ax.set_xlabel('Layer')
    ax.set_ylabel('Mean Activation')
    ax.set_title('Activation Statistics Through ResNet Layers')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(layer_names, rotation=45)
    
    plt.tight_layout()
    plt.savefig('activations.png', dpi=300)
    plt.close()
    logger.info("Saved activation visualization to activations.png")


def visualize_feature_maps(model, test_loader, device, num_maps: int = 8):
    """Visualize feature maps from early layers."""
    model.eval()
    
    # Get a sample image
    data, target = next(iter(test_loader))
    data = data[:1].to(device)
    
    # Forward hook to capture first layer output
    first_layer_output = None
    
    def hook(module, input, output):
        nonlocal first_layer_output
        first_layer_output = output.cpu().numpy()
    
    # Register hook on first residual block
    hook = model.layer1[0].register_forward_hook(hook)
    
    with torch.no_grad():
        _ = model(data)
    
    hook.remove()
    
    if first_layer_output is not None:
        # Select subset of feature maps
        num_maps = min(num_maps, first_layer_output.shape[1])
        
        fig, axes = plt.subplots(2, num_maps // 2, figsize=(12, 3))
        
        for i, ax in enumerate(axes.flat):
            if i < num_maps:
                ax.imshow(first_layer_output[0, i], cmap='viridis')
                ax.set_title(f'Map {i+1}')
                ax.axis('off')
        
        plt.tight_layout()
        plt.savefig('feature_maps.png', dpi=300)
        plt.close()
        logger.info("Saved feature map visualization to feature_maps.png")


def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Hyperparameters
    BATCH_SIZE = 128
    EPOCHS = 30
    LR = 0.1
    
    # Load data
    logger.info("Loading CIFAR-10 dataset...")
    train_loader, test_loader = load_cifar10(BATCH_SIZE, subset_size=5000)
    
    # Initialize model
    model = SmallResNet18(num_classes=10, in_channels=3).to(device)
    
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model created with {num_params:,} parameters")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[15, 25], gamma=0.1)
    
    # Training history
    train_losses = []
    test_losses = []
    train_accuracies = []
    test_accuracies = []
    
    logger.info("Starting training...")
    
    for epoch in range(1, EPOCHS + 1):
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        
        # Evaluate
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        test_losses.append(test_loss)
        test_accuracies.append(test_acc)
        
        # Update learning rate
        scheduler.step()
        
        # Log progress
        logger.info(f"Epoch {epoch}/{EPOCHS} | "
                   f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                   f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")
        
        print(f"Epoch {epoch}/{EPOCHS} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")
    
    # Plot training curves
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss', color='blue')
    plt.plot(test_losses, label='Test Loss', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('ResNet Training Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label='Train Accuracy', color='blue')
    plt.plot(test_accuracies, label='Test Accuracy', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('ResNet Classification Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300)
    plt.close()
    logger.info("Saved training curves to training_curves.png")
    
    # Visualize
    visualize_residual_connection(model, device)
    visualize_feature_maps(model, test_loader, device)
    
    logger.info("Training complete. Artifacts saved: train.log, training_curves.png, activations.png, feature_maps.png")
    print("Training complete. Artifacts saved: train.log, training_curves.png, activations.png, feature_maps.png")


if __name__ == '__main__':
    train()
