import torch
import torch.nn as nn
import torch.nn.functional as F
from residual import ResidualBlock, BottleneckBlock


class ResNet(nn.Module):
    """
    Generic ResNet architecture.
    Configurable depth through the blocks_per_layer parameter.
    """
    def __init__(self, block: nn.Module, blocks_per_layer: list, 
                 num_classes: int = 1000, in_channels: int = 3,
                 initial_channels: int = 64):
        super().__init__()
        
        self.in_channels = initial_channels
        self.num_classes = num_classes
        
        # Initial convolution layer
        self.conv1 = nn.Conv2d(in_channels, initial_channels, kernel_size=7, 
                               stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(initial_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Residual layers
        self.layer1 = self._make_layer(block, initial_channels, blocks_per_layer[0], stride=1)
        self.layer2 = self._make_layer(block, initial_channels * 2, blocks_per_layer[1], stride=2)
        self.layer3 = self._make_layer(block, initial_channels * 4, blocks_per_layer[2], stride=2)
        self.layer4 = self._make_layer(block, initial_channels * 8, blocks_per_layer[3], stride=2)
        
        # Global average pooling and classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(initial_channels * 8 * block.expansion, num_classes)
        
        # Initialize weights
        self._initialize_weights()
    
    def _make_layer(self, block: nn.Module, out_channels: int, 
                    num_blocks: int, stride: int) -> nn.Sequential:
        """Create a layer with residual blocks."""
        downsample = None
        
        # Create downsampling for skip connection if needed
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion, 
                         kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion),
            )
        
        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        
        self.in_channels = out_channels * block.expansion
        
        for _ in range(1, num_blocks):
            layers.append(block(self.in_channels, out_channels))
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        """Initialize weights using He initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Initial conv + pool
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # Residual layers
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # Global average pooling
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        
        # Classification
        x = self.fc(x)
        
        return x


def ResNet18(num_classes: int = 1000, in_channels: int = 3) -> ResNet:
    """ResNet-18: Basic block with [2, 2, 2, 2] configuration."""
    return ResNet(ResidualBlock, [2, 2, 2, 2], num_classes, in_channels)


def ResNet34(num_classes: int = 1000, in_channels: int = 3) -> ResNet:
    """ResNet-34: Basic block with [3, 4, 6, 3] configuration."""
    return ResNet(ResidualBlock, [3, 4, 6, 3], num_classes, in_channels)


def ResNet50(num_classes: int = 1000, in_channels: int = 3) -> ResNet:
    """ResNet-50: Bottleneck block with [3, 4, 6, 3] configuration."""
    return ResNet(BottleneckBlock, [3, 4, 6, 3], num_classes, in_channels)


def ResNet101(num_classes: int = 1000, in_channels: int = 3) -> ResNet:
    """ResNet-101: Bottleneck block with [3, 4, 23, 3] configuration."""
    return ResNet(BottleneckBlock, [3, 4, 23, 3], num_classes, in_channels)


def ResNet152(num_classes: int = 1000, in_channels: int = 3) -> ResNet:
    """ResNet-152: Bottleneck block with [3, 8, 36, 3] configuration."""
    return ResNet(BottleneckBlock, [3, 8, 36, 3], num_classes, in_channels)


class SmallResNet(nn.Module):
    """
    A smaller ResNet variant for CIFAR-10 and similar datasets.
    Uses 3x3 convolutions from the start (no 7x7 initial conv).
    """
    def __init__(self, block: nn.Module, blocks_per_layer: list, 
                 num_classes: int = 10, in_channels: int = 3,
                 initial_channels: int = 16):
        super().__init__()
        
        self.in_channels = initial_channels
        
        # Initial convolution (no maxpool for small images)
        self.conv1 = nn.Conv2d(in_channels, initial_channels, kernel_size=3, 
                               stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(initial_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # Residual layers
        self.layer1 = self._make_layer(block, initial_channels, blocks_per_layer[0], stride=1)
        self.layer2 = self._make_layer(block, initial_channels * 2, blocks_per_layer[1], stride=2)
        self.layer3 = self._make_layer(block, initial_channels * 4, blocks_per_layer[2], stride=2)
        
        # Global average pooling and classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(initial_channels * 4 * block.expansion, num_classes)
        
        self._initialize_weights()
    
    def _make_layer(self, block: nn.Module, out_channels: int, 
                    num_blocks: int, stride: int) -> nn.Sequential:
        downsample = None
        
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion, 
                         kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion),
            )
        
        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        
        self.in_channels = out_channels * block.expansion
        
        for _ in range(1, num_blocks):
            layers.append(block(self.in_channels, out_channels))
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x


def SmallResNet18(num_classes: int = 10, in_channels: int = 3) -> SmallResNet:
    """Small ResNet-18 for CIFAR-10."""
    return SmallResNet(ResidualBlock, [2, 2, 2], num_classes, in_channels)


def SmallResNet34(num_classes: int = 10, in_channels: int = 3) -> SmallResNet:
    """Small ResNet-34 for CIFAR-10."""
    return SmallResNet(ResidualBlock, [3, 4, 6], num_classes, in_channels)
