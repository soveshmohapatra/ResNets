import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """
    Implements a basic Residual Block with identity skip connection.
    The core building block of ResNet architectures.
    """
    expansion = 1  # Output channels = in_channels * expansion
    
    def __init__(self, in_channels: int, out_channels: int, 
                 stride: int = 1, downsample: nn.Module = None):
        super().__init__()
        
        # Two 3x3 convolution layers
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, 
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Skip connection (may need downsampling if dimensions change)
        self.downsample = downsample
        self.stride = stride
    
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, in_channels, H, W)
        Returns:
            Output tensor with skip connection added
        """
        identity = x
        
        # First convolution block
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        
        # Second convolution block (no activation yet)
        out = self.conv2(out)
        out = self.bn2(out)
        
        # Apply downsampling to identity if needed
        if self.downsample is not None:
            identity = self.downsample(x)
        
        # Add skip connection and apply activation
        out += identity
        out = F.relu(out)
        
        return out


class BottleneckBlock(nn.Module):
    """
    Implements a Bottleneck Residual Block (1x1 -> 3x3 -> 1x1).
    Used in deeper ResNet variants (ResNet-50, 101, 152).
    """
    expansion = 4  # Output channels = in_channels * expansion
    
    def __init__(self, in_channels: int, out_channels: int, 
                 stride: int = 1, downsample: nn.Module = None):
        super().__init__()
        
        # 1x1 convolution: reduce channels
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                               stride=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        # 3x3 convolution: process at reduced channels
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # 1x1 convolution: restore channels
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, 
                               kernel_size=1, stride=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        
        # Skip connection
        self.downsample = downsample
        self.stride = stride
    
    def forward(self, x):
        identity = x
        
        # 1x1 conv
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        
        # 3x3 conv
        out = self.conv2(out)
        out = self.bn2(out)
        out = F.relu(out)
        
        # 1x1 conv
        out = self.conv3(out)
        out = self.bn3(out)
        
        # Apply downsampling if needed
        if self.downsample is not None:
            identity = self.downsample(x)
        
        # Add skip connection
        out += identity
        out = F.relu(out)
        
        return out


class BasicBlock(nn.Module):
    """
    Alternative implementation of basic residual block.
    Uses pre-activation style (BN + ReLU before conv).
    """
    def __init__(self, in_channels: int, out_channels: int, 
                 stride: int = 1, downsample: nn.Module = None):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, 
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.downsample = downsample
        self.stride = stride
    
    def forward(self, x):
        identity = x
        
        # Pre-activation style
        out = self.bn1(x)
        out = F.relu(out)
        out = self.conv1(out)
        
        out = self.bn2(out)
        out = F.relu(out)
        out = self.conv2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        
        return out
