# Import Torch
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

# Import TorchVision
import torchvision
from torchvision import datasets, transforms

# Import other useful modules
import os
from PIL import Image 

# Set image transformer
simple_transform = transforms.Compose([
  transforms.Resize(28),
  transforms.ToTensor()
])

# Get MNIST DATA
train_data = datasets.MNIST(root='data',
                            train=True,
                            transform=simple_transform,
                            target_transform=None,
                            download=True)

test_data = datasets.MNIST(root='data',
                           train=False,
                           transform=simple_transform,
                           target_transform=None,
                           download=True)

# Set hyperparameter(s) (for DataLoaders)
BATCH_SIZE = 32

# Create DataLoaders
train_dataloader = DataLoader(dataset=train_data,
                              batch_size=BATCH_SIZE,
                              shuffle=True)

test_dataloader = DataLoader(dataset=test_data,
                             batch_size=BATCH_SIZE,
                             shuffle=False)