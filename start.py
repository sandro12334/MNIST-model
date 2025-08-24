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

# Create Model class
class TinyVGG(nn.Module):
  def __init__(self, input_shape, hidden_units, output_shape):
    super().__init__()
    self.block1 = nn.Sequential(
      nn.Conv2d(in_channels=input_shape,
                out_channels=hidden_units,
                padding=0,
                kernel_size=2,
                stride=1),
      nn.ReLU(),
      nn.Conv2d(in_channels=hidden_units,
                out_channels=hidden_units,
                padding=0,
                kernel_size=2,
                stride=1),
      nn.ReLU(),
      nn.MaxPool2d(kernel_size=2,
                   stride=1)
    )

    self.classifer = nn.Sequential(
      nn.Flatten(),
      nn.Linear(in_features=hidden_units*25*25,
                out_features=output_shape)
    )

  def forward(self, x):
    return self.classifer(self.block1(x))
  
class_names = train_data.classes

# Set Model
model = TinyVGG(input_shape=1,
                hidden_units=10,
                output_shape=len(class_names))  