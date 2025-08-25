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
import matplotlib.pyplot as plt

device = 'cuda' if torch.cuda.is_available() else 'cpu'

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
                output_shape=len(class_names)).to(device)

# Define Optimizer and Loss Function
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

# Accuracy function
def get_accuracy(y_pred_labels, y_true):
    return (y_pred_labels == y_true).float().mean().item()

# Train Function
def train(model, dataloader, loss_func, accuracy_func, optimizer, device=device):
  """ Trains given model with given dataloader """
  loss, acc = 0, 0

  for X, y in iter(dataloader):
    # Model to train mode & X, y to device
    model.train()
    X, y = X.to(device), y.to(device)

    # Forward pass
    y_logits = model(X)
    y_labels = torch.argmax(y_logits, dim=1)

    # Get accuracy
    acc += accuracy_func(y_labels, y)

    # Get Loss (How bad or model is) 
    train_loss = loss_func(y_logits, y)
    loss += train_loss

    # Set all optimizer to zero to not add up last updated optimizers with newers
    optimizer.zero_grad()

    # Backpropagation (get every parameters gradient)
    train_loss.backward()

    # optimize parameters (using that gradients)
    optimizer.step()
  
  loss /= len(dataloader)
  acc /= len(dataloader)
  return loss, acc

# Test Function
def test(model, dataloader, loss_func, accuracy_func, device=device):
  """ Tests given model with given dataloader """
  loss, acc = 0, 0
  for X, y in iter(dataloader):
    # Model to eval mode and X, y to device
    model.eval()
    X, y = X.to(device), y.to(device)

    # Forward pass
    y_logits = model(X)
    y_labels = torch.argmax(y_logits, dim=1)

    # Get accuracy
    acc += accuracy_func(y_labels, y)

    # get loss
    loss += loss_func(y_logits, y)

  loss /= len(dataloader)
  acc /= len(dataloader)
  return loss, acc

# Train Loop Function
def loop(model, train_dataloader, test_dataloader, loss_func, accuracy_func, optimizer, epochs:int, device=device):
  """ Creates train loop """

  results = {
    "train_loss": [],
    "train_acc": [],
    "test_loss": [],
    "test_acc": []
  }

  for epoch in range(epochs):
    print(f"Epoch: {epoch + 1}")

    train_loss, train_acc = train(model, train_dataloader, loss_func, accuracy_func, optimizer, device)
    test_loss, test_acc = test(model, test_dataloader,loss_func, accuracy_func, device)

    results['train_loss'].append(train_loss)
    results['train_acc'].append(train_acc)
    results['test_loss'].append(test_loss)
    results['test_acc'].append(test_acc)
    
    print(f"Train Loss: {train_loss:.2f} | Train Acc: {train_acc*100:.2f}%\nTest Loss: {test_loss:.2f} | Test Acc: {test_acc*100:.2f}%")

  return results

# Save and Load Model
model_path = '/Users/tsiko/Desktop/practiceTorch/mnist_model.pth'

if os.path.exists(model_path):
  print(f"Loading Model...\npath: {model_path}")
  # Load Model
  model.load_state_dict(torch.load(model_path, weights_only=True))

else:
  print(f"Training Model...")
  results = loop(model, train_dataloader, test_dataloader, loss_fn, get_accuracy, optimizer, 5, device)

  # Save model
  torch.save(model.state_dict(), model_path)
  print(f"Model has been saved")

# Predict on first dataloader
model.eval()
with torch.inference_mode():
  X, y = next(iter(train_dataloader))
  y_pred = model(X).argmax(dim=1)

# Visualize some data
cols = 3
rows = 3

plt.figure(figsize=(7, 5))
for i in range(cols*rows):
  plt.subplot(rows, cols, i+1)
  plt.title(f"Real: {class_names[y[i]]}\nPredicted: {class_names[y_pred[i]]}")
  plt.imshow(X[i].permute(1,2,0), cmap='gray')
  plt.axis("off")

plt.tight_layout()
plt.show()