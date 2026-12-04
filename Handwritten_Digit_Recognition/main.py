import torch
from torchvision import datasets, transforms

# Convert images into tensors
transform = transforms.ToTensor()

# Download training dataset
train_data = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)

# Download testing dataset
test_data = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=transform
)

print("Training samples:", len(train_data))
print("Testing samples:", len(test_data))