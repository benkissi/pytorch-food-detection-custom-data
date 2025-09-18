from xml.parsers.expat import model
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import ToTensor
from pathlib import Path

import requests
import zipfile
import os
import random
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from torchinfo import summary

from timeit import default_timer as timer


from helper_functions import walk_through_dir, plot_loss_curves, train_loop, print_train_time
from custom_dataset_loader import ImageFolderCustom



data_path = Path("data/")
image_path = data_path / "pizza_steak_sushi"

#if image folder doesn't exist, download it and prepare it
if image_path.is_dir():
    print(f"{image_path} directory exists.... Skipping download.")
else:
    print(f"{image_path} directory does not exist.... Making one...")
    image_path.mkdir(parents=True, exist_ok=True)

if not os.listdir(image_path):
    print(f"{image_path} is empty... Downloading data...")
    # Download the data
    with open (data_path / "pizza_steak_sushi.zip", "wb") as f:
        request = requests.get("https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi.zip")
        print("Downloading pizza, steak and sushi images...")
        f.write(request.content)

    # Unzip
    
    with zipfile.ZipFile(data_path / "pizza_steak_sushi.zip", "r") as zip_ref:
        print("unzipping pizza, steak and sushi images...")
        zip_ref.extractall(image_path)

# walk_through_dir(image_path)

train_dir = image_path / "train"
test_dir = image_path / "test"


## Visualize data
# random.seed(42)

## 1. Get all image paths data/pizza_steak_sushi

image_path_list = list(image_path.glob("*/*/*.jpg"))
# print(image_path_list)

## 2. Pick a random image path
random_image_path = random.choice(image_path_list)

## 3. Get image class from image path
image_class = random_image_path.parent.stem

## 4. Open image
img = Image.open(random_image_path)

## 5. Print metadata about image
print(f"Image path: {random_image_path}")
print(f"Image class: {image_class}")
print(f"Image height: {img.height}")
print(f"Image width: {img.width}")
print(f"Image format: {img.format}")
print(f"Image channels: {len(img.getbands())}")

# img.show()  # will open the default image viewer and display the image

img_as_array = np.array(img)
plt.figure(figsize=(10, 7))
plt.imshow(img_as_array)
plt.title(f"Image class: {image_class} | Image shape: {img_as_array.shape} -> [height, width, color_channels]")
plt.axis(False)
# plt.show()

# Transforming data into tensors
# 1. Turn data in tensors
# 2. Turn it into a `torch.utils.data.Dataset` and subsequently a `torch.utils.data.DataLoader`. Dataset and Dataloader

data_transform = transforms.Compose([
    transforms.Resize((64, 64)),  # Resize the image to 64x64
    transforms.RandomHorizontalFlip(p=0.5), # Flip the image horizontally with a probability of 0.5
    ToTensor(),  # Convert the image to a PyTorch tensor
])

data_transformed_img = data_transform(img)
print(f"Transformed image shape: {data_transformed_img.shape}")
print(f"Transformed image dtype: {data_transformed_img.dtype}")

# plot_transformed_images(image_path_list, data_transform, n=3, seed=42)

# Images can be loaded using torchvision.datasets.ImageFolder and transformed using torchvision.transforms.
train_data = datasets.ImageFolder(root=train_dir, transform=data_transform, target_transform=None)
test_data = datasets.ImageFolder(root=test_dir, transform=data_transform)

# print(train_data)
class_names = train_data.classes
class_dict = train_data.class_to_idx
print(class_names, class_dict)

print(len(train_data), len(test_data))

# Print transformed image info
img, label = train_data[0][0], train_data[0][1]
print(f"Image tensor:\n{img}")
print(f"Image shape: {img.shape}")
print(f"Image data type: {img.dtype}")
print(f"Image label: {label} ({class_names[label]})")
print(f"Label data type: {type(label)}")

print(os.cpu_count())
# Turn datasets into dataloaders
BATCH_SIZE = 1
train_dataloader = DataLoader(
    dataset=train_data,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_dataloader = DataLoader(
    dataset=test_data,
    batch_size=BATCH_SIZE,
    shuffle=False
)

img, label = next(iter(train_dataloader))
print(f"Image shape: {img.shape}")
print(f"Label shape: {label.shape}")

# Create a custom dataset using the custom dataset class
train_transforms = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor()
])
test_transforms = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

#test out custom image folder class
train_data_custom = ImageFolderCustom(target_dir=train_dir, transform=train_transforms)
test_data_custom = ImageFolderCustom(target_dir=test_dir, transform=test_transforms)
print(train_data_custom.classes)
print(len(train_data_custom), len(test_data_custom))

# display_random_images(train_data, n=5, classes=class_names, seed=None)
# display_random_images(train_data_custom, n=20, classes=class_names, seed=None)

device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32

train_dataloader_custom = DataLoader(
    dataset=train_data_custom,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_dataloader_custom = DataLoader(
    dataset=test_data_custom,
    batch_size=BATCH_SIZE,
    shuffle=False
)

img_custom, label_custom = next(iter(train_dataloader_custom))

print(f"Image shape: {img_custom.shape}")
print(f"Label shape: {label_custom.shape}")

# Data augmentation is the process of artificially adding diversity to your training data.
# in the case of image data, this may mean applying various transformations to your images
# such as flipping, rotating, cropping, adding noise etc.
# The goal of data augmentation is to help prevent overfitting and improve the model's ability
# to generalize to new data.

aug_train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.TrivialAugmentWide(num_magnitude_bins=31),  # apply the trivial augment data augmentation method
    transforms.ToTensor()
])

aug_test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# plot_transformed_images(image_path_list, aug_train_transforms, n=3, seed=None)

## Creating model_0
# Create simple transform for comparison
simple_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

train_transform_trivial = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.TrivialAugmentWide(num_magnitude_bins=31),
    transforms.ToTensor()
])

#load data with simple transform
train_data_simple = datasets.ImageFolder(root=train_dir, transform=simple_transform)
test_data_simple = datasets.ImageFolder(root=test_dir, transform=simple_transform)

# load data with augmented transform
train_data_augmented = datasets.ImageFolder(root=train_dir, transform=train_transform_trivial)

# turn into dataloaders

BATCH_SIZE = 32

train_dataloader_simple = DataLoader(
    dataset=train_data_simple,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_dataloader_simple = DataLoader(
    dataset=test_data_simple,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# add data augmentation to dataloader
train_dataloader_augmented = DataLoader(
    dataset=train_data_augmented,
    batch_size=BATCH_SIZE,
    shuffle=True
)

# Create tinyvgg model
class TinyVGG(nn.Module):
    """TinyVGG model for image classification."""
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int) -> None:
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(in_channels=input_shape, out_channels=hidden_units, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units, out_channels=hidden_units, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),# reduce the image size by half
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(in_channels=hidden_units, out_channels=hidden_units, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units, out_channels=hidden_units, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),# reduce the image size by half
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_units*13*13, out_features=output_shape)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_block_1(x)
        # print(x.shape)
        x = self.conv_block_2(x)
        # print(x.shape)
        x = self.classifier(x)
        # print(x.shape)
        return x # you can use operator fusion here instead
    
torch.manual_seed(42)
model_0 = TinyVGG(input_shape=3, hidden_units=10, output_shape=len(class_names)).to(device)

# Try a forward pass on a single image
image_batch, label_batch = next(iter(train_dataloader_simple))
# print(image_batch.shape, label_batch.shape)

model_0(image_batch.to(device))

summary(model_0, input_size=(1, 3, 64, 64))

torch.manual_seed(42)

NUM_EPOCHS = 20

# model_0 = TinyVGG(input_shape=3, hidden_units=10, output_shape=len(class_names)).to(device)

# Train and evaluate model
# loss_fn = nn.CrossEntropyLoss()
# optimizer = torch.optim.Adam(params=model_0.parameters(), lr=0.001)

# start_time = timer()
# results = train_loop(
#     model=model_0,
#     train_data_loader=train_dataloader_simple,
#     test_data_loader=test_dataloader_simple,
#     optimizer=optimizer,
#     loss_fn=loss_fn,
#     epochs=NUM_EPOCHS,
#     device=device
# )
# end_time = timer()

# print_train_time(start=start_time, end=end_time, device=device)
# # print(results)

# plot_loss_curves(results)

# Evaluate on augmented data
torch.manual_seed(42)
model_1 = TinyVGG(input_shape=3, hidden_units=10, output_shape=len(class_names)).to(device)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(params=model_1.parameters(), lr=0.001)


# Train and evaluate model
start_time = timer()
model_1_results = train_loop(
    model=model_1,
    train_data_loader=train_dataloader_augmented,
    test_data_loader=test_dataloader_simple,
    optimizer=optimizer,
    loss_fn=loss_fn,
    epochs=NUM_EPOCHS,
    device=device
)
end_time = timer()
print_train_time(start=start_time, end=end_time, device=device)
# print(results_1)
plot_loss_curves(model_1_results)



