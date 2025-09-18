import os
import torch

from pathlib import Path
from PIL import Image

from torch.utils.data import Dataset
from torchvision import transforms
from typing import Tuple, Dict, List

# 1. Get the class names using os.scandir to traverse a target directory
# 2. Raise an error if the class names arent found
# 3. Turn the class names into a dict and a list and retun them

data_path = Path("data/")
image_path = data_path / "pizza_steak_sushi"

train_dir = image_path / "train"
test_dir = image_path / "test"

target_directory = train_dir

def find_classes(directory: str) -> Tuple[list[str], Dict[str, int]]:
    """
        Finds the class folders in a target directory.
    """
    classes = sorted(entry.name for entry in os.scandir(directory) if entry.is_dir())

    if not classes:
        raise FileNotFoundError(f"Couldn't find any class folder in {directory}. Please check file structure.")

    class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
    return classes, class_to_idx

print(find_classes(target_directory))


# 1. Create a custom dataset class
class ImageFolderCustom(Dataset):
    def __init__(self, target_dir:str, transform=None) -> None:
       self.paths = list(Path(target_dir).glob("*/*.jpg"))
       self.transform = transform

       self.classes, self.class_to_idx = find_classes(target_dir)
    
    def load_image(self, index:int) -> Image.Image:
        image_path = self.paths[index]
        img = Image.open(image_path)
        return img
    
    def __len__(self) -> int:
        return len(self.paths)
    
    def __getitem__(self, index:int) -> Tuple[torch.Tensor, int]:
        """
            Returns a tuple of (image, label) where image is a transformed image and label is the class index.
        """
        img = self.load_image(index)
        class_name = self.paths[index].parent.stem
        class_index = self.class_to_idx[class_name]

        if self.transform:
            transformed_img = self.transform(img)
            return transformed_img, class_index
        else:
            return img, class_index