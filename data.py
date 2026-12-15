"""Wood-46 input transforms and synthetic image degradations."""
import random
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset
from torchvision import datasets, transforms

IMG_SIZE = 224
PERTURBATIONS = ["clean", "blur", "brightness", "occlusion", "dust", "combined"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class TransformSubset(Dataset):
    def __init__(self, base_dataset: datasets.ImageFolder, indices: list[int], transform: Callable):
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        sample_index = self.indices[idx]
        path, label = self.base_dataset.samples[sample_index]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label, Path(path).relative_to(self.base_dataset.root).as_posix()


class PerturbedDataset(Dataset):
    def __init__(self, base_dataset: datasets.ImageFolder, indices: list[int], mode: str, seed: int):
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.mode = mode
        self.seed = seed
        self.final_transform = transforms.Compose(
            [
                transforms.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        sample_index = self.indices[idx]
        path, label = self.base_dataset.samples[sample_index]
        img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        if self.mode != "clean":
            rng = random.Random(self.seed * 1000003 + sample_index * 9176 + idx)
            np_rng = np.random.default_rng(self.seed * 1000003 + sample_index)
            img = apply_perturbation(img, self.mode, rng, np_rng)
        return self.final_transform(img), label, Path(path).relative_to(self.base_dataset.root).as_posix()


def train_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
        ]
    )


def odia_tensor(tensor_img: torch.Tensor, rng: random.Random, np_rng: np.random.Generator) -> torch.Tensor:
    """ODIA recipe used for training, applied before ImageNet normalization."""
    img = transforms.ToPILImage()(tensor_img)

    if rng.random() < 0.70:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.5, 3.0)))

    if rng.random() < 0.70:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.5, 2.0))

    if rng.random() < 0.70:
        arr = np.array(img)
        h, w, _ = arr.shape
        block_size = min(50, h - 1, w - 1)
        if block_size > 0:
            x = rng.randint(0, w - block_size)
            y = rng.randint(0, h - block_size)
            arr[y : y + block_size, x : x + block_size, :] = 0
        img = Image.fromarray(arr)

    if rng.random() < 0.40:
        arr = np.array(img)
        mask_black = np_rng.random(arr.shape[:2]) < 0.01
        mask_white = np_rng.random(arr.shape[:2]) > 0.99
        arr[mask_black] = 0
        arr[mask_white] = 255
        img = Image.fromarray(arr)

    return transforms.ToTensor()(img)


def apply_perturbation(img: Image.Image, mode: str, rng: random.Random, np_rng: np.random.Generator) -> Image.Image:
    if mode == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=2.5))
    if mode == "brightness":
        factor = rng.choice([0.35, 1.8])
        return ImageEnhance.Brightness(img).enhance(factor)
    if mode == "occlusion":
        arr = np.array(img)
        h, w, _ = arr.shape
        block = int(min(h, w) * 0.28)
        for _ in range(2):
            x = rng.randint(0, w - block)
            y = rng.randint(0, h - block)
            arr[y : y + block, x : x + block, :] = 0
        return Image.fromarray(arr)
    if mode == "dust":
        arr = np.array(img)
        black = np_rng.random(arr.shape[:2]) < 0.04
        white = np_rng.random(arr.shape[:2]) > 0.96
        arr[black] = 0
        arr[white] = 255
        return Image.fromarray(arr)
    if mode == "combined":
        img = apply_perturbation(img, "blur", rng, np_rng)
        img = apply_perturbation(img, "brightness", rng, np_rng)
        img = apply_perturbation(img, "occlusion", rng, np_rng)
        img = apply_perturbation(img, "dust", rng, np_rng)
        return img
    raise ValueError(f"Unknown perturbation mode: {mode}")


def normalize_batch(images: torch.Tensor) -> torch.Tensor:
    norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    return norm(images)
