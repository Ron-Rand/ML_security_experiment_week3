import torch
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

DATA_DIR = "/home/sharifm/teaching/mlsec-0368-3423/ronrand/week3/data"

IMAGENETTE_WNID_TO_IMAGENET = {
    'n01440764': 0,
    'n02102040': 217,
    'n02979186': 482,
    'n03000684': 491,
    'n03028079': 497,
    'n03394916': 566,
    'n03417042': 569,
    'n03425413': 571,
    'n03445777': 574,
    'n03888257': 701,
}

IMAGEWOOF_WNID_TO_IMAGENET = {
    'n02086240': 155,
    'n02087394': 159,
    'n02088364': 162,
    'n02089973': 167,
    'n02093754': 176,
    'n02096294': 185,
    'n02099601': 207,
    'n02105641': 229,
    'n02111889': 248,
    'n02115641': 273,
}

def get_dataset(name, n_samples=200):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    if name == "imagenette":
        dataset = datasets.ImageFolder(
            root=f"{DATA_DIR}/imagenette2-320/val",
            transform=transform
        )
        wnid_to_imagenet = IMAGENETTE_WNID_TO_IMAGENET
    elif name == "imagewoof":
        dataset = datasets.ImageFolder(
            root=f"{DATA_DIR}/imagewoof2-320/val",
            transform=transform
        )
        wnid_to_imagenet = IMAGEWOOF_WNID_TO_IMAGENET
    else:
        raise ValueError(f"Unknown dataset: {name}")

    n_classes = len(dataset.classes)
    label_map = {
        folder_idx: wnid_to_imagenet[wnid]
        for wnid, folder_idx in dataset.class_to_idx.items()
    }

    # sample evenly across classes, at least 1 per class
    per_class = max(1, n_samples // n_classes)
    indices = []
    for class_idx in range(n_classes):
        class_indices = [i for i, (_, label) in enumerate(dataset.samples)
                        if label == class_idx]
        indices.extend(class_indices[:per_class])

    # trim to exact n_samples if needed
    indices = indices[:n_samples]

    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=1, shuffle=False)
    return loader, n_classes, label_map

DATASETS = ["imagenette", "imagewoof"]

if __name__ == "__main__":
    for name in DATASETS:
        loader, n_classes, label_map = get_dataset(name, n_samples=200)
        all_labels = [y.item() for _, y in loader]
        print(f"{name}: {len(loader)} images, {n_classes} classes, "
              f"labels present: {sorted(set(all_labels))}")
