import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

CLASSES = ['scratch', 'dent', 'crack', 'lamp broken', 'glass shatter', 'tire flat']
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def letterbox(img: Image.Image, size: int = 640, color=(114, 114, 114)) -> Image.Image:
    w, h = img.size
    r = size / max(w, h)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = img.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new('RGB', (size, size), color)
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return canvas


class CarDDDataset(Dataset):
    def __init__(self, root: str, split: str = 'train', img_size: int = 640):
        self.root = Path(root)
        self.split = split
        self.img_size = img_size

        ann_path = self.root / 'annotations' / f'instances_{split}2017.json'
        with open(ann_path) as f:
            coco = json.load(f)

        cat_id_to_name = {c['id']: c['name'] for c in coco['categories']}
        for n in cat_id_to_name.values():
            if n not in CLASS_TO_IDX:
                raise ValueError(f'unexpected class in annotations: {n!r}')

        img_id_to_file = {im['id']: im['file_name'] for im in coco['images']}
        img_id_to_labels: dict[int, set[str]] = {im['id']: set() for im in coco['images']}
        for a in coco['annotations']:
            img_id_to_labels[a['image_id']].add(cat_id_to_name[a['category_id']])

        img_dir = self.root / f'{split}2017'
        self.samples: list[tuple[Path, set[str]]] = []
        for img_id, fname in img_id_to_file.items():
            labels = img_id_to_labels[img_id]
            if not labels:
                continue
            self.samples.append((img_dir / fname, labels))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        path, labels = self.samples[i]
        img = Image.open(path).convert('RGB')
        img = letterbox(img, self.img_size)

        arr = np.array(img, dtype=np.float32) / 255.0
        arr = arr.transpose(2, 0, 1)
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(arr)

        y = torch.zeros(len(CLASSES), dtype=torch.float32)
        for lbl in labels:
            y[CLASS_TO_IDX[lbl]] = 1.0

        return x, y
