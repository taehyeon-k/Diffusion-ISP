import argparse
import csv
import json
import os
from dataclasses import dataclass
from typing import List, Dict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import (
    swin_t,
    swin_s,
    swin_b,
    Swin_T_Weights,
    Swin_S_Weights,
    Swin_B_Weights,
)
from PIL import Image


CONFIG = {
    "train_csv": "/workspace/datasets/fivecam/data/csv/train.csv",
    "val_csv": "/workspace/datasets/fivecam/data/csv/test.csv",
    "label_column": "raw_device",
    "model": "swin_b",
    "img_size": 512,
    "batch_size": 64,
    "epochs": 20,
    "lr": 1e-4,
    "weight_decay": 0.05,
    "num_workers": 6,
    "output_dir": "/workspace/flux/classifier/ckpt",
    "no_pretrained": False,
    "no_imagenet_stats": False,
    "gamma_encoding": True,
    "seed": 42,
}


MODEL_REGISTRY = {
    "swin_t": (swin_t, Swin_T_Weights.DEFAULT),
    "swin_s": (swin_s, Swin_S_Weights.DEFAULT),
    "swin_b": (swin_b, Swin_B_Weights.DEFAULT),
}


@dataclass
class Sample:
    path: str
    label: int


class FiveCamXYZDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        label_map: Dict[str, int],
        label_column: str,
        transform=None,
    ):
        self.samples: List[Sample] = []
        self.label_map = label_map
        self.transform = transform

        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = row["xyz_path"]
                label_name = row[label_column]
                if label_name not in label_map:
                    continue
                self.samples.append(Sample(img_path, label_map[label_name]))

        if len(self.samples) == 0:
            raise RuntimeError(f"No samples found in {csv_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        img = Image.open(sample.path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, sample.label


def build_label_map(csv_path: str, label_column: str) -> Dict[str, int]:
    labels = set()
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels.add(row[label_column])
    labels = sorted(labels)
    return {name: i for i, name in enumerate(labels)}


def build_transforms(img_size: int, use_imagenet_stats: bool, gamma_encoding: bool):
    if gamma_encoding:
        use_imagenet_stats = False

    if use_imagenet_stats:
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
    else:
        mean = [0.5, 0.5, 0.5]
        std = [0.5, 0.5, 0.5]
    ops = [
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]
    if gamma_encoding:
        ops.append(
            transforms.Lambda(
                lambda t: (torch.pow(((t + 1) / 2).clamp(0, 1) + 1e-6, 1 / 2.2) - 0.5) * 2.0
            )
        )
    return transforms.Compose(ops)


def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()


def train_one_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    running_loss = 0.0
    running_acc = 0.0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=scaler is not None):
            outputs = model(images)
            loss = criterion(outputs, labels)

        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        running_loss += loss.item()
        running_acc += accuracy(outputs.detach(), labels)

    return running_loss / len(loader), running_acc / len(loader)


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_acc = 0.0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            running_acc += accuracy(outputs, labels)

    return running_loss / len(loader), running_acc / len(loader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", default=CONFIG["train_csv"])
    parser.add_argument("--val_csv", default=CONFIG["val_csv"])
    parser.add_argument("--label_column", default=CONFIG["label_column"])
    parser.add_argument("--model", default=CONFIG["model"], choices=MODEL_REGISTRY.keys())
    parser.add_argument("--img_size", type=int, default=CONFIG["img_size"])
    parser.add_argument("--batch_size", type=int, default=CONFIG["batch_size"])
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    parser.add_argument("--lr", type=float, default=CONFIG["lr"])
    parser.add_argument("--weight_decay", type=float, default=CONFIG["weight_decay"])
    parser.add_argument("--num_workers", type=int, default=CONFIG["num_workers"])
    parser.add_argument("--output_dir", default=CONFIG["output_dir"])
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--no_imagenet_stats", action="store_true")
    parser.add_argument("--gamma_encoding", action="store_true")
    parser.add_argument("--seed", type=int, default=CONFIG["seed"])
    parser.set_defaults(
        no_pretrained=CONFIG["no_pretrained"],
        no_imagenet_stats=CONFIG["no_imagenet_stats"],
        gamma_encoding=CONFIG["gamma_encoding"],
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    label_map = build_label_map(args.train_csv, args.label_column)
    with open(os.path.join(args.output_dir, "label_map.json"), "w") as f:
        json.dump(label_map, f, indent=2)

    transform = build_transforms(
        args.img_size,
        use_imagenet_stats=not args.no_imagenet_stats,
        gamma_encoding=args.gamma_encoding,
    )

    train_dataset = FiveCamXYZDataset(args.train_csv, label_map, args.label_column, transform=transform)
    val_dataset = FiveCamXYZDataset(args.val_csv, label_map, args.label_column, transform=transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    model_fn, default_weights = MODEL_REGISTRY[args.model]
    if args.no_pretrained:
        model = model_fn(weights=None)
    else:
        model = model_fn(weights=default_weights)

    num_classes = len(label_map)
    model.head = nn.Linear(model.head.in_features, num_classes)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None

    best_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(args.output_dir, "best_model.pth"))

    torch.save(model.state_dict(), os.path.join(args.output_dir, "last_model.pth"))


if __name__ == "__main__":
    main()
