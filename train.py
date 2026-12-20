"""Обучение на FER2013 / RAF-DB / AffectNet в формате папок:

    data/
      train/angry/*.jpg  train/happy/*.jpg ...
      test/angry/*.jpg   test/happy/*.jpg  ...

Запуск:  python train.py --data data --epochs 40
Результат: weights/emotion_net.pt (веса + порядок классов)
"""
import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import EmotionNet

IMG = 48


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="weights/emotion_net.pt")
    args = ap.parse_args()

    norm = transforms.Normalize((0.5,), (0.5,))
    train_tf = transforms.Compose([
        transforms.Grayscale(1),
        transforms.Resize((IMG, IMG)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=12, translate=(0.08, 0.08), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(),
        norm,
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.12)),
    ])
    test_tf = transforms.Compose([
        transforms.Grayscale(1), transforms.Resize((IMG, IMG)),
        transforms.ToTensor(), norm,
    ])

    train_ds = datasets.ImageFolder(os.path.join(args.data, "train"), train_tf)
    test_ds = datasets.ImageFolder(os.path.join(args.data, "test"), test_tf)
    classes = train_ds.classes
    print("Классы:", classes)

    dev = get_device()
    print("Устройство:", dev)
    pin = dev.type == "cuda"
    train_dl = DataLoader(train_ds, args.bs, shuffle=True, num_workers=args.workers,
                          pin_memory=pin, persistent_workers=args.workers > 0)
    test_dl = DataLoader(test_ds, args.bs, num_workers=args.workers, pin_memory=pin,
                         persistent_workers=args.workers > 0)

    model = EmotionNet(len(classes)).to(dev)
    # FER2013 сильно несбалансирован (мало disgust) -> веса классов
    counts = torch.bincount(torch.tensor(train_ds.targets), minlength=len(classes)).float()
    weights = (counts.sum() / (len(classes) * counts)).sqrt().to(dev)
    crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_dl))
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    best = 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, loss_sum, n = time.time(), 0.0, 0
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * len(y)
            n += len(y)

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in test_dl:
                x, y = x.to(dev), y.to(dev)
                correct += (model(x).argmax(1) == y).sum().item()
                total += len(y)
        acc = correct / total
        print(f"epoch {ep:3d}/{args.epochs}  loss {loss_sum/n:.4f}  "
              f"val_acc {acc:.4f}  {time.time()-t0:.0f}s")
        if acc > best:
            best = acc
            torch.save({"model": model.state_dict(), "classes": classes, "img": IMG}, args.out)
    print(f"Лучшая точность: {best:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
