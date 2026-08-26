from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from tqdm import tqdm

from model import SignLanguageCNN


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def main(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    train_tf = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.RandomRotation(12), transforms.RandomAffine(0, translate=(.08, .08), scale=(.9, 1.1)),
        transforms.ColorJitter(.2, .2, .2), transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)), transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
    ])
    base = datasets.ImageFolder(args.data)
    if len(base.classes) != 26:
        raise ValueError(f"Expected 26 class folders A-Z, found {len(base.classes)}: {base.classes}")
    n_val = max(1, int(len(base) * args.val_split)); n_test = max(1, int(len(base) * args.test_split))
    n_train = len(base) - n_val - n_test
    if n_train <= 0: raise ValueError("Dataset is too small for the requested splits")
    gen = torch.Generator().manual_seed(args.seed)
    train_idx, val_idx, test_idx = random_split(range(len(base)), [n_train, n_val, n_test], generator=gen)
    train_ds = datasets.ImageFolder(args.data, transform=train_tf); eval_ds = datasets.ImageFolder(args.data, transform=eval_tf)
    train_ds = torch.utils.data.Subset(train_ds, train_idx.indices)
    val_ds = torch.utils.data.Subset(eval_ds, val_idx.indices)
    test_ds = torch.utils.data.Subset(eval_ds, test_idx.indices)
    loaders = {
        "train": DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True),
        "val": DataLoader(val_ds, args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True),
        "test": DataLoader(test_ds, args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True),
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignLanguageCNN(26).to(device); criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=.5)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}; best = float("inf")
    for epoch in range(args.epochs):
        for phase in ("train", "val"):
            model.train(phase == "train"); loss_sum = correct = seen = 0
            for images, targets in tqdm(loaders[phase], desc=f"Epoch {epoch+1}/{args.epochs} {phase}"):
                images, targets = images.to(device), targets.to(device); optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(phase == "train"):
                    logits = model(images); loss = criterion(logits, targets)
                    if phase == "train": loss.backward(); optimizer.step()
                loss_sum += loss.item() * targets.size(0); correct += (logits.argmax(1) == targets).sum().item(); seen += targets.size(0)
            epoch_loss, epoch_acc = loss_sum / seen, correct / seen
            history[f"{phase}_loss"].append(epoch_loss); history[f"{phase}_acc"].append(epoch_acc)
            if phase == "val":
                scheduler.step(epoch_loss)
                if epoch_loss < best:
                    best = epoch_loss
                    torch.save({"state_dict": model.state_dict(), "classes": base.classes, "image_size": args.image_size}, out / "best_model.pt")
        print(f"epoch={epoch+1} train_acc={history['train_acc'][-1]:.4f} val_acc={history['val_acc'][-1]:.4f}")
    (out / "history.json").write_text(json.dumps(history, indent=2))
    plot_history(history, out)
    evaluate(model, out / "best_model.pt", loaders["test"], base.classes, device, out)


def plot_history(h: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(h["train_loss"], label="Train"); axes[0].plot(h["val_loss"], label="Validation"); axes[0].set_title("Loss"); axes[0].legend()
    axes[1].plot(h["train_acc"], label="Train"); axes[1].plot(h["val_acc"], label="Validation"); axes[1].set_title("Accuracy"); axes[1].legend()
    for ax in axes: ax.set_xlabel("Epoch"); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(out / "training_curves.png", dpi=180); plt.close(fig)


def evaluate(model, checkpoint_path, loader, classes, device, out: Path) -> None:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"]); model.eval(); ys, ps = [], []
    with torch.inference_mode():
        for x, y in loader:
            ps.extend(model(x.to(device)).argmax(1).cpu().tolist()); ys.extend(y.tolist())
    report = classification_report(ys, ps, labels=list(range(26)), target_names=classes, zero_division=0, output_dict=True)
    (out / "classification_report.json").write_text(json.dumps(report, indent=2))
    cm = confusion_matrix(ys, ps, labels=list(range(26)))
    fig, ax = plt.subplots(figsize=(13, 11)); im = ax.imshow(cm, cmap="Blues")
    ax.set(xticks=range(26), yticks=range(26), xticklabels=classes, yticklabels=classes, xlabel="Predicted", ylabel="True", title="Test Confusion Matrix")
    fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=180); plt.close(fig)
    print(f"Test accuracy: {report['accuracy']:.4f}; macro precision: {report['macro avg']['precision']:.4f}; macro recall: {report['macro avg']['recall']:.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--data", default="data"); p.add_argument("--output", default="artifacts")
    p.add_argument("--epochs", type=int, default=25); p.add_argument("--batch-size", type=int, default=64); p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--image-size", type=int, default=128); p.add_argument("--val-split", type=float, default=.15); p.add_argument("--test-split", type=float, default=.15)
    p.add_argument("--workers", type=int, default=2); p.add_argument("--seed", type=int, default=42); main(p.parse_args())

