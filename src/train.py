import argparse
import json
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

def build_model(arch: str, num_classes: int) -> nn.Module:
    if arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif arch == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"Arquitectura no soportada: {arch}")
    return model

def main():
    parser = argparse.ArgumentParser(description="Entrenamiento de clasificador de aeronaves WWII")
    parser.add_argument("--data-dir", type=str, default=os.path.join("data", "raw"))
    parser.add_argument("--arch", type=str, default="efficientnet_b0", choices=["efficientnet_b0", "resnet50"])
    parser.add_argument("--epochw", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Entrenando {args.arch} en: {device}")

    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = datasets.ImageFolder(os.path.join(args.data_dir, "train"), transform=train_tf)
    train_loader= DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    os.makedirs("models", exist_ok=True)
    with open(os.path.join("models", "class_names.json"), "w", encoding="utf-8") as f:
        json.dump(train_ds.classes, f, indent=2)

    model = build_model(args.arch, len(train_ds.classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    for epoch in range(args.epochs):
        model.train()
        running_loss=0.0
        for images, labels in train_loader:
            images, labels=images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs=model(images)
            loss=criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Época [{epoch+1}/{args.epochs}] - Loss: {running_loss/ len(train_loader):.4f}")

    out_path = os.path.join("models", f"best_{args.arch}.pth")
    torch.save(model.state_dict(), out_path)
    print(f"Modelo guardado en: {out_path}")

if __name__ == "__main__":
    main()