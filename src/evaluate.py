import argparse
import json
import os
import time
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from train import build_model

def main():
    parser=argparse.ArgumentParser(description="Evaluación cuantitativa y latencia")
    parser.add_argument("--data-dir", type=str, default=os.path.join("data", "raw"))
    parser.add_argument("--arch", type=str, default="efficientnet_b0")
    parser.add_argument("--weights", type=str, default=os.path.join("models", "best_efficientnet_b0.pth"))
    parser.add_argument("--classes", type=str, default=os.path.join("models", "class_names.json"))
    args = parser.parse_args()

    with open(args.classes, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.arch, len(class_names))
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.to(device).eval()

    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    test_ds = datasets.ImageFolder(os.path.join(args.data_dir, "test"), transform=eval_tf)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            preds = model(images.to(device)).argmax(dim=1).cpu().numpy()
            y_pred.extend(preds)
            y_true.extend(labels.numpy())

    acc = accuracy_score(y_true, y_pred) * 100
    f1 = f1_score(y_true, y_pred, average="macro")

    # Latencia en CPU
    model_cpu = model.cpu().eval()
    dummy = torch.randn(1, 3, 224, 224)
    for _ in range(5):
        _ = model_cpu(dummy)
    t0 = time.time()
    for _ in range(30):
        _= model_cpu(dummy)
    lat_ms = ((time.time()-t0)/30) * 1000

    print(f"Acuracy (Test): {acc:.2f}%")
    print(f"F1-Macro (Test): {f1:.4f}")
    print(f"Latencia CPU: {lat_ms:.2f} ms/frame ({1000/lat_ms:.1f} FPS)")

if __name__ == "__main__":
    main()