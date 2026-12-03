import argparse
import json
import os
import time
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms


def load_classifier(weights_path: str, classes_path: str, device: torch.device):
    with open(classes_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device).eval()
    return model, class_names


def main():
    parser = argparse.ArgumentParser(description="Demo en tiempo real: Clasificador WWII Aircraft")
    parser.add_argument("--source", type=str, default="0", help="0 para webcam o ruta a archivo de video")
    parser.add_argument("--weights", type=str, default=os.path.join("models", "best_efficientnet_b0.pth"))
    parser.add_argument("--classes", type=str, default=os.path.join("models", "class_names.json"))
    parser.add_argument("--threshold", type=float, default=0.50, help="Umbral mínimo de confianza")
    parser.add_argument("--save-out", type=str, default="", help="Ruta opcional para guardar video demo (.mp4)")
    args = parser.parse_args()

    if not os.path.exists(args.weights):
        raise FileNotFoundError(
            f"No se encontraron los pesos en '{args.weights}'. "
            "Descárgalos desde los Releases del repositorio y colócalos en models/."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names = load_classifier(args.weights, args.classes, device)

    preprocess = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la fuente de video: {args.source}")

    writer = None
    if args.save_out:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 24.0
        writer = cv2.VideoWriter(args.save_out, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

    print("Ejecutando inferencia en tiempo real. Presiona 'q' para salir.")
    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = preprocess(rgb).unsqueeze(0).to(device)

        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0]
            conf, idx = torch.max(probs, dim=0)
            conf_val = conf.item()

        if conf_val >= args.threshold:
            label_text = f"{class_names[idx.item()]} ({conf_val * 100:.1f}%)"
            color = (0, 220, 0)
        else:
            label_text = f"Sin identificacion clara ({conf_val * 100:.1f}%)"
            color = (0, 165, 255)

        fps = 1.0 / max(time.time() - t0, 1e-6)

        # Panel superior con resultado y FPS
        cv2.rectangle(frame, (10, 10), (540, 85), (20, 20, 20), -1)
        cv2.putText(frame, label_text, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
        cv2.putText(frame, f"FPS: {fps:.1f} | Dispositivo: {device.type.upper()}", (20, 72),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

        if writer is not None:
            writer.write(frame)

        cv2.imshow("WWII Aircraft Classifier - Tiempo Real", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Video de respaldo guardado en: {args.save_out}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()