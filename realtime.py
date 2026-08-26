from __future__ import annotations

import argparse
from collections import deque

import cv2
import torch
from PIL import Image
from torchvision import transforms

from hand_utils import HandDetector
from model import SignLanguageCNN
from stabilizer import PredictionStabilizer


def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.model, map_location=device, weights_only=False)
    classes = ckpt["classes"]; size = ckpt.get("image_size", 128)
    model = SignLanguageCNN(len(classes)).to(device); model.load_state_dict(ckpt["state_dict"]); model.eval()
    transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    detector = HandDetector(); stabilizer = PredictionStabilizer(args.window, args.votes, args.cooldown)
    cap = cv2.VideoCapture(args.camera); word = ""; recent_conf = deque(maxlen=5)
    if not cap.isOpened(): raise RuntimeError(f"Cannot open camera {args.camera}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            frame = cv2.flip(frame, 1); hand = detector.crop(frame); label = None; confidence = 0.0
            if hand:
                x1,y1,x2,y2 = hand.box; rgb = cv2.cvtColor(hand.image, cv2.COLOR_BGR2RGB)
                x = transform(Image.fromarray(rgb)).unsqueeze(0).to(device)
                with torch.inference_mode(): probs = torch.softmax(model(x), dim=1)[0]
                idx = int(probs.argmax()); confidence = float(probs[idx]); recent_conf.append(confidence)
                if confidence >= args.threshold: label = classes[idx]
                cv2.rectangle(frame, (x1,y1), (x2,y2), (34,197,94), 2)
            committed = stabilizer.update(label)
            if committed: word += committed
            shown = label or "-"
            cv2.rectangle(frame, (0,0), (frame.shape[1], 105), (20,20,20), -1)
            cv2.putText(frame, f"Prediction: {shown}  Confidence: {confidence*100:.1f}%", (18,38), cv2.FONT_HERSHEY_SIMPLEX, .82, (255,255,255), 2)
            cv2.putText(frame, f"Text: {word}", (18,78), cv2.FONT_HERSHEY_SIMPLEX, .82, (80,220,255), 2)
            cv2.putText(frame, "SPACE=space  BACKSPACE=delete  C=clear  Q=quit", (18, frame.shape[0]-15), cv2.FONT_HERSHEY_SIMPLEX, .53, (255,255,255), 1)
            cv2.imshow("Real-Time Sign Language Recognition", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27): break
            if key == 32: word += " "
            elif key in (8, 127): word = word[:-1]
            elif key == ord('c'): word = ""
    finally:
        cap.release(); detector.close(); cv2.destroyAllWindows()


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--model", default="artifacts/best_model.pt"); p.add_argument("--camera", type=int, default=0)
    p.add_argument("--threshold", type=float, default=.75); p.add_argument("--window", type=int, default=12); p.add_argument("--votes", type=int, default=9); p.add_argument("--cooldown", type=int, default=18)
    main(p.parse_args())

