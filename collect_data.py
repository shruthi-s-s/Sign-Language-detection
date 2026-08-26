from __future__ import annotations

import argparse
from pathlib import Path
import cv2
from hand_utils import HandDetector


def main(args):
    label = args.label.upper()
    if len(label) != 1 or not label.isalpha(): raise ValueError("--label must be one letter A-Z")
    target = Path(args.output) / label; target.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.camera); detector = HandDetector(); saved = len(list(target.glob("*.jpg")))
    try:
        while cap.isOpened() and saved < args.count:
            ok, frame = cap.read()
            if not ok: break
            frame = cv2.flip(frame, 1); hand = detector.crop(frame)
            if hand:
                x1,y1,x2,y2 = hand.box; cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
            cv2.putText(frame, f"{label}: {saved}/{args.count} | S save | Q quit", (15,35), cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2)
            cv2.imshow("Collect hand images", frame); key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            if key == ord('s') and hand:
                cv2.imwrite(str(target / f"{saved:05d}.jpg"), hand.image); saved += 1
    finally: cap.release(); detector.close(); cv2.destroyAllWindows()


if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--label",required=True); p.add_argument("--output",default="data"); p.add_argument("--count",type=int,default=300); p.add_argument("--camera",type=int,default=0); main(p.parse_args())

