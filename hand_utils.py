from __future__ import annotations

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np


@dataclass
class HandCrop:
    image: np.ndarray
    box: tuple[int, int, int, int]


class HandDetector:
    def __init__(self, margin: float = 0.25, min_detection_confidence: float = 0.6) -> None:
        self.margin = margin
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.6,
        )

    def crop(self, frame_bgr: np.ndarray) -> HandCrop | None:
        h, w = frame_bgr.shape[:2]
        result = self._hands.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if not result.multi_hand_landmarks:
            return None
        lm = result.multi_hand_landmarks[0].landmark
        xs, ys = [p.x for p in lm], [p.y for p in lm]
        x1, x2 = int(min(xs) * w), int(max(xs) * w)
        y1, y2 = int(min(ys) * h), int(max(ys) * h)
        side = max(x2 - x1, y2 - y1)
        pad = int(side * self.margin)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        half = side // 2 + pad
        x1, x2 = max(0, cx - half), min(w, cx + half)
        y1, y2 = max(0, cy - half), min(h, cy + half)
        if x2 <= x1 or y2 <= y1:
            return None
        return HandCrop(frame_bgr[y1:y2, x1:x2].copy(), (x1, y1, x2, y2))

    def close(self) -> None:
        self._hands.close()

