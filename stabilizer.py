from __future__ import annotations

from collections import Counter, deque


class PredictionStabilizer:
    def __init__(self, window_size: int = 12, required_votes: int = 9, cooldown_frames: int = 18) -> None:
        if required_votes > window_size:
            raise ValueError("required_votes cannot exceed window_size")
        self.window: deque[str] = deque(maxlen=window_size)
        self.required_votes = required_votes
        self.cooldown_frames = cooldown_frames
        self.cooldown = 0
        self.last_committed: str | None = None

    def update(self, label: str | None) -> str | None:
        if self.cooldown:
            self.cooldown -= 1
        if label is None:
            self.window.clear()
            self.last_committed = None
            return None
        self.window.append(label)
        winner, votes = Counter(self.window).most_common(1)[0]
        if votes < self.required_votes or self.cooldown:
            return None
        if winner == self.last_committed:
            return None
        self.last_committed = winner
        self.cooldown = self.cooldown_frames
        self.window.clear()
        return winner

