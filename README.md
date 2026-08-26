# Real-Time Sign Language Alphabet Recognition

Webcam application using OpenCV, MediaPipe Hands and a PyTorch CNN. It detects one hand, crops a square region, classifies A-Z, displays confidence, stabilizes predictions, and builds typed text. Training produces accuracy/loss curves, per-class precision and recall, and a confusion matrix.

## Important limitation

This is a **single-frame static gesture classifier**, not a complete sign-language translator. In ASL, **J and Z require motion**, so reliable J/Z recognition needs a temporal model (for example landmark sequences with an LSTM/Transformer). Also, training on a public dataset but testing on webcam crops can fail because the preprocessing/backgrounds differ. For a credible project, collect images with `collect_data.py` from several people, lighting conditions, distances, and backgrounds.

## Setup

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

Use this directory structure (folder names become class names):

```text
data/
  A/*.jpg
  B/*.jpg
  ...
  Z/*.jpg
```

Capture your own cropped samples, one letter at a time:

```bash
python collect_data.py --label A --count 300
```

Repeat for A-Z. Do not put augmented copies of the same original across train and test in serious experiments; this starter performs a reproducible random split, but a **person-independent split** is better for defensible evaluation.

## Train and evaluate

```bash
python train.py --data data --epochs 25 --batch-size 64
```

Outputs in `artifacts/`:

- `best_model.pt` — weights, class order, input size
- `training_curves.png` — train/validation accuracy and loss
- `classification_report.json` — accuracy, precision, recall and F1
- `confusion_matrix.png` — test-set confusion matrix

## Run webcam inference

```bash
python realtime.py --model artifacts/best_model.pt
```

Controls: `Space` inserts a space, `Backspace` removes the last character, `C` clears text, and `Q`/`Esc` exits. Tune `--threshold`, `--window`, `--votes`, and `--cooldown` if letters are too sensitive or slow.

## Pipeline

1. OpenCV reads and mirrors a webcam frame.
2. MediaPipe Hands supplies 21 landmarks.
3. The landmark bounds are padded and converted to a square crop.
4. The crop is resized to 128×128 and normalized exactly as in training.
5. The CNN returns softmax probabilities for A-Z.
6. A confidence threshold rejects uncertain frames.
7. Majority voting over recent frames stabilizes the label; cooldown and a no-hand reset reduce unwanted repeated letters.

## Suggested evaluation protocol

Use at least 3-5 signers and keep every image from one test signer out of training. Report test accuracy plus macro precision/recall/F1, since headline accuracy can hide weak letters. Inspect confusion pairs and webcam latency/FPS. A random image split usually overstates real-world performance.

