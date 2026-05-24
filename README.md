# cifarcnn

A CIFAR-10 image classifier built in Rust using the [Burn](https://burn.dev) deep learning framework. Runs on Apple Silicon via the Metal GPU backend (WGPU).

## Requirements

- Rust (stable)
- macOS with Apple Silicon (M-series chip)

## Usage

### Train

Downloads the CIFAR-10 dataset automatically on first run, trains for 20 epochs, and saves model checkpoints to `artifacts/`.

```
cargo run --release -- train
```

To save checkpoints to a different directory:

```
cargo run --release -- train --artifact-dir my_artifacts
```

### Predict

Run inference on a single image file:

```
cargo run --release -- predict --image path/to/image.png
```


## Model architecture

A three-block CNN followed by two fully connected layers, totalling ~227K parameters.

```
Input: [batch, 3, 32, 32]
  → Conv2d(3→32, 3×3)  + ReLU + MaxPool2d(2×2)   → [batch, 32, 15, 15]
  → Conv2d(32→64, 3×3) + ReLU + MaxPool2d(2×2)   → [batch, 64, 6, 6]
  → Conv2d(64→128,3×3) + ReLU + MaxPool2d(2×2)   → [batch, 128, 2, 2]
  → Flatten                                      → [batch, 512]
  → Linear(512→256) + ReLU + Dropout(0.3)
  → Linear(256→10)
Output: logits for 10 classes
```

**Classes:** airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

## Training results

| Run | Epochs | Train acc | Valid acc | Notes |
|-----|--------|-----------|-----------|-------|
| 1   | 20     | 87.2%     | 72.9%     | Baseline — no regularization |
| 2   | 20     | 80.0%     | 73.1%     | Dropout 0.3 + weight decay 1e-4 |
