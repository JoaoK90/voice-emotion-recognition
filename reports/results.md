# Cross-validation results

Written by `voice-emotion report` from the run folders; do not edit by hand.

Each model was trained once per fold of `splits/speaker_folds.csv`. It was tested on that fold and kept the epoch with the best UAR on the next one, so the test speakers were never heard in training. Scores are the mean ± sample standard deviation over the folds. With 6 classes, chance UAR is 0.167.

## Test scores

| Model | Folds | UAR | Accuracy | Macro F1 |
|---|---|---|---|---|
| m2_finetuned | 5 | 0.678 ± 0.027 | 0.676 ± 0.026 | 0.676 ± 0.027 |
| m1 | 5 | 0.649 ± 0.015 | 0.647 ± 0.015 | 0.647 ± 0.015 |
| m2 | 5 | 0.413 ± 0.016 | 0.415 ± 0.016 | 0.401 ± 0.016 |

## UAR by corpus

| Model | CREMA-D | RAVDESS |
|---|---|---|
| m2_finetuned | 0.673 ± 0.027 | 0.696 ± 0.050 |
| m1 | 0.648 ± 0.018 | 0.650 ± 0.049 |
| m2 | 0.411 ± 0.014 | 0.410 ± 0.028 |

## Recall by emotion

From the confusion matrix summed over the test folds.

| Model | anger | disgust | fear | happiness | neutral | sadness |
|---|---|---|---|---|---|---|
| m2_finetuned | 0.773 | 0.658 | 0.594 | 0.688 | 0.764 | 0.593 |
| m1 | 0.789 | 0.592 | 0.559 | 0.636 | 0.726 | 0.594 |
| m2 | 0.688 | 0.277 | 0.363 | 0.412 | 0.337 | 0.401 |

## Runs

| Model | Test fold | Test UAR | Validation UAR | Best epoch | Commit | Device |
|---|---|---|---|---|---|---|
| m2_finetuned | 0 | 0.670 | 0.662 | 17 | `fe1d177` | NVIDIA GeForce RTX 5060 Laptop GPU |
| m2_finetuned | 1 | 0.708 | 0.682 | 47 | `fe1d177` | NVIDIA GeForce RTX 5060 Laptop GPU |
| m2_finetuned | 2 | 0.699 | 0.672 | 40 | `fe1d177` | NVIDIA GeForce RTX 5060 Laptop GPU |
| m2_finetuned | 3 | 0.639 | 0.680 | 32 | `fe1d177` | NVIDIA GeForce RTX 5060 Laptop GPU |
| m2_finetuned | 4 | 0.677 | 0.717 | 36 | `fe1d177` | NVIDIA GeForce RTX 5060 Laptop GPU |
| m1 | 0 | 0.670 | 0.647 | 50 | `fe1d177` | NVIDIA GeForce RTX 5060 Laptop GPU |
| m1 | 1 | 0.654 | 0.662 | 54 | `fe1d177` | NVIDIA GeForce RTX 5060 Laptop GPU |
| m1 | 2 | 0.652 | 0.641 | 59 | `fe1d177` | NVIDIA GeForce RTX 5060 Laptop GPU |
| m1 | 3 | 0.631 | 0.640 | 55 | `fe1d177` | NVIDIA GeForce RTX 5060 Laptop GPU |
| m1 | 4 | 0.640 | 0.696 | 60 | `fe1d177` | NVIDIA GeForce RTX 5060 Laptop GPU |
| m2 | 0 | 0.420 | 0.433 | 29 | `fe1d177` | NVIDIA GeForce RTX 5060 Laptop GPU |
| m2 | 1 | 0.432 | 0.440 | 47 | `fe1d177` | NVIDIA GeForce RTX 5060 Laptop GPU |
| m2 | 2 | 0.418 | 0.412 | 23 | `fe1d177` | NVIDIA GeForce RTX 5060 Laptop GPU |
| m2 | 3 | 0.402 | 0.398 | 27 | `fe1d177` | NVIDIA GeForce RTX 5060 Laptop GPU |
| m2 | 4 | 0.393 | 0.426 | 32 | `fe1d177` | NVIDIA GeForce RTX 5060 Laptop GPU |
