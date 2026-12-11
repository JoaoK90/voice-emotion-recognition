# Voice emotion recognition

[![CI](https://github.com/JoaoK90/voice-emotion-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/JoaoK90/voice-emotion-recognition/actions/workflows/ci.yml)

Convolutional networks that recognise emotion in speech, evaluated only on
speakers they never heard during training. A web demo lets anyone record their
voice, see its spectrogram and get a prediction.

**Live demo:** [huggingface.co/spaces/JoaoK90/Voice_Emotion_Recognition](https://huggingface.co/spaces/JoaoK90/Voice_Emotion_Recognition)

Course assignment for *Voice Emotion Recognition* (Robotics, 2026), by
François GRASTILLEUR, João Kennedy RODRIGUES LEITAO FILHO and Pedro MONTEIRO
RIPPER.

## Status

| Stage | Scope | Status |
|---|---|---|
| E0 | Repository foundation: package, typed config, tooling, CI | Done |
| E1 | Corpora and speaker-independent folds | Done |
| E2 | Audio loading and the log-mel front-end | Done |
| E3 | CNN from scratch and transfer learning, one training loop | Done |
| E4 | Evaluation on unseen speakers and the model bundle | Done |
| E5 | Demo: record, see the spectrogram, get a prediction | Done |
| E6 | Deployment on Hugging Face Spaces | In progress |
| E7 | Final README: method, results, who did what | Planned |

## Quick start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), which
also installs the right Python version.

```bash
git clone https://github.com/JoaoK90/voice-emotion-recognition.git
cd voice-emotion-recognition
uv sync --extra cu130 --extra demo  # pinned dependencies, PyTorch for NVIDIA GPUs
                                    # (use --extra cpu on a machine without one)
uv run pre-commit install           # format and lint every commit
uv run pytest                       # run the tests
```

## Data

Two public corpora of acted English speech, about 1 GB in total:
[RAVDESS](https://zenodo.org/records/1188976) (24 actors, CC BY-NC-SA 4.0) and
[CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) (91 actors, ODbL).
We keep the six emotions they share: anger, disgust, fear, happiness, neutral
and sadness.

```bash
uv run voice-emotion prepare-data   # download both corpora into data/ and check every clip
uv run voice-emotion cache-audio    # decode and resample every clip once (about 0.7 GB)
```

No speaker appears in two splits. `splits/speaker_folds.csv` assigns each of
the 115 speakers to one of five folds, balanced by corpus and gender. It was
written once with `uv run voice-emotion make-folds` and is versioned, so every
machine uses the same split.

## Training

Every model in `configs/default.yaml` goes through the same loop: AdamW with a
cosine learning rate, loss weighted by class frequency, SpecAugment and random
time shifts, and early stopping on the validation UAR (unweighted average
recall).

| Name | Model | Slide |
|---|---|---|
| `m1` | CNN from scratch: four blocks of two 3x3 convolutions, 32 to 256 channels, 1.2 M parameters | 17 |
| `m2` | ResNet-18 pretrained on ImageNet, frozen; only a new head is trained | 18 |
| `m2_finetuned` | The same ResNet-18 with every layer trained | 18 |
| `m3` | Dilated CNN: rates 1 to 32 along time, about 1.3 s of context | 19 |

```bash
uv run voice-emotion train --model m1              # all five folds
uv run voice-emotion train --model m2 --folds 0 1  # only some folds
```

For fold `k`, the model trains on three folds, keeps the epoch with the best
UAR on fold `k + 1` and is scored once on fold `k`, whose speakers it never
heard. Each run writes `runs/<time>-<model>-fold<k>/` with the config, the git
commit, the training history, the scores, the test predictions and the
weights.

## Results

```bash
uv run voice-emotion report                                   # tables and figures in reports/
uv run voice-emotion bundle --model m2_finetuned --out bundles/m2_finetuned
```

Scores on the test speakers of each fold, as the mean ± sample standard
deviation over the five folds. With six balanced classes, chance UAR is 0.167.

| Model | UAR | Accuracy | Macro F1 |
|---|---|---|---|
| `m2_finetuned`: ResNet-18, every layer trained | 0.678 ± 0.027 | 0.676 ± 0.026 | 0.676 ± 0.027 |
| `m1`: CNN from scratch | 0.649 ± 0.015 | 0.647 ± 0.015 | 0.647 ± 0.015 |
| `m2`: ResNet-18, frozen | 0.413 ± 0.016 | 0.415 ± 0.016 | 0.401 ± 0.016 |

![Confusion matrix of m2_finetuned over the five test folds](reports/confusion-m2_finetuned.png)

Fine-tuning the ImageNet weights beats the network trained from scratch by
3 points of UAR, about the spread between folds. With the backbone frozen, UAR
drops to 0.413: features learned on photographs have to be adapted before they
separate emotions in a log-mel image. The two corpora score within 3 points of
each other for every model (`m2_finetuned`: 0.696 on RAVDESS, 0.673 on
CREMA-D). For `m2_finetuned` and `m1`, anger and neutral are the easiest
emotions, and fear and sadness are the two most often mistaken for each other.
[`reports/results.md`](reports/results.md) has the scores by corpus and by
emotion, and every run.

Two things to know when reading these numbers. `m1` kept one of its last
ten epochs in every fold (epochs 50 to 60 of at most 60), so a longer schedule
might still improve it. And the runs record commit `fe1d177` of the training
machine, which was published here as `9b4da54` with the same source tree.

The demo loads a model bundle: the weights of one run and a `model_card.json`
with its config, git commit and scores. `voice-emotion bundle` picks the run
with the best validation UAR, never the best test score, so the test folds stay
an unbiased estimate. A recording is scored like the evaluation clips, in 3 s
windows that overlap by half, and the class probabilities are averaged.

## Demo

![The demo after analysing an angry CREMA-D sentence](docs/demo.png)

```bash
uv run voice-emotion demo   # serves the bundles in bundles/ at http://127.0.0.1:7860
```

Record a sentence with the microphone or upload a file of 1 to 30 s. The page
shows the emotion each network hears, the probability of all six emotions,
and the log-mel spectrogram the networks classify, drawn by their own first
layer, under the waveform that layer received. The page keeps the look of the
[Motion Studio Space](https://huggingface.co/spaces/JoaoK90/Controllable_Human_Motion_Generation).
It runs the networks in one short step that a ZeroGPU Space can move to its
GPU, and reads the audio and draws on the CPU.

## Deployment

The [live demo](https://huggingface.co/spaces/JoaoK90/Voice_Emotion_Recognition)
is a Hugging Face Space on ZeroGPU. `deploy/space/` holds its
files: `app.py`, the `requirements.txt` that installs this package from a
pinned commit, and the Space card. The bundles live in the model repository
[JoaoK90/voice-emotion-cnn](https://huggingface.co/JoaoK90/voice-emotion-cnn),
whose card is `deploy/model/README.md`. With the bundles in `bundles/` and
`uv run hf auth login` done once:

```bash
uv run hf repos create JoaoK90/voice-emotion-cnn --public --exist-ok
uv run hf upload JoaoK90/voice-emotion-cnn bundles .
uv run hf upload JoaoK90/voice-emotion-cnn deploy/model/README.md README.md
uv run hf repos create JoaoK90/Voice_Emotion_Recognition --type space --sdk gradio --flavor zero-a10g --public --exist-ok
uv run hf upload JoaoK90/Voice_Emotion_Recognition deploy/space . --repo-type space
```

ZeroGPU runs PyTorch up to 2.13, so the Space pins 2.13 while development uses
2.14; the test suite passes on both. After a change to the package, move the
commit pinned in `deploy/space/requirements.txt` and upload the Space again.

## Project layout

```text
bundles/             model bundles for the demo (ignored by git)
configs/             experiment values (YAML), validated by voice_emotion.config
deploy/              the Hugging Face Space and the card of its model repository
docs/                architecture and the contracts between stages
reports/             cross-validation tables and confusion matrices
runs/                one folder per training run (ignored by git)
splits/              speaker folds, versioned so every machine uses the same split
src/voice_emotion/   the library: every stage adds its module here
tests/               pytest suite, synthetic data only
```

## Documentation

- [Architecture and contracts](docs/architecture.md)
- [Setup, workflow and code standards](CONTRIBUTING.md)

## License

Code under the [MIT License](LICENSE). The corpora keep their own licenses and
are never redistributed here.
