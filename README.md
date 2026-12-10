# Voice emotion recognition

[![CI](https://github.com/JoaoK90/voice-emotion-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/JoaoK90/voice-emotion-recognition/actions/workflows/ci.yml)

Convolutional networks that recognise emotion in speech, evaluated only on
speakers they never heard during training. A web demo lets anyone record their
voice, see its spectrogram and get a prediction.

Course assignment for *Voice Emotion Recognition* (Robotics, 2026), by
François GRASTILLEUR, João Kennedy RODRIGUES LEITAO FILHO and Pedro MONTEIRO
RIPPER.

## Status

| Stage | Scope | Status |
|---|---|---|
| E0 | Repository foundation: package, typed config, tooling, CI | Done |
| E1 | Corpora and speaker-independent folds | Done |
| E2 | Audio loading and the log-mel front-end | Done |
| E3 | CNN from scratch and transfer learning, one training loop | Planned |
| E4 | Evaluation on unseen speakers and the model bundle | Planned |
| E5 | Demo: record, see the spectrogram, get a prediction | Planned |
| E6 | Deployment on Hugging Face Spaces | Planned |
| E7 | Final README: method, results, who did what | Planned |

## Quick start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), which
also installs the right Python version.

```bash
git clone https://github.com/JoaoK90/voice-emotion-recognition.git
cd voice-emotion-recognition
uv sync --extra cu130       # pinned dependencies, PyTorch for NVIDIA GPUs
                            # (use --extra cpu on a machine without one)
uv run pre-commit install   # format and lint every commit
uv run pytest               # run the tests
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

## Project layout

```text
configs/             experiment values (YAML), validated by voice_emotion.config
docs/                architecture and the contracts between stages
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
