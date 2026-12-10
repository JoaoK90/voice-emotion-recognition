---
license: cc-by-nc-sa-4.0
library_name: pytorch
pipeline_tag: audio-classification
tags:
  - speech-emotion-recognition
  - cnn
  - log-mel
language:
  - en
---

# Voice emotion CNNs

Two speech emotion classifiers for six emotions (anger, disgust, fear,
happiness, neutral, sadness), used by the
[Emotion Studio](https://huggingface.co/spaces/JoaoK90/Voice_Emotion_Recognition)
demo. Code, training and evaluation are in
[JoaoK90/voice-emotion-recognition](https://github.com/JoaoK90/voice-emotion-recognition).

| Folder | Network | Test UAR, fold 4 | Test UAR, 5 folds |
|---|---|---|---|
| `m2_finetuned` | ResNet-18 from ImageNet, fine-tuned | 0.677 | 0.678 ± 0.027 |
| `m1` | CNN trained from scratch | 0.640 | 0.649 ± 0.015 |

Both take 16 kHz mono audio. Their first layer turns it into a log-mel image
(25 ms window, 10 ms hop, 64 mel bands), and they were trained on 3 s clips.
The speakers of a test fold were never heard in training, and the epoch was
chosen on a separate validation fold. UAR is the recall averaged over the six
emotions; chance is 0.167. Each folder is the run with the best validation UAR
for its network.

## Files

Each folder holds `weights.pt` (a PyTorch state dict) and `model_card.json`
(the configuration, the run and its scores). Load one with the package:

```python
from pathlib import Path

from huggingface_hub import snapshot_download
from voice_emotion.bundle import load_bundle

bundle = load_bundle(Path(snapshot_download("JoaoK90/voice-emotion-cnn")) / "m1")
prediction = bundle.predict(waveform)  # float32 mono at 16 kHz, at least 1 s
```

## Data and license

Trained on [RAVDESS](https://zenodo.org/records/1188976) (CC BY-NC-SA 4.0) and
[CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) (Open Database
License): 115 actors reading English sentences. Because of the RAVDESS terms,
the weights are shared under CC BY-NC-SA 4.0, for non-commercial use. Acted
speech is more marked than everyday speech, so expect lower confidence on a
natural voice.
