---
title: Emotion Studio
emoji: 🎙️
colorFrom: purple
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: '3.12'
app_file: app.py
pinned: false
license: mit
short_description: Speech emotion recognition with CNNs on ZeroGPU
models:
  - JoaoK90/voice-emotion-cnn
---

# Emotion Studio

Record or upload a sentence and two convolutional networks name one of six
emotions: anger, disgust, fear, happiness, neutral or sadness. The page also
shows the log-mel spectrogram the networks classify, computed by their own
first layer.

- Code, training and evaluation: [JoaoK90/voice-emotion-recognition](https://github.com/JoaoK90/voice-emotion-recognition)
- Model bundles: [JoaoK90/voice-emotion-cnn](https://huggingface.co/JoaoK90/voice-emotion-cnn)

The networks were tested on speakers they never heard during training. The
repository has the scores over five speaker folds.
