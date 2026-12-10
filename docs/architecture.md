# Architecture

How the pieces fit together and what each stage hands to the next. A pull
request that changes one of these contracts updates this file.

## Two decisions that keep the system small

The model owns its front-end. Turning audio into a log-mel image is the first
layer of every network, not a separate script, so training, evaluation and the
demo run the same computation and there is no feature code to keep in sync.
Each spectrogram is standardised on its own (zero mean, unit variance). That
removes the dataset statistics we would otherwise have to store, and the gain
of a particular microphone no longer changes the prediction.

The demo runs this Python package. It is a Gradio app on Hugging Face Spaces
(ZeroGPU hardware), built like the team's Motion Studio Space. It installs the
package and loads the model bundle written by the export step, so the demo and
the evaluation share all preprocessing and inference code.

## Data flow

```text
corpora ──E1──▶ clip list + speaker folds
        ──E2──▶ 16 kHz mono waveforms
                ──E3──▶ model = LogMel ▸ CNN
                        ──E4──▶ metrics on unseen speakers
                        ──E4──▶ model bundle ──E5, E6──▶ Gradio demo
```

## Layers

A module may import from its own row and the rows above it, never from a row
below.

| Layer | Modules | Owns | Stage |
|---|---|---|---|
| Domain | `config`, `emotions`, `corpora` | Typed configuration, emotion and corpus names | E0, E1 |
| Data | `data` | Corpus downloads and readers, clip list, speaker folds | E1 |
| Signal | `audio`, `waveforms`, `features`, `augment` | Loading and resampling, the audio cache, the `LogMel` layer, SpecAugment | E2 |
| Models | `models` | CNN from scratch, ResNet-18 transfer, optional dilated CNN, one registry | E3 |
| Experiments | `training`, `evaluation`, `reports` | One training loop for every model, metrics, the cross-validation report | E3, E4 |
| Delivery | `bundle`, `cli`, `demo`, and `deploy/` outside the package | Model bundle format, command line, Gradio demo, Hugging Face Space | E4 to E6 |

## Contracts

| Contract | Definition | Guarded by |
|---|---|---|
| Configuration | `configs/*.yaml`, validated by `voice_emotion.config.Config`, no defaults in code | `tests/test_config.py` |
| Labels | `Config.labels`; a label's position is its class index | `tests/test_config.py` |
| Training image | 64 mel bands x 301 frames: a 3 s clip at 16 kHz, 25 ms window, 10 ms hop | `tests/test_config.py`, `tests/test_features.py` |
| Waveform | Mono float32 in [-1, 1] at `features.sample_rate`, as `audio.load_audio` returns it | `tests/test_audio.py` |
| Audio cache | `data/cache/audio-<rate>hz/`: `samples.npy` (int16, all clips end to end) and `index.csv` (path, start, length), written by `voice-emotion cache-audio` and read only by `voice_emotion.waveforms` | `tests/test_waveforms.py` |
| Log-mel image | `features.LogMel`: `[batch, samples]` to `[batch, n_mels, 1 + samples // hop]`, standardised per image, float32, no saved state; matches librosa | `tests/test_features.py` |
| Speaker folds | `splits/speaker_folds.csv`: one row per speaker (id, corpus, gender, fold), written once by `voice-emotion make-folds` and committed | `tests/data/test_folds.py` |
| Clip list | `data.prepare.list_clips(config)`: every downloaded clip with a configured emotion, its path relative to `data.root`; a speaker without a fold is an error | `tests/data/test_prepare.py` |
| Model | `models.build_model(config, name)`: an `EmotionNet` (`LogMel`, SpecAugment, backbone) mapping waveforms `[batch, samples]` of any length to class scores `[batch, labels]`; `front_end` gives the image it classifies | `tests/models/test_models.py` |
| Split | `data.folds.split_clips`: test fold `k`, validation fold `k + 1` (mod `n_folds`), training on the rest | `tests/data/test_folds.py` |
| Run folder | `runs/<time>-<model>-fold<k>/`: `config.yaml`, `run.json`, `history.csv`, `metrics.json`, `predictions.csv`, `probabilities.npy`, `weights.pt`; written and read only by `voice_emotion.training.runs`. A run without `metrics.json` crashed; a run with `git_dirty` set is not reported | `tests/training/test_train.py`, `tests/test_reports.py` |
| Report | `reports/`: `results.md`, `results.json` and `confusion-<model>.png`, written by `voice-emotion report` from the clean finished runs, at most one per model and test fold; committed | `tests/test_reports.py` |
| Model bundle | A folder with `weights.pt` (one run's state dict, unchanged) and `model_card.json` (model name, the run's config without downloads, `run.json` and `metrics.json`), written by `voice-emotion bundle` from the run with the best validation UAR, read only by `voice_emotion.bundle.load_bundle` | `tests/test_bundle.py` |
| Prediction | `ModelBundle.predict`: a mono float32 waveform at `features.sample_rate`, at least 1 s long, gives probabilities in label order, averaged over 3 s windows that overlap by half, and the log-mel image of the waveform it shows (a short recording centred in 3 s of silence, a long one whole) | `tests/test_bundle.py` |
| Demo page | `demo.build_demo(models, badge=..., run_on_gpu=...)`: the bundles from `demo.load_models` (best validation UAR first, same features and labels, at most two), launched with `demo.launch_options()`; recordings of 1 to 30 s; the networks run only inside `run_on_gpu` | `tests/demo/` |
| Space | `deploy/space/`: `app.py` loads the bundles of the Hub repository `JoaoK90/voice-emotion-cnn` on `cuda` and passes `spaces.GPU` as `run_on_gpu`; `requirements.txt` pins a commit of this package and PyTorch 2.13, the newest that ZeroGPU runs; `README.md` pins the Gradio version of `uv.lock` | `tests/test_deploy.py` |
