"""Emotion Studio on a Hugging Face ZeroGPU Space.

The Space installs the ``voice-emotion`` package from GitHub, pinned in
``requirements.txt``, and downloads the model bundles from the Hub. The
networks run on the GPU only inside the classify step; reading the audio and
drawing stay on the CPU.
"""

from pathlib import Path

import spaces  # ZeroGPU has to start before torch is imported, here by voice_emotion.
from huggingface_hub import snapshot_download

from voice_emotion.demo import build_demo, launch_options, load_models

MODEL_REPO = "JoaoK90/voice-emotion-cnn"
# An analysis takes well under a second on the GPU, and a short slot keeps the queue moving.
GPU_SECONDS = 20

# ZeroGPU wants the weights on "cuda" from the start; a real GPU is attached during each call.
models = [bundle.to("cuda") for bundle in load_models(Path(snapshot_download(MODEL_REPO)))]
demo = build_demo(models, badge="ZeroGPU", run_on_gpu=spaces.GPU(duration=GPU_SECONDS))

if __name__ == "__main__":
    demo.launch(max_file_size="20mb", **launch_options())
