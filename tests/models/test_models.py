from typing import get_args

import pytest
import torch
from torch import nn

from voice_emotion.config import Config, ModelConfig, ResNetConfig
from voice_emotion.models import BACKBONES, build_model
from voice_emotion.models.resnet import ResNetTransfer


@pytest.fixture
def offline_config(default_config: Config) -> Config:
    """The default models, with ResNet built without downloading ImageNet weights."""
    models = {
        name: settings.model_copy(update={"pretrained": False})
        if isinstance(settings, ResNetConfig)
        else settings
        for name, settings in default_config.models.items()
    }
    return default_config.model_copy(update={"models": models})


def _trainable(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


@pytest.mark.parametrize("name", ["m1", "m2", "m2_finetuned", "m3"])
@pytest.mark.parametrize("seconds", [1.0, 3.0, 4.7])
def test_every_model_scores_each_class_for_any_duration(
    offline_config: Config, name: str, seconds: float
) -> None:
    model = build_model(offline_config, name).eval()

    scores = model(torch.randn(2, int(seconds * 16_000)))

    assert scores.shape == (2, 6)
    assert torch.isfinite(scores).all()


def test_every_architecture_of_the_config_type_has_a_builder() -> None:
    assert set(BACKBONES) == set(get_args(ModelConfig))


def test_model_1_has_the_size_of_slide_17(offline_config: Config) -> None:
    model = build_model(offline_config, "m1")

    assert 1.1e6 < _trainable(model) < 1.3e6


def test_a_frozen_backbone_trains_only_the_new_head(offline_config: Config) -> None:
    model = build_model(offline_config, "m2")
    backbone = model.backbone
    assert isinstance(backbone, ResNetTransfer)

    assert _trainable(model) == _trainable(backbone.backbone.fc) == 512 * 6 + 6


def test_a_frozen_backbone_keeps_its_batch_norm_statistics(offline_config: Config) -> None:
    model = build_model(offline_config, "m2").train()
    before = {k: v.clone() for k, v in model.state_dict().items() if "running_mean" in k}

    model(torch.randn(4, 16_000))

    after = model.state_dict()
    assert all(torch.equal(value, after[key]) for key, value in before.items())
    assert model.augment.training


def test_fine_tuning_trains_every_layer(offline_config: Config) -> None:
    model = build_model(offline_config, "m2_finetuned")

    assert _trainable(model) == sum(p.numel() for p in model.parameters()) > 11e6


def test_build_model_names_the_models_it_knows(offline_config: Config) -> None:
    with pytest.raises(ValueError, match="unknown model 'm9'; the config defines m1, m2"):
        build_model(offline_config, "m9")


def test_the_front_end_gives_the_image_the_backbone_sees(offline_config: Config) -> None:
    model = build_model(offline_config, "m1").eval()

    image = model.front_end(torch.randn(1, 48_000))

    assert image.shape == (1, 64, 301)
