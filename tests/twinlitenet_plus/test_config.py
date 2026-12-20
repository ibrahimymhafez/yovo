"""Tests for TwinLiteNet+ model configurations."""

import pytest

from models.twinlitenet_plus.config import (
    TWINLITENET_PLUS_CONFIGS,
    TwinLiteNetPlusConfig,
    get_config,
)


EXPECTED = {
    "nano": (1, 1, (4, 8, 16, 16, 32, 32, 32, 16, 16, 8, 4, 4, 2)),
    "small": (2, 3, (8, 16, 32, 32, 64, 64, 64, 32, 32, 16, 8, 8, 2)),
    "medium": (3, 5, (16, 32, 64, 64, 128, 128, 128, 64, 64, 32, 16, 8, 2)),
    "large": (5, 7, (32, 64, 128, 128, 256, 256, 256, 128, 128, 64, 32, 8, 2)),
}


@pytest.mark.parametrize("name", ["nano", "small", "medium", "large"])
def test_named_config_matches_paper_table(name):
    config = get_config(name)
    p, q, channels = EXPECTED[name]

    actual = (
        config.initial_conv,
        config.second_conv,
        config.first_stride_esp,
        config.p_desp,
        config.intermediate_conv,
        config.second_stride_esp,
        config.q_desp,
        config.final_encoder_conv,
        config.pcaa,
        config.post_pcaa_conv,
        config.first_ucb,
        config.second_ucb,
        config.usb_output,
    )

    assert config.name == name
    assert (config.p, config.q) == (p, q)
    assert actual == channels


@pytest.mark.parametrize("name", ["nano", "small", "medium", "large"])
def test_config_is_frozen(name):
    config = get_config(name)
    with pytest.raises(Exception):
        config.p = 99


def test_all_registered_configs_have_unique_names():
    assert set(TWINLITENET_PLUS_CONFIGS) == {"nano", "small", "medium", "large"}


def test_unknown_config_is_rejected():
    with pytest.raises(ValueError, match=r"Unknown TwinLiteNet\+ config"):
        get_config("tiny")


def test_custom_config_validation():
    with pytest.raises(ValueError, match="P and Q must be positive"):
        TwinLiteNetPlusConfig(
            name="custom",
            p=0,
            q=1,
            initial_conv=4,
            second_conv=8,
            first_stride_esp=16,
            p_desp=16,
            intermediate_conv=32,
            second_stride_esp=32,
            q_desp=32,
            final_encoder_conv=16,
            pcaa=16,
            post_pcaa_conv=8,
            first_ucb=4,
            second_ucb=4,
        )


def test_stride_and_output_contract():
    for config in TWINLITENET_PLUS_CONFIGS.values():
        assert config.stride == 8
        assert config.input_channels == 3
        assert config.num_classes == 2
        assert config.usb_output == 2
