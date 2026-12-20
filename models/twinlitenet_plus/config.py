"""TwinLiteNet+ model configurations.

Channel values follow Table 1 of the TwinLiteNet+ paper.  They are kept as
named fields so the encoder and decoder stages cannot be confused through a
single generic channel list.
"""

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class TwinLiteNetPlusConfig:
    name: str
    p: int
    q: int

    initial_conv: int
    second_conv: int
    first_stride_esp: int
    p_desp: int
    intermediate_conv: int
    second_stride_esp: int
    q_desp: int
    final_encoder_conv: int
    pcaa: int
    post_pcaa_conv: int
    first_ucb: int
    second_ucb: int
    usb_output: int = 2

    input_channels: int = 3
    num_classes: int = 2

    def __post_init__(self) -> None:
        for field_name in (
            "initial_conv",
            "second_conv",
            "first_stride_esp",
            "p_desp",
            "intermediate_conv",
            "second_stride_esp",
            "q_desp",
            "final_encoder_conv",
            "pcaa",
            "post_pcaa_conv",
            "first_ucb",
            "second_ucb",
            "usb_output",
            "input_channels",
            "num_classes",
        ):
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be positive")

        if self.p <= 0 or self.q <= 0:
            raise ValueError("P and Q must be positive")

    @property
    def stride(self) -> int:
        return 8


NANO = TwinLiteNetPlusConfig(
    name="nano",
    p=1,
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

SMALL = TwinLiteNetPlusConfig(
    name="small",
    p=2,
    q=3,
    initial_conv=8,
    second_conv=16,
    first_stride_esp=32,
    p_desp=32,
    intermediate_conv=64,
    second_stride_esp=64,
    q_desp=64,
    final_encoder_conv=32,
    pcaa=32,
    post_pcaa_conv=16,
    first_ucb=8,
    second_ucb=8,
)

MEDIUM = TwinLiteNetPlusConfig(
    name="medium",
    p=3,
    q=5,
    initial_conv=16,
    second_conv=32,
    first_stride_esp=64,
    p_desp=64,
    intermediate_conv=128,
    second_stride_esp=128,
    q_desp=128,
    final_encoder_conv=64,
    pcaa=64,
    post_pcaa_conv=32,
    first_ucb=16,
    second_ucb=8,
)

LARGE = TwinLiteNetPlusConfig(
    name="large",
    p=5,
    q=7,
    initial_conv=32,
    second_conv=64,
    first_stride_esp=128,
    p_desp=128,
    intermediate_conv=256,
    second_stride_esp=256,
    q_desp=256,
    final_encoder_conv=128,
    pcaa=128,
    post_pcaa_conv=64,
    first_ucb=32,
    second_ucb=8,
)


TWINLITENET_PLUS_CONFIGS: Dict[str, TwinLiteNetPlusConfig] = {
    "nano": NANO,
    "small": SMALL,
    "medium": MEDIUM,
    "large": LARGE,
}


def get_config(name: str) -> TwinLiteNetPlusConfig:
    """Return a named TwinLiteNet+ configuration."""
    try:
        return TWINLITENET_PLUS_CONFIGS[name.lower()]
    except KeyError as exc:
        valid = ", ".join(TWINLITENET_PLUS_CONFIGS)
        raise ValueError(f"Unknown TwinLiteNet+ config {name!r}; choose one of: {valid}") from exc
