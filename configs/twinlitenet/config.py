"""Training configuration for TwinLiteNet.

Defaults follow the official repository (github.com/chequanghuy/TwinLiteNet)
and paper (arXiv:2307.10705v5), with extra fields for gradient accumulation,
mixed precision (AMP), and checkpointing on smaller GPUs.
"""
from dataclasses import asdict, dataclass
from typing import Optional, Tuple


@dataclass
class TrainConfig:
    # Input / model (TwinLiteNet requires H and W divisible by 8)
    img_height: int = 360
    img_width: int = 640
    in_channels: int = 3
    num_classes: int = 2
    model_p: int = 2
    model_q: int = 3
    feat_channels: int = 32

    # Training schedule (official repo defaults: 100 epochs, bs=16, lr=5e-4;
    # paper Sec. III.C reports bs=32 on RTX A5000 32 GB)
    max_epochs: int = 100
    batch_size: int = 16
    grad_accum_steps: int = 1
    lr: float = 5e-4
    betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 5e-4
    poly_power: float = 0.9

    # Loss hyperparameters (Focal + Tversky per head; configurable per task)
    focal_alpha: Optional[float] = 0.25
    focal_gamma: float = 2.0
    da_tversky_alpha: float = 0.7
    da_tversky_beta: float = 0.3
    ll_tversky_alpha: float = 0.7
    ll_tversky_beta: float = 0.3
    tversky_smooth: float = 1e-6
    tversky_reduction: str = "sum"
    loss_focal_weight: float = 1.0
    loss_tversky_weight: float = 1.0
    loss_da_weight: float = 1.0
    loss_ll_weight: float = 1.0
    ignore_index: Optional[int] = None

    # Runtime / hardware
    device: Optional[str] = None
    amp: bool = True
    grad_clip_norm: Optional[float] = None
    num_workers: int = 4
    pin_memory: bool = True
    seed: int = 42

    # Checkpointing & logging
    save_dir: str = "checkpoints/twinlitenet"
    save_every: int = 0
    val_interval: int = 1
    resume: Optional[str] = None

    # Smoke-test mode (used before Member 5 merges DataSet.py)
    synthetic: bool = False
    synthetic_train_size: int = 16
    synthetic_val_size: int = 8

    def to_dict(self) -> dict:
        return asdict(self)
