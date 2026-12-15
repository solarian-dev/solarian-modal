"""The ``modal:`` block of a train config."""

from __future__ import annotations

import os

from pydantic import BaseModel, ConfigDict, Field


class ModalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gpu_type: str = "A100-80GB"
    gpus: int = 1
    cpu: float = 16.0
    # MiB.
    memory: int = 65536
    # Holds uploaded inputs under /files and run outputs under /outputs.
    volume: str = "solarian-data"
    # Names of Secrets created in the Modal workspace.
    secrets: list[str] = Field(default_factory=list)
    # Local environment variables copied into the container, on top of what
    # the run's tracking backends need (WANDB_API_KEY for wandb, the Base URL
    # and token for solarian_base), which is always forwarded.
    forward_env: list[str] = Field(default_factory=list)
    # A profile of ~/.modal.toml; null uses the active one.
    profile: str | None = None
    # Seconds; Modal caps a function at 24 h.
    timeout: int = 86400
    mixed_precision: str = "bf16"
    app_name: str = "solarian-train"


def configured_backend(cfg: dict) -> str | list[str] | None:
    """The tracking backend a train config names.

    UMI-style configs carry a Hydra ``logging:`` block, the framework's
    trainers a ``logger:`` one.
    """
    logging_cfg = cfg.get("logging")
    if isinstance(logging_cfg, dict) and logging_cfg.get("backend"):
        return logging_cfg["backend"]
    logger_cfg = cfg.get("logger")
    if isinstance(logger_cfg, dict) and logger_cfg.get("type"):
        return logger_cfg["type"]
    return None


def forwarded_env(names: list[str], backend: str | list[str] | None = None) -> dict[str, str]:
    """Values of ``names`` from the local environment, plus what tracking needs.

    Raises when one is missing: a run that cannot log in to its tracker fails
    only after the image builds and the data loads.
    """
    from solarian.tracking import forward_env as tracking_env

    env = tracking_env(backend)
    missing = []
    for name in names:
        value = os.environ.get(name)
        if value is None and name == "WANDB_API_KEY":
            from solarian.tracking.backends.wandb import wandb_netrc_key

            value = wandb_netrc_key()
        if value is None:
            missing.append(name)
        else:
            env[name] = value
    if missing:
        raise ValueError(
            f"modal.forward_env: {', '.join(missing)} not set locally. Export it, "
            "or drop it from modal.forward_env if the run does not need it."
        )
    return env
