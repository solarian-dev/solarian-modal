"""The ``modal:`` block of a train config."""

from __future__ import annotations

import netrc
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
    # Local environment variables copied into the container. WANDB_API_KEY
    # falls back to the api.wandb.ai entry of ~/.netrc that `wandb login` writes.
    forward_env: list[str] = Field(default_factory=lambda: ["WANDB_API_KEY"])
    # A profile of ~/.modal.toml; null uses the active one.
    profile: str | None = None
    # Seconds; Modal caps a function at 24 h.
    timeout: int = 86400
    mixed_precision: str = "bf16"
    app_name: str = "solarian-train"


def forwarded_env(names: list[str]) -> dict[str, str]:
    """Values of ``names`` from the local environment.

    Raises when one is missing: a run that cannot log in to wandb fails only
    after the image builds and the data loads.
    """
    env = {}
    missing = []
    for name in names:
        value = os.environ.get(name)
        if value is None and name == "WANDB_API_KEY":
            value = _wandb_netrc_key()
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


def _wandb_netrc_key() -> str | None:
    try:
        auth = netrc.netrc().authenticators("api.wandb.ai")
    except (FileNotFoundError, netrc.NetrcParseError):
        return None
    return auth[2] if auth else None
