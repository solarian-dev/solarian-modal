import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from solarian.core.ai.system1.policy_trainer import ModalSpec
from solarian_modal.config import ModalConfig, forwarded_env
from solarian_modal.launcher import build_image


def test_defaults_forward_the_wandb_key():
    cfg = ModalConfig()
    assert cfg.gpu_type == "A100-80GB" and cfg.gpus == 1
    assert cfg.forward_env == ["WANDB_API_KEY"]
    with pytest.raises(ValueError):
        ModalConfig(enabled=True)


def test_wandb_key_falls_back_to_netrc(tmp_path, monkeypatch):
    netrc = tmp_path / ".netrc"
    netrc.write_text("machine api.wandb.ai\n  login user\n  password secret123\n")
    netrc.chmod(0o600)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("WANDB_API_KEY", raising=False)

    assert forwarded_env(["WANDB_API_KEY"]) == {"WANDB_API_KEY": "secret123"}
    monkeypatch.setenv("WANDB_API_KEY", "from_env")
    assert forwarded_env(["WANDB_API_KEY"]) == {"WANDB_API_KEY": "from_env"}


def test_missing_forwarded_variable_raises(monkeypatch):
    monkeypatch.delenv("SOME_TOKEN", raising=False)
    with pytest.raises(ValueError, match="SOME_TOKEN"):
        forwarded_env(["SOME_TOKEN"])


class FakeImage:
    calls: list = []

    @classmethod
    def debian_slim(cls, python_version):
        cls.calls = [("debian_slim", python_version)]
        return cls()

    def __getattr__(self, name):
        def record(*args, **kwargs):
            FakeImage.calls.append((name, args, kwargs))
            return self
        return record


def test_image_ships_local_sources_with_package_data(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(Image=FakeImage))
    local = f"{sys.version_info.major}.{sys.version_info.minor}"

    build_image(ModalSpec(python_version=local, apt_packages=["ffmpeg"], env={"A": "1"}))

    names = [c[0] for c in FakeImage.calls]
    assert names == ["debian_slim", "apt_install", "pip_install", "env", "add_local_python_source"]
    sources = FakeImage.calls[-1]
    assert sources[1] == ("solarian", "solarian_modal")
    ignore = sources[2]["ignore"]
    assert not ignore(Path("solarian/templates/train.yaml"))
    assert ignore(Path("solarian/__pycache__/x.cpython-310.pyc"))


def test_python_version_must_match_local():
    with pytest.raises(ValueError, match="same minor version"):
        build_image(ModalSpec(python_version="2.7"))
