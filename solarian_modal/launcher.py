"""Build a Modal image from a trainer's ModalSpec and spawn a detached run."""

from __future__ import annotations

import importlib.metadata
import json
import sys
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from solarian.core.ai.system1.policy_trainer import ModalSpec
from solarian_modal.config import ModalConfig
from solarian_modal.upload import DATA_DIR

# Some requirements of the local packages build from source on Linux
# (evdev, pulled in by pynput).
BASE_APT_PACKAGES = ["build-essential"]

# The container's environment, for requirement markers like
# `platform_system != "Darwin"`. extra="" drops optional-dependency entries.
_CONTAINER_MARKERS = {
    "sys_platform": "linux",
    "platform_system": "Linux",
    "os_name": "posix",
    "platform_machine": "x86_64",
    "extra": "",
}


def _distribution_name(module: str) -> str:
    names = importlib.metadata.packages_distributions().get(module)
    if names:
        return names[0]
    # Editable installs often register no top-level module mapping.
    guess = module.replace("_", "-")
    try:
        importlib.metadata.distribution(guess)
    except importlib.metadata.PackageNotFoundError:
        raise ValueError(
            f"{module} is not an installed distribution. `pip install -e` it so "
            "its requirements can be read."
        ) from None
    return guess


def local_requirements(modules: list[str]) -> list[str]:
    """Runtime requirements of the distributions providing ``modules``.

    Requirements on one another are dropped: those packages ship as source.
    """
    dists = [_distribution_name(m) for m in modules]
    local = {canonicalize_name(d) for d in dists}
    requirements = []
    for dist in dists:
        for line in importlib.metadata.requires(dist) or []:
            req = Requirement(line)
            if canonicalize_name(req.name) in local:
                continue
            if req.marker is not None and not req.marker.evaluate(_CONTAINER_MARKERS):
                continue
            req.marker = None
            requirements.append(str(req))
    return requirements


def merge_requirements(pinned: list[str], extra: list[str]) -> list[str]:
    """``pinned`` followed by the entries of ``extra`` naming other projects."""
    seen = {canonicalize_name(Requirement(p).name) for p in pinned}
    merged = list(pinned)
    for line in extra:
        name = canonicalize_name(Requirement(line).name)
        if name not in seen:
            seen.add(name)
            merged.append(line)
    return merged


def _is_cache(path: Path) -> bool:
    return (
        path.suffix in (".pyc", ".pyo")
        or any(p == "__pycache__" or p.endswith(".egg-info") for p in path.parts)
    )


def image_packages(spec: ModalSpec, extra_modules: tuple[str, ...] = ()) -> tuple[list[str], list[str], list[str]]:
    """apt packages, pip requirements and local modules of the image.

    ``extra_modules`` are shipped on top of the trainer's: the plugins that
    provide the run's tracking backends.
    """
    modules = list(dict.fromkeys(
        [*spec.local_python_packages, "solarian", "solarian_modal", *extra_modules]
    ))
    pip = merge_requirements(spec.pip_packages, local_requirements(modules))
    pip = merge_requirements(pip, ["accelerate"])
    apt = list(dict.fromkeys([*BASE_APT_PACKAGES, *spec.apt_packages]))
    return apt, pip, modules


def build_image(spec: ModalSpec, extra_modules: tuple[str, ...] = (), copy_sources: bool = False):
    """The image ``spec`` describes. ``copy_sources`` copies the local packages into
    a layer rather than mounting them at start, which build steps after it need."""
    import modal

    local_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    if spec.python_version != local_python:
        raise ValueError(
            f"The trainer's ModalSpec asks for Python {spec.python_version} but this is "
            f"{local_python}. The launch function is pickled here and unpickled in the "
            "container, which needs the same minor version."
        )
    apt, pip, modules = image_packages(spec, extra_modules)
    image = modal.Image.debian_slim(python_version=spec.python_version).apt_install(*apt)
    # Modal caches each layer by its package list. The spec's own packages
    # (torch and the like) lead `pip` and get a layer of their own, so a change
    # to the local packages' requirements reinstalls only what follows them.
    declared, derived = pip[:len(spec.pip_packages)], pip[len(spec.pip_packages):]
    for layer in (declared, derived):
        if layer:
            image = image.pip_install(*layer)
    if spec.env:
        image = image.env(spec.env)
    # The default ignore drops every non-Python file, including the Hydra
    # configs and templates the packages read at runtime.
    return image.add_local_python_source(*modules, ignore=_is_cache, copy=copy_sources)


def tracker_modules(backend) -> tuple[str, ...]:
    """Top-level packages, other than solarian, providing the run's tracking backends."""
    from solarian.tracking import discover_trackers, resolve_backends

    trackers = discover_trackers()
    modules = (trackers[name].__module__.split(".")[0] for name in resolve_backends(backend))
    return tuple(dict.fromkeys(m for m in modules if m != "solarian"))


def launch(
    trainer_cls: type,
    cfg: dict,
    modal_cfg: ModalConfig,
    env: dict[str, str],
    extra_modules: tuple[str, ...] = (),
) -> dict[str, str]:
    """Spawn ``trainer_cls`` on ``cfg`` in a detached Modal app.

    ``cfg`` must already point at container paths, with ``output_dir`` on the
    volume. The function call keeps running after this process exits; the
    returned ``app_id`` and ``call_id`` follow and cancel it.
    """
    import modal

    output_dir = cfg["output_dir"]
    trainer_ref = f"{trainer_cls.__module__}:{trainer_cls.__qualname__}"
    volume_name = modal_cfg.volume
    num_processes = modal_cfg.gpus
    mixed_precision = modal_cfg.mixed_precision
    cfg_json = json.dumps(cfg, indent=2)

    image = build_image(trainer_cls.modal_spec(), extra_modules)
    app = modal.App(f"{modal_cfg.app_name}-{cfg['job_name']}", image=image)
    secrets = [modal.Secret.from_name(name) for name in modal_cfg.secrets]
    if env:
        secrets.append(modal.Secret.from_dict(env))
    gpu = modal_cfg.gpu_type if modal_cfg.gpus == 1 else f"{modal_cfg.gpu_type}:{modal_cfg.gpus}"

    @app.function(
        serialized=True,
        gpu=gpu,
        cpu=modal_cfg.cpu,
        memory=modal_cfg.memory,
        timeout=modal_cfg.timeout,
        volumes={DATA_DIR: modal.Volume.from_name(volume_name)},
        secrets=secrets,
    )
    def train_remote() -> None:
        import os
        import subprocess

        import modal

        volume = modal.Volume.from_name(volume_name)
        os.makedirs(output_dir, exist_ok=True)
        cfg_path = os.path.join(output_dir, "train_config.json")
        with open(cfg_path, "w") as f:
            f.write(cfg_json)
        cmd = [
            "accelerate", "launch",
            "--num_processes", str(num_processes),
            "--mixed_precision", mixed_precision,
            "-m", "solarian_modal.entry",
            "--trainer", trainer_ref,
            "--config", cfg_path,
        ]
        print(">>>", " ".join(cmd), flush=True)
        try:
            subprocess.run(cmd, check=True)
        finally:
            volume.commit()

    with modal.enable_output():
        with app.run(detach=True):
            call = train_remote.spawn()
            app_id = app.app_id
    print(f"\nSpawned {cfg['job_name']} (function call {call.object_id}).")
    print(f"Outputs: modal volume ls {volume_name} {output_dir.removeprefix(DATA_DIR)}")
    return {"app_id": app_id, "call_id": call.object_id}
