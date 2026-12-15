"""Deploy a project's server as a persistent Modal web endpoint.

The server is the one ``solarian run-service`` starts locally, unchanged:
``python -m <server_module> --host 0.0.0.0 --port 8000 ...`` inside a
``@modal.web_server``. The app is deployed, not run, so it outlives this
process, scales to zero when idle, and keeps its URL across redeploys under
the same label.
"""

from __future__ import annotations

import dataclasses
import re
import subprocess
import sys
from dataclasses import dataclass

from solarian.core.ai.system1.policy_trainer import ModalSpec
from solarian.services.launch import ServerSpec
from solarian_modal.launcher import build_image, merge_requirements
from solarian_modal.upload import DATA_DIR, open_volume

#: Port the server binds inside the container; Modal routes the URL to it.
PORT = 8000
#: Name of the web function in every serve app.
FUNCTION_NAME = "serve"
#: Model downloads (Hugging Face, torch hub, a server's ./checkpoints) land
#: here on the volume, so a cold start does not fetch them again.
CACHE_DIR = f"{DATA_DIR}/cache"
#: Where add_local_python_source puts the shipped packages; on the path
#: explicitly because the server runs from its cache directory, not /root.
SOURCE_DIR = "/root"
#: Where an image build runs a server's --warm-up.
WARM_UP_DIR = "/opt/warm-up"
APP_PREFIX = "solarian-serve"
SERVER_REQUIREMENTS = ["fastapi", "uvicorn"]
# Modal joins the workspace and the label into one DNS label of at most 63
# characters, so a long label is rejected at deploy time.
_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,48}[a-z0-9])?$")


@dataclass
class ServeOptions:
    #: Stable part of the URL: https://<workspace>--<label>.modal.run.
    label: str
    #: Modal GPU type, or None for a CPU-only container.
    gpu_type: str | None = "T4"
    #: Containers kept running while idle; 0 scales to zero.
    min_containers: int = 0
    #: Seconds a container stays up after its last request.
    scaledown_s: int = 300
    #: Seconds the server may take to load its model and open its port.
    startup_timeout_s: int = 900
    volume: str = "solarian-data"
    #: Modal region the container runs in (``us-east``), closest to the robots
    #: that call it; None lets Modal place it. Pinning costs more per second.
    region: str | None = None

    def __post_init__(self) -> None:
        if not _LABEL_RE.match(self.label):
            raise ValueError(
                f"Label {self.label!r} must be lowercase letters, digits and dashes, "
                "at most 50 characters, not starting or ending with a dash."
            )


def app_name(label: str) -> str:
    return f"{APP_PREFIX}-{label}"


def container_command(spec: ServerSpec) -> list[str]:
    """``spec``'s command as the container runs it: its own python, Modal's port."""
    return ["python", *dataclasses.replace(spec, host="0.0.0.0", port=PORT).command()[1:]]


def serve_image_spec(service_cls: type, module: str) -> ModalSpec:
    """The service's own ModalSpec, else one shipping the server's package.

    Either way the image gets the web stack the server imports lazily, and
    model caches on the volume.
    """
    package = module.split(".")[0]
    spec = service_cls.modal_spec() or ModalSpec()
    if package not in spec.local_python_packages:
        spec.local_python_packages.append(package)
    spec.pip_packages = merge_requirements(spec.pip_packages, SERVER_REQUIREMENTS)
    spec.env = {
        **spec.env,
        "HF_HOME": f"{CACHE_DIR}/huggingface",
        "TORCH_HOME": f"{CACHE_DIR}/torch",
        # solarian.utils.models.models_dir: a server's published weights.
        "SOLARIAN_MODELS_DIR": f"{CACHE_DIR}/models",
        "PYTHONPATH": SOURCE_DIR,
    }
    return spec


def serve_image(spec: ServerSpec, service_cls: type, gpu_type: str | None):
    """The server's image; with ``bake_warm_up``, after a ``--warm-up`` run on
    ``gpu_type`` (compiled kernels only load on the GPU type they were built for)."""
    import shlex

    image_spec = serve_image_spec(service_cls, spec.module)
    bake = image_spec.bake_warm_up and gpu_type is not None
    image = build_image(image_spec, copy_sources=bake)
    if bake:
        # Its own directory: checkpoints it downloads stay out of the server's on the volume.
        warm_up = shlex.join([*container_command(spec), "--warm-up"])
        image = image.run_commands(f"mkdir -p {WARM_UP_DIR} && cd {WARM_UP_DIR} && {warm_up}", gpu=gpu_type)
    return image


def deploy(spec: ServerSpec, service_cls: type, options: ServeOptions, env: dict[str, str]) -> dict[str, str]:
    """Deploy ``spec`` under ``options.label``; returns ``{app_name, app_id, url}``.

    ``env`` reaches the server as a Modal Secret: ``SOLARIAN_ENDPOINT_TOKEN``,
    and the credentials it downloads weights with.
    """
    import modal

    command = container_command(spec)
    workdir = f"{CACHE_DIR}/{spec.service}"
    name = app_name(options.label)
    app = modal.App(name, image=serve_image(spec, service_cls, options.gpu_type))
    secrets = [modal.Secret.from_dict(env)] if env else []

    # One container per endpoint: a policy server keeps per-episode state
    # (reset, observation history) that a second replica would not share,
    # and every replica would hold its own GPU.
    @app.function(
        serialized=True,
        name=FUNCTION_NAME,
        gpu=options.gpu_type,
        volumes={DATA_DIR: open_volume(options.volume)},
        secrets=secrets,
        min_containers=options.min_containers,
        max_containers=1,
        region=options.region,
        scaledown_window=options.scaledown_s,
        timeout=86400,
    )
    @modal.concurrent(max_inputs=64)
    @modal.web_server(PORT, startup_timeout=options.startup_timeout_s, label=options.label)
    def serve() -> None:
        import os
        import subprocess

        os.makedirs(workdir, exist_ok=True)
        print(">>>", " ".join(command), flush=True)
        subprocess.Popen(command, cwd=workdir)

    with modal.enable_output():
        app.deploy(name=name)
    url = serve.get_web_url()
    print(f"\nServing {spec.service} at {url}")
    return {"app_name": name, "app_id": app.app_id, "url": url}


def deployed_url(label: str) -> str | None:
    """URL of the endpoint deployed under ``label``, or None when none is.

    Reads the app's record only; it does not wake a scaled-down container.
    """
    import modal
    from modal.exception import NotFoundError

    try:
        return modal.Function.from_name(app_name(label), FUNCTION_NAME).hydrate().get_web_url()
    except NotFoundError:
        return None


def stop(label: str) -> bool:
    """Stop the app serving ``label``; False when none is deployed."""
    if deployed_url(label) is None:
        return False
    completed = subprocess.run(
        [sys.executable, "-m", "modal", "app", "stop", app_name(label), "--yes"],
        capture_output=True, text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"modal app stop {app_name(label)} failed:\n{(completed.stdout + completed.stderr).strip()}")
    return True
