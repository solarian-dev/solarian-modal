"""``solarian modal-serve`` — ``solarian run-service`` as a Modal web endpoint."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from solarian.cli import BaseCommand, CommandRegistry
from solarian_modal.upload import DATA_DIR


@CommandRegistry.register('modal-serve')
class ModalServeCommand(BaseCommand):
    category = "Controller"
    uses_config = False
    help = "Serve a project conf's server (tracker, policy) as a Modal web endpoint."
    description = """
    Resolves <conf_or_service> exactly as solarian run-service does, then
    deploys that server to Modal behind an HTTPS URL that stays the same for
    the label: redeploying with a new checkpoint keeps the robot's conf valid.
    The endpoint scales to zero when idle, so the first request after a pause
    waits for a cold start; --min-containers 1 keeps one warm, on a GPU billed
    while it runs.

    The checkpoint is a path on the volume (/data/...), or a local file,
    uploaded to the volume's /files first. When SOLARIAN_ENDPOINT_TOKEN is set
    the server requires it as a bearer token; without it the URL is open to
    anyone who has it.

    `solarian modal-serve stop <label>` takes the endpoint down.
    """
    usage = "<conf_or_service> --label LABEL [options] [-- server args...] | stop <label>"
    options = {
        "--label LABEL": "Stable part of the URL, https://<workspace>--<label>.modal.run.",
        "--checkpoint PATH": "Checkpoint to serve: /data/... on the volume, or a local file to upload.",
        "--gpu TYPE": "Modal GPU type (default T4); 'none' for a CPU container.",
        "--min-containers N": "Containers kept warm while idle (default 0).",
        "--scaledown S": "Seconds a container stays up after its last request (default 300).",
        "--region NAME": "Modal region to run in (us-east), near the robots that call it; default: anywhere.",
        "--startup-timeout S": "Seconds the server may take to load and open its port (default 900).",
        "--volume NAME": "Volume mounted at /data (default solarian-data).",
        "--forward-env A,B": "Local environment variables copied into the container (HF_TOKEN).",
        "--profile NAME": "A profile of ~/.modal.toml (default: the active one).",
        "--report PATH": "Write {app_name, app_id, url, label, service, checkpoint} as JSON.",
    }
    examples = (
        "solarian modal-serve bbox_tracker --label bbox-tracker",
        "solarian modal-serve umi_target --label pick --checkpoint models/pick/checkpoints/latest.ckpt",
        "solarian modal-serve umi_target --label pick --checkpoint /data/outputs/pick/checkpoints/latest.ckpt --min-containers 1",
        "solarian modal-serve umi_target --label pick --region us-east",
        "solarian modal-serve stop pick",
    )

    def parse_args(self, argv: list[str]) -> list[str]:
        server_args: list[str] = []
        if "--" in argv:
            split = argv.index("--")
            argv, server_args = argv[:split], argv[split + 1:]
        self.stop_label = None
        if argv[:1] == ["stop"]:
            parser = argparse.ArgumentParser(prog="solarian modal-serve stop")
            parser.add_argument("label")
            parser.add_argument("--profile", default=None)
            ns = parser.parse_args(argv[1:])
            self.stop_label = ns.label
            self.profile = ns.profile
            return []
        parser = argparse.ArgumentParser(prog="solarian modal-serve")
        parser.add_argument("name")
        parser.add_argument("--label", required=True)
        parser.add_argument("--checkpoint", "-c", default=None)
        parser.add_argument("--gpu", default="T4")
        parser.add_argument("--min-containers", type=int, default=0)
        parser.add_argument("--scaledown", type=int, default=300)
        parser.add_argument("--region", default=None)
        parser.add_argument("--startup-timeout", type=int, default=900)
        parser.add_argument("--volume", default="solarian-data")
        parser.add_argument("--forward-env", default="")
        parser.add_argument("--profile", default=None)
        parser.add_argument("--report", default=None)
        self.ns = parser.parse_args(argv)
        self.server_args = server_args
        self.profile = self.ns.profile
        return []

    def handle(self, cfg) -> None:
        # Read by modal when it is first imported.
        if self.profile:
            os.environ["MODAL_PROFILE"] = self.profile
        from solarian_modal import serve

        if self.stop_label is not None:
            try:
                stopped = serve.stop(self.stop_label)
            except RuntimeError as exc:
                print(f"\nmodal-serve: {exc}")
                sys.exit(1)
            print(f"Stopped {serve.app_name(self.stop_label)}." if stopped
                  else f"{serve.app_name(self.stop_label)} is not deployed.")
            return

        from solarian.services.launch import resolve_server
        from solarian.services.server import TOKEN_ENV
        from solarian.services.service import discover_services

        ns = self.ns
        try:
            options = serve.ServeOptions(
                label=ns.label,
                gpu_type=None if ns.gpu.lower() == "none" else ns.gpu,
                min_containers=ns.min_containers,
                scaledown_s=ns.scaledown,
                startup_timeout_s=ns.startup_timeout,
                volume=ns.volume,
                region=ns.region,
            )
            env = local_env([n for n in ns.forward_env.split(",") if n])
            checkpoint, uploads = container_checkpoint(ns.checkpoint)
            spec = resolve_server(ns.name, checkpoint=checkpoint)
            if spec.checkpoint and not is_container_checkpoint(spec.checkpoint):
                raise ValueError(
                    f"{ns.name}'s checkpoint {spec.checkpoint} is neither on the volume ({DATA_DIR}/...), "
                    "a local file, nor a bare filename the server finds in its models directory. "
                    "Pass --checkpoint."
                )
        except ValueError as exc:
            print(f"\nmodal-serve: {exc}")
            sys.exit(1)
        spec.args += self.server_args

        token = os.environ.get(TOKEN_ENV)
        if token:
            env[TOKEN_ENV] = token
        else:
            print(f"Warning: {TOKEN_ENV} is not set, so the endpoint will answer anyone with its URL.")
        if uploads:
            from solarian_modal.upload import open_volume, upload_all

            print(f"Volume {options.volume}:")
            upload_all(open_volume(options.volume), uploads)
        deployed = serve.deploy(spec, discover_services()[spec.service], options, env)
        if ns.report:
            with open(ns.report, "w") as f:
                json.dump({
                    **deployed,
                    "label": options.label,
                    "service": spec.service,
                    "checkpoint": spec.checkpoint,
                }, f, indent=2)


def local_env(names: list[str]) -> dict[str, str]:
    """``names`` from this environment; a server has no tracking backend to add any."""
    missing = [name for name in names if name not in os.environ]
    if missing:
        raise ValueError(f"--forward-env: {', '.join(missing)} not set locally.")
    return {name: os.environ[name] for name in names}


def is_container_checkpoint(checkpoint: str) -> bool:
    """Whether the container can open ``checkpoint``: a path on the volume, or a
    bare filename the server looks up (and may download) in ``models_dir``,
    which the image puts on the volume."""
    return checkpoint.startswith(DATA_DIR + "/") or len(Path(checkpoint).parts) == 1


def container_checkpoint(checkpoint: str | None):
    """``checkpoint`` as the container sees it, and the upload a local file needs."""
    if checkpoint is None or checkpoint.startswith(DATA_DIR + "/"):
        return checkpoint, []
    from solarian_modal.upload import plan_uploads

    local = Path(checkpoint).expanduser()
    if not local.exists():
        return checkpoint, []
    # Absolute, so plan_uploads sees a path even for a bare filename.
    rewritten, uploads = plan_uploads({"checkpoint": str(local.absolute())})
    return rewritten["checkpoint"], uploads
