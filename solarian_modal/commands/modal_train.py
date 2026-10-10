"""``solarian modal-train`` — ``solarian train`` on Modal GPUs."""

from __future__ import annotations

import os
import sys

from omegaconf import OmegaConf

from solarian.cli import BaseCommand, CommandRegistry
from solarian.core.ai.system1.trainer_registry import get_trainer_class
from solarian_modal.config import ModalConfig, forwarded_env
from solarian_modal.launcher import launch
from solarian_modal.upload import DATA_DIR, plan_uploads, upload_all


@CommandRegistry.register('modal-train', 'train')
class ModalTrainCommand(BaseCommand):
    category = "Training & Data"
    setup_modules = ()
    help = "Run a train config on Modal GPUs as a detached job."
    description = """
    Takes the same config as solarian train, plus a modal: block (GPU type and
    count, volume, profile, secrets). Local files the config names are uploaded
    to the volume under /files once and the config is rewritten to point at
    them. Checkpoints go to /outputs/<job_name> on the volume.

    The job is detached: the command returns once it is spawned, and the run
    keeps going after this terminal closes. Call it once per config to run
    several jobs in parallel. Follow a run with `modal app logs <app id>` and
    fetch results with `modal volume get <volume> /outputs/<job_name>`.

    For a quick end-to-end check, override the job name and the trainer's step
    budget, e.g. job_name=<name>_smoke num_train_steps=10 steps_per_epoch=5.
    """
    examples = (
        "solarian modal-train --conf conf/train-umi",
        "solarian modal-train --conf conf/train-umi job_name=umi_smoke",
        "solarian modal-train modal.gpus=4 batch_size=512",
    )

    def handle(self, cfg) -> None:
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        try:
            modal_cfg = ModalConfig.model_validate(cfg_dict.pop("modal", None) or {})
            policy = cfg_dict.get("policy")
            job_name = cfg_dict.get("job_name")
            if not policy or not job_name:
                raise ValueError("The train config must set policy and job_name.")
            trainer_cls = get_trainer_class(policy)
            trainer_cls.config_class().model_validate(cfg_dict)
            cfg_dict["output_dir"] = f"{DATA_DIR}/outputs/{job_name}"
            cfg_dict, uploads = plan_uploads(cfg_dict)
            env = forwarded_env(modal_cfg.forward_env)
        except ValueError as e:
            print(f"\nmodal-train: {e}")
            sys.exit(1)

        # Read by modal when it is first imported.
        if modal_cfg.profile:
            os.environ["MODAL_PROFILE"] = modal_cfg.profile
        import modal

        volume = modal.Volume.from_name(modal_cfg.volume, create_if_missing=True)
        print(f"Volume {modal_cfg.volume}:")
        upload_all(volume, uploads)
        launch(trainer_cls, cfg_dict, modal_cfg, env)
