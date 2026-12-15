"""``solarian modal-train`` — ``solarian train`` on Modal GPUs."""

from __future__ import annotations

import json
import os
import sys

from solarian.cli import BaseCommand, CommandRegistry
from solarian.core.ai.system1.trainer_registry import load_train_config
from solarian_modal.config import ModalConfig, configured_backend, forwarded_env
from solarian_modal.launcher import launch, tracker_modules
from solarian_modal.upload import DATA_DIR, open_volume, plan_uploads, unresolved_refs, upload_all


@CommandRegistry.register('modal-train')
class ModalTrainCommand(BaseCommand):
    category = "Training & Data"
    setup_modules = ()
    help = "Run a train config on Modal GPUs as a detached job."
    description = """
    Takes the same training file as solarian train, plus a modal: block (GPU type and
    count, volume, profile, secrets). Local files the config names are uploaded
    to the volume under /files once and the config is rewritten to point at
    them. Checkpoints go to /outputs/<job_name> on the volume.

    The job is detached: the command returns once it is spawned, and the run
    keeps going after this terminal closes. Call it once per config to run
    several jobs in parallel. Follow a run with `modal app logs <app id>` and
    fetch results with `modal volume get <volume> /outputs/<job_name>`.

    The credentials the run's tracking backend needs (logging.backend, or
    logger.type) are forwarded into the container: WANDB_API_KEY for wandb,
    the Solarian Base URL and token for solarian_base.

    For a quick end-to-end check, override the job name and the trainer's step
    budget, e.g. job_name=<name>_smoke training.num_epochs=2
    task.samples_per_epoch=640 for UMI.
    """
    options = {
        "--report PATH": "Write {app_id, call_id, volume, output_dir, config} as JSON once spawned.",
    }
    examples = (
        "solarian modal-train --conf conf/training/umi_pick",
        "solarian modal-train --conf conf/training/umi_pick job_name=umi_smoke",
        "solarian modal-train --conf conf/training/umi_pick modal.gpus=4 batch_size=512",
        "solarian modal-train --conf conf/training/umi_pick logging.backend=solarian_base",
    )

    # The trainer's own resolvers have to be registered first.
    resolve_config = False

    def parse_args(self, argv: list[str]) -> list[str]:
        self.report_path = None
        overrides = []
        tokens = iter(argv)
        for token in tokens:
            if token == "--report":
                self.report_path = next(tokens, None)
            elif token.startswith("--report="):
                self.report_path = token.split("=", 1)[1]
            else:
                overrides.append(token)
        return overrides

    def handle(self, cfg) -> None:
        try:
            trainer_cls, cfg_dict, train_cfg = load_train_config(cfg)
            modal_cfg = ModalConfig.model_validate(cfg_dict.get("modal") or {})
            job_name = cfg_dict.get("job_name")
            if not job_name:
                raise ValueError("The training file must set job_name.")
            refs = unresolved_refs(cfg_dict)
            if refs:
                raise ValueError(
                    f"{', '.join(refs)}: Solarian Base refs, which Base resolves before it runs modal-train. "
                    "If Base launched this job, its train worker runs older code: restart Base's workers."
                )
            # Here rather than in the container, where a bad input fails only
            # after the GPUs are booked. Paths on the volume are the run's to check.
            print("Checking the inputs...", flush=True)
            trainer_cls(train_cfg).check_inputs(skip=lambda path: path.startswith(f"{DATA_DIR}/"))
            cfg_dict["output_dir"] = f"{DATA_DIR}/outputs/{job_name}"
            cfg_dict, uploads = plan_uploads(cfg_dict)
            backend = configured_backend(cfg_dict)
            env = forwarded_env(modal_cfg.forward_env, backend)
            extra_modules = tracker_modules(backend)
        except (ValueError, FileNotFoundError) as e:
            print(f"\nmodal-train: {e}")
            sys.exit(1)

        # Read by modal when it is first imported.
        if modal_cfg.profile:
            os.environ["MODAL_PROFILE"] = modal_cfg.profile
        print(f"Volume {modal_cfg.volume}:")
        upload_all(open_volume(modal_cfg.volume), uploads)
        spawned = launch(trainer_cls, cfg_dict, modal_cfg, env, extra_modules)
        if self.report_path:
            with open(self.report_path, "w") as f:
                json.dump({
                    **spawned,
                    "volume": modal_cfg.volume,
                    "output_dir": cfg_dict["output_dir"],
                    "config": cfg_dict,
                }, f, indent=2)
