"""In-container entry point, run under ``accelerate launch`` by the launcher.

The trainer is imported by reference rather than through the
``solarian.trainers`` registry: the local packages ship as source, so their
entry points are not installed in the container.
"""

import argparse
import importlib
import json
import logging


def main(argv=None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s.%(msecs)03d [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="solarian-modal training entry point")
    parser.add_argument("--trainer", required=True, help="module:ClassName of the PolicyTrainer.")
    parser.add_argument("--config", required=True, help="Resolved train config, JSON.")
    args = parser.parse_args(argv)

    module_name, class_name = args.trainer.split(":")
    trainer_cls = getattr(importlib.import_module(module_name), class_name)
    with open(args.config) as f:
        cfg = trainer_cls.config_class().model_validate(json.load(f))
    trainer_cls(cfg, output_dir=cfg.output_dir).train()


if __name__ == "__main__":
    main()
