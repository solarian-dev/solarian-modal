# solarian-modal

Runs a `solarian train` config on [Modal](https://modal.com) GPUs:

```bash
solarian modal-train --conf conf/train-umi-pick-side-cls
```

The command takes the same config as `solarian train` plus a `modal:` block.
It returns once the job is spawned; the run keeps going after the terminal
closes, so several configs run in parallel by calling it once per config.

## Setup

```bash
pip install -e plugins/solarian-modal
modal token new --profile <name>   # once per Modal account
wandb login                        # if the run logs to wandb
```

## Config

```yaml
modal:
  gpu_type: A100-80GB
  gpus: 1
  cpu: 16
  memory: 65536            # MiB
  volume: solarian-data    # created on first use
  profile: null            # a ~/.modal.toml profile; null uses the active one
  secrets: []              # Modal Secrets by name
  forward_env: [WANDB_API_KEY]
  timeout: 86400           # seconds; Modal's cap
  mixed_precision: bf16
  app_name: solarian-train
```

`forward_env` copies local environment variables into the container.
`WANDB_API_KEY` falls back to the `api.wandb.ai` entry `wandb login` writes to
`~/.netrc`, so runs log to the same wandb account as local training.

## Files and outputs

Every string in the config that looks like a path (contains `/` or starts with
`~`) and exists on this machine is uploaded to `/files/<basename>` on the volume
and rewritten to `/data/files/<basename>`, the volume's mount in the container.
A file already on the volume with the same size is reused, so re-launching
does not upload again; a different size stops the launch rather than overwrite
a file another job may be reading. Directories upload only when absent.

`output_dir` is set to `/data/outputs/<job_name>`. Fetch a run with:

```bash
modal volume get <volume> /outputs/<job_name>/checkpoints/latest.ckpt .
```

## Image

The image comes from the trainer's `modal_spec()`
(`solarian.core.ai.system1.ModalSpec`): apt packages, pinned pip requirements,
and the local packages to ship as source; `solarian` and `solarian_modal`
always ship. The runtime requirements of those local packages are added unless
the spec pins the same project, and
`accelerate` is added if missing. Package data (Hydra configs, templates)
ships with the source.

The launch function is pickled locally, so the spec's `python_version` must
match the local Python.

In the container, `accelerate launch --num_processes <gpus>` runs
`solarian_modal.entry`, which imports the trainer class by reference and calls
`train()`.

## Smoke run

Override the job name and the trainer's step budget to check the whole path
(upload, image, data loading, a checkpoint) in a few minutes:

```bash
solarian modal-train --conf conf/train-umi-pick-side-cls \
  job_name=side_cls_smoke num_train_steps=10 steps_per_epoch=5
```
