# solarian-modal

Runs a `solarian train` training file on [Modal](https://modal.com) GPUs:

```bash
solarian modal-train --conf conf/training/umi_pick_side_cls
```

The command takes the same training file as `solarian train`, with its `modal:` block set.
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
a file another job may be reading. A directory (a session) goes to `/files/<digest>/<basename>`, the digest changing with
its files' names, sizes and modification times, so an edited directory is
uploaded again beside the old one.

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
solarian modal-train --conf conf/training/umi_pick_side_cls job_name=side_cls_smoke \
  training.num_epochs=2 task.samples_per_epoch=640
```

## Serve: `solarian modal-serve`

Deploys the server `solarian run-service` would start locally as a persistent
Modal web endpoint:

```bash
solarian modal-serve bbox_tracker --label bbox-tracker
solarian modal-serve umi_target --label pick --checkpoint /data/outputs/pick/checkpoints/latest.ckpt
solarian modal-serve umi_target --label pick --checkpoint models/pick/latest.ckpt   # uploaded to /files first
solarian modal-serve stop pick
```

`<conf_or_service>` resolves exactly as in `run-service`: a conf in
`conf/services/` or `conf/skills/` with a `server:` block, or an installed
`solarian.services` entry point. The server runs unchanged as
`python -m <server_module> --host 0.0.0.0 --port 8000 ...` inside a
`@modal.web_server`, at `https://<workspace>--<label>.modal.run`. The label
keeps that URL across redeploys, so serving a new checkpoint under the same
label leaves the robot's conf valid.

- **Scaling.** One container at most, since a policy server keeps per-episode
  state. It scales to zero after `--scaledown` seconds idle (default 300), and
  the next request waits for a cold start. `--min-containers 1` keeps it warm,
  with the GPU billed meanwhile.
- **GPU.** `--gpu T4` by default; `--gpu none` for a CPU container.
- **Auth.** With `SOLARIAN_ENDPOINT_TOKEN` set, the server answers only requests
  carrying `Authorization: Bearer <token>`. Clients read it from their conf's
  `token` / `policy_server_token` key. Without it, anyone with the URL can call
  the endpoint.
- **Volume.** `--volume` (default `solarian-data`) is mounted at `/data`.
  `HF_HOME`, `TORCH_HOME` and the server's working directory live under
  `/data/cache`, so weights a server downloads on first start (SAM 2's
  `./checkpoints`) survive cold starts.
- **Image.** The service's `modal_spec()` when it has one: a policy is served
  in the image its trainer trained in. Otherwise it is derived from the
  server package's requirements, plus `fastapi` and `uvicorn`.
- `--report r.json` writes `{app_name, app_id, url, label, service, checkpoint}`.

## License

[Apache License 2.0](LICENSE). Copyright 2026 PrimaryKey Inc. See [NOTICE](NOTICE).

Solarian and the Solarian logo are trademarks of PrimaryKey Inc. See the [trademark policy](https://github.com/solarian-dev/solarian/blob/main/TRADEMARKS.md).
