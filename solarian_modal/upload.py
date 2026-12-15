"""Ship the local files a train config names to the Modal volume.

Any string value that looks like a path (contains ``/`` or starts with ``~``)
and exists on this machine is uploaded to ``/files/<basename>`` on the volume
and rewritten to the container path ``/data/files/<basename>``. Uploads are
keyed by basename, so a re-launch reuses files already on the volume. A
directory goes to ``/files/<digest>/<basename>``, the digest changing with
its contents, so an edited directory is uploaded again. A session directory
goes up packed as one ``.solarian.zip``: the volume opens each file over the
network, about half a second apiece, and a session is thousands of small ones.
A symlink keeps its own basename, not its target's.
"""

from __future__ import annotations

import hashlib
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from solarian.core.recording.archive import SUFFIX as SESSION_SUFFIX, Session, materialize
from solarian.core.recording.session import SESSION_FILE

#: Mount point of the volume inside the container.
DATA_DIR = "/data"
#: Where uploads land on the volume.
FILES_DIR = "/files"


@dataclass(frozen=True)
class Upload:
    local: Path
    # Path inside the volume, e.g. /files/x.zarr.zip.
    remote: str
    # A session directory, uploaded packed as the .solarian.zip at remote.
    pack: bool = False

    @property
    def container_path(self) -> str:
        return DATA_DIR + self.remote


#: Keys naming paths the run writes in the container; a local one by that name is not an input.
SCRATCH_KEYS = frozenset({"output_dir", "cache_dir"})


def plan_uploads(cfg: dict, skip_keys: frozenset[str] = SCRATCH_KEYS
                 ) -> tuple[dict, list[Upload]]:
    """Return ``cfg`` with local paths rewritten, and the uploads it needs.

    Values under ``skip_keys`` (at any depth) are left alone.
    """
    uploads: dict[Path, Upload] = {}

    def rewrite(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: (v if k in skip_keys else rewrite(v)) for k, v in value.items()}
        if isinstance(value, list):
            return [rewrite(v) for v in value]
        if not isinstance(value, str) or not _looks_like_path(value):
            return value
        named = Path(value).expanduser()
        if not named.exists():
            return value
        local = named.resolve()
        upload = uploads.get(local)
        if upload is None:
            # A symlink uploads under its own name, which lets a caller pick the
            # basename (trainers parse fields from it) without copying data.
            name = named.name or local.name
            pack = local.is_dir() and (local / SESSION_FILE).is_file()
            if local.is_dir():
                # An edited directory lands beside the old one, which a running
                # job may still read, and keeps its basename.
                name = f"{_dir_digest(local)}/{name}{SESSION_SUFFIX if pack else ''}"
            upload = Upload(local=local, remote=f"{FILES_DIR}/{name}", pack=pack)
            clash = next((u for u in uploads.values() if u.remote == upload.remote), None)
            if clash is not None:
                raise ValueError(
                    f"{clash.local} and {local} would both upload to {upload.remote}. "
                    "Rename one of them."
                )
            uploads[local] = upload
        return upload.container_path

    return rewrite(cfg), list(uploads.values())


def unresolved_refs(cfg: Any, prefix: str = "") -> list[str]:
    """``key=value`` for every ``base://`` ref left in ``cfg``.

    Solarian Base swaps its refs for files before it runs modal-train, so one
    that gets here would only fail in the container, after the GPUs are booked.
    """
    if isinstance(cfg, dict):
        items = cfg.items()
    elif isinstance(cfg, list):
        items = enumerate(cfg)
    elif isinstance(cfg, str) and cfg.startswith("base://"):
        return [f"{prefix}={cfg}"]
    else:
        return []
    return [ref for key, value in items for ref in unresolved_refs(value, f"{prefix}.{key}" if prefix else str(key))]


def _looks_like_path(value: str) -> bool:
    return "://" not in value and ("/" in value or value.startswith("~"))


def _dir_digest(directory: Path) -> str:
    """Changes when a file under ``directory`` is added, removed or rewritten.

    Hashes each file's relative path, size and mtime, not its bytes, so a
    session directory of videos costs a stat per file.
    """
    digest = hashlib.sha256()
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        stat = path.stat()
        digest.update(f"{path.relative_to(directory).as_posix()}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()[:12]


def open_volume(name: str):
    """The volume ``name``, created as a version 2 volume when it does not exist.

    A volume's version is fixed when it is created. Version 1 sends each file
    under 4 MiB in its own request and uploads a session of small files at
    about 0.3 MB/s; version 2 uploads in blocks, about 16 times faster.
    """
    import modal
    from modal.exception import NotFoundError
    from modal_proto.api_pb2 import VolumeFsVersion

    try:
        volume = modal.Volume.from_name(name).hydrate()
    except NotFoundError:
        volume = modal.Volume.from_name(name, create_if_missing=True, version=VolumeFsVersion.VOLUME_FS_VERSION_V2).hydrate()
    if volume._get_metadata().version != VolumeFsVersion.VOLUME_FS_VERSION_V2:
        print(f"  {name} is a version 1 volume, which uploads many small files slowly. "
              "Name a new volume in modal.volume to get a version 2 one.")
    return volume


def remote_size(volume, remote: str) -> int | None:
    """Size in bytes of ``remote`` on the volume, or None if it is absent.

    A directory reports 0.
    """
    from modal.exception import NotFoundError
    from modal.volume import FileEntryType

    parent = remote.rsplit("/", 1)[0] or "/"
    try:
        entries = volume.listdir(parent)
    except NotFoundError:
        return None
    for entry in entries:
        if "/" + entry.path.strip("/") == remote:
            return entry.size if entry.type == FileEntryType.FILE else 0
    return None


def upload_all(volume, uploads: list[Upload]) -> None:
    """Upload what the volume lacks.

    A file already there with the same size is reused; a different size
    raises instead of overwriting, since a running job may be reading it.
    Directories are uploaded only when absent; their remote path already
    names their contents.
    """
    pending = []
    for upload in uploads:
        size = remote_size(volume, upload.remote)
        if size is None:
            pending.append(upload)
        elif upload.local.is_dir():
            print(f"  exists  {upload.remote}")
        elif size == upload.local.stat().st_size:
            print(f"  exists  {upload.remote} ({_fmt_size(size)})")
        else:
            raise ValueError(
                f"{upload.remote} on the volume is {_fmt_size(size)} but {upload.local} is "
                f"{_fmt_size(upload.local.stat().st_size)}. Rename the local file, or delete "
                f"the remote one with `modal volume rm <volume> {upload.remote}`."
            )
    if not pending:
        return
    from modal.volume import AbstractVolumeUploadContextManager

    with tempfile.TemporaryDirectory(prefix="solarian-modal-") as tmp:
        sources = {}
        for upload in pending:
            if upload.pack:
                print(f"  pack    {upload.local}/", flush=True)
                started = time.monotonic()
                sources[upload] = materialize(Session(upload.local), Path(tmp) / Path(upload.remote).name)
                print(f"  packed  {_fmt_size(sources[upload].stat().st_size)} in "
                      f"{time.monotonic() - started:.0f}s", flush=True)
            else:
                sources[upload] = upload.local
        total = sum(
            sum(p.stat().st_size for p in src.rglob("*") if p.is_file()) if src.is_dir() else src.stat().st_size
            for src in sources.values()
        )
        # Volume.batch_upload takes no progress callback; `modal volume put` opens its batch this way.
        batch_upload = AbstractVolumeUploadContextManager.resolve(
            volume._get_metadata().version, volume.object_id, volume.client, progress_cb=UploadProgress(total))
        with batch_upload as batch:
            for upload, src in sources.items():
                if src.is_dir():
                    print(f"  upload  {src}/ -> {upload.remote}/")
                    batch.put_directory(str(src), upload.remote)
                else:
                    print(f"  upload  {upload.local} -> {upload.remote} ({_fmt_size(src.stat().st_size)})")
                    batch.put_file(str(src), upload.remote)


class UploadProgress:
    """Modal's ``batch_upload`` progress callback, printed as a line every ``interval_s``.

    Modal registers each file with ``name`` and ``size`` and gets a task id
    back, then reports bytes against it with ``advance`` (negative, or
    ``reset``, when an attempt is retried) and closes it with ``complete``. A
    file Modal already holds completes without sending bytes; it counts as done.
    ``complete`` without a task ends the whole upload.
    """

    def __init__(self, total: int, interval_s: float = 10.0, clock=time.monotonic):
        self.total = total
        self.interval_s = interval_s
        self.clock = clock
        self.started_at = self.printed_at = clock()
        self.done = 0
        self.sent: dict[int, int] = {}
        self.sizes: dict[int, int] = {}

    def __call__(self, task_id: int | None = None, *, name: str | None = None, size: int | None = None,
                 advance: int = 0, complete: bool = False, reset: bool = False) -> int | None:
        if name is not None:
            task_id = len(self.sizes)
            self.sizes[task_id] = size or 0
            self.sent[task_id] = 0
            return task_id
        if task_id is None:
            if complete:
                elapsed = self.clock() - self.started_at
                print(f"  uploaded {_fmt_size(self.total)} in {elapsed:.0f}s", flush=True)
            return None
        if reset:
            advance = -self.sent[task_id]
        if complete:
            advance = self.sizes[task_id] - self.sent[task_id]
        self.sent[task_id] += advance
        self.done += advance
        now = self.clock()
        if now - self.printed_at >= self.interval_s:
            self.printed_at = now
            rate = self.done / max(now - self.started_at, 1e-9)
            share = 100 * self.done / self.total if self.total else 100
            print(f"  sent {_fmt_size(self.done)} of {_fmt_size(self.total)} ({share:.0f}%) "
                  f"at {_fmt_size(rate)}/s", flush=True)
        return None


def _fmt_size(n: float) -> str:
    for unit in ("B", "KB", "MB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}GB"
