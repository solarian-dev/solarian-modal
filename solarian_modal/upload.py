"""Ship the local files a train config names to the Modal volume.

Any string value that looks like a path (contains ``/`` or starts with ``~``)
and exists on this machine is uploaded to ``/files/<basename>`` on the volume
and rewritten to the container path ``/data/files/<basename>``. Uploads are
keyed by basename, so a re-launch reuses files already on the volume.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Mount point of the volume inside the container.
DATA_DIR = "/data"


@dataclass(frozen=True)
class Upload:
    local: Path
    # Path inside the volume, e.g. /files/x.zarr.zip.
    remote: str

    @property
    def container_path(self) -> str:
        return DATA_DIR + self.remote


def plan_uploads(cfg: dict, skip_keys: frozenset[str] = frozenset({"output_dir"})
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
        local = Path(value).expanduser()
        if not local.exists():
            return value
        local = local.resolve()
        upload = uploads.get(local)
        if upload is None:
            upload = Upload(local=local, remote=f"/files/{local.name}")
            clash = next((u for u in uploads.values() if u.remote == upload.remote), None)
            if clash is not None:
                raise ValueError(
                    f"{clash.local} and {local} would both upload to {upload.remote}. "
                    "Rename one of them."
                )
            uploads[local] = upload
        return upload.container_path

    return rewrite(cfg), list(uploads.values())


def _looks_like_path(value: str) -> bool:
    return "://" not in value and ("/" in value or value.startswith("~"))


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
    Directories are uploaded only when absent.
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
    with volume.batch_upload() as batch:
        for upload in pending:
            if upload.local.is_dir():
                print(f"  upload  {upload.local}/ -> {upload.remote}/")
                batch.put_directory(str(upload.local), upload.remote)
            else:
                print(f"  upload  {upload.local} -> {upload.remote} "
                      f"({_fmt_size(upload.local.stat().st_size)})")
                batch.put_file(str(upload.local), upload.remote)


def _fmt_size(n: float) -> str:
    for unit in ("B", "KB", "MB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}GB"
