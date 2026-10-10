from types import SimpleNamespace

import pytest
from modal.volume import FileEntryType

from solarian_modal.upload import Upload, plan_uploads, upload_all


def test_rewrites_existing_paths(tmp_path):
    data = tmp_path / "side.zarr.zip"
    data.write_bytes(b"x" * 10)
    cfg = {
        "dataset_path": str(data),
        "datasets": [{"path": str(data), "weight": 0.7}],
        "missing": str(tmp_path / "nope.ckpt"),
        "name": "side",
        "url": "http://host/a/b",
        "output_dir": str(tmp_path),
    }
    out, uploads = plan_uploads(cfg)
    assert out["dataset_path"] == "/data/files/side.zarr.zip"
    assert out["datasets"][0] == {"path": "/data/files/side.zarr.zip", "weight": 0.7}
    assert out["missing"] == cfg["missing"]
    assert out["name"] == "side"
    assert out["url"] == "http://host/a/b"
    assert out["output_dir"] == str(tmp_path)
    assert uploads == [Upload(local=data.resolve(), remote="/files/side.zarr.zip")]


def test_basename_clash_raises(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "d.zip").write_bytes(b"1")
    (tmp_path / "b" / "d.zip").write_bytes(b"2")
    with pytest.raises(ValueError, match="both upload"):
        plan_uploads({"x": str(tmp_path / "a" / "d.zip"), "y": str(tmp_path / "b" / "d.zip")})


class FakeVolume:
    def __init__(self, files):
        self.files = files
        self.put = []

    def listdir(self, path):
        return [SimpleNamespace(path=p.lstrip("/"), size=s, type=FileEntryType.FILE)
                for p, s in self.files.items() if p.rsplit("/", 1)[0] == path]

    def batch_upload(self):
        volume = self

        class Batch:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def put_file(self, local, remote):
                volume.put.append(remote)

            def put_directory(self, local, remote):
                volume.put.append(remote)

        return Batch()


def test_upload_skips_same_size_and_rejects_mismatch(tmp_path):
    a = tmp_path / "a.zip"
    a.write_bytes(b"x" * 4)
    b = tmp_path / "b.zip"
    b.write_bytes(b"x" * 4)
    volume = FakeVolume({"/files/a.zip": 4})
    upload_all(volume, [Upload(a, "/files/a.zip"), Upload(b, "/files/b.zip")])
    assert volume.put == ["/files/b.zip"]

    with pytest.raises(ValueError, match="is 3.0B"):
        upload_all(FakeVolume({"/files/a.zip": 3}), [Upload(a, "/files/a.zip")])
