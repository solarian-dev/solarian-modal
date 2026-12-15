import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir
from modal.volume import AbstractVolumeUploadContextManager, FileEntryType

import solarian_umi
from solarian.core.ai.system1.trainer_registry import load_train_config
from solarian.core.recording.archive import SessionWriter
from solarian.core.recording.session import SESSION_FILE
from solarian_modal.upload import Upload, UploadProgress, plan_uploads, unresolved_refs, upload_all


def test_rewrites_existing_paths(tmp_path):
    data = tmp_path / "side.zarr.zip"
    data.write_bytes(b"x" * 10)
    cfg = {
        "dataset_path": str(data),
        "dataset_mix": [{"path": str(data), "weight": 0.7}],
        "missing": str(tmp_path / "nope.ckpt"),
        "name": "side",
        "url": "http://host/a/b",
        "output_dir": str(tmp_path),
        "dataset": {"cache_dir": str(tmp_path)},
    }
    out, uploads = plan_uploads(cfg)
    assert out["dataset_path"] == "/data/files/side.zarr.zip"
    assert out["dataset_mix"][0] == {"path": "/data/files/side.zarr.zip", "weight": 0.7}
    assert out["missing"] == cfg["missing"]
    assert out["name"] == "side"
    assert out["url"] == "http://host/a/b"
    assert out["output_dir"] == str(tmp_path)
    assert out["dataset"]["cache_dir"] == str(tmp_path)
    assert uploads == [Upload(local=data.resolve(), remote="/files/side.zarr.zip")]


def test_a_symlink_uploads_under_its_own_name(tmp_path):
    stored = tmp_path / "1f0b.zarr.zip"
    stored.write_bytes(b"x")
    link = tmp_path / "pick-real_100-bbox.zarr.zip"
    link.symlink_to(stored)

    out, uploads = plan_uploads({"dataset_path": str(link)})

    assert out["dataset_path"] == "/data/files/pick-real_100-bbox.zarr.zip"
    assert uploads == [Upload(local=stored.resolve(), remote="/files/pick-real_100-bbox.zarr.zip")]


def test_a_directory_uploads_again_once_edited(tmp_path):
    session = tmp_path / "cup_session"
    (session / "episodes").mkdir(parents=True)
    (session / "meta.json").write_text("{}\n")
    (session / "episodes" / "0.json").write_text("{}\n")

    out, uploads = plan_uploads({"path": str(session)})
    remote = uploads[0].remote
    assert remote.startswith("/files/") and remote.endswith("/cup_session")
    assert out["path"] == "/data" + remote
    assert plan_uploads({"path": str(session)})[1] == uploads

    (session / "episodes" / "0.json").write_text('{"edited": true}\n')
    edited = plan_uploads({"path": str(session)})[1][0].remote
    assert edited != remote and edited.endswith("/cup_session")


def test_a_session_directory_uploads_as_one_zip(tmp_path):
    session = tmp_path / "cup-mask"
    with SessionWriter(session) as writer:
        writer.write_json(SESSION_FILE, {"cameras": {}})
        writer.add_episode({"status": "ok", "n_rows": 1, "start_ts": 0.0, "end_ts": 1.0},
                           files={"video/camera0.rgb.mp4": b"video"})

    out, uploads = plan_uploads({"path": str(session)})
    remote = uploads[0].remote
    assert uploads[0].pack and remote.endswith("/cup-mask.solarian.zip")
    assert out["path"] == "/data" + remote

    volume = FakeVolume({})
    upload_all(volume, uploads)
    assert volume.put == [remote]
    assert "episodes/000000/video/camera0.rgb.mp4" in volume.zipped[remote]
    assert SESSION_FILE in volume.zipped[remote]


def test_a_umi_training_file_uploads_its_datasets_and_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("SOLARIAN_CONF_PATH", str(tmp_path / "conf"))
    for name in ("side.zarr.zip", "pile.zarr.zip", "val.zarr.zip", "init.ckpt"):
        (tmp_path / name).write_bytes(b"x")
    training = Path(solarian_umi.__file__).parent / "templates" / "training"
    with initialize_config_dir(version_base=None, config_dir=str(training)):
        cfg = compose(config_name="umi_pick", overrides=[
            f"task.dataset_mix=[{{path:'{tmp_path / 'side.zarr.zip'}',weight:0.7}},"
            f"{{path:'{tmp_path / 'pile.zarr.zip'}',weight:0.3}}]",
            f"task.dataset.val_dataset_path='{tmp_path / 'val.zarr.zip'}'",
            f"training.init_from_ckpt='{tmp_path / 'init.ckpt'}'",
        ])
    _cls, cfg_dict, _cfg = load_train_config(cfg)

    out, uploads = plan_uploads(cfg_dict)

    assert sorted(u.remote for u in uploads) == [
        "/files/init.ckpt", "/files/pile.zarr.zip", "/files/side.zarr.zip", "/files/val.zarr.zip"]
    assert [e["path"] for e in out["task"]["dataset_mix"]] == [
        "/data/files/side.zarr.zip", "/data/files/pile.zarr.zip"]
    assert out["task"]["dataset_path"] == "/data/files/side.zarr.zip"
    assert out["task"]["dataset"]["dataset_path"] == "/data/files/side.zarr.zip"
    assert out["task"]["dataset"]["val_dataset_path"] == "/data/files/val.zarr.zip"
    assert out["training"]["init_from_ckpt"] == "/data/files/init.ckpt"
    assert out["multi_run"] == cfg_dict["multi_run"]


def test_base_refs_left_unresolved_are_found():
    cfg = {
        "task": {"dataset_mix": [{"path": "base://datasets/abc", "weight": 1.0}], "dataset_path": "/data/x"},
        "url": "http://host/a",
    }
    assert unresolved_refs(cfg) == ["task.dataset_mix.0.path=base://datasets/abc"]
    assert unresolved_refs({"task": {"dataset_path": "/data/x"}}) == []


def test_basename_clash_raises(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "d.zip").write_bytes(b"1")
    (tmp_path / "b" / "d.zip").write_bytes(b"2")
    with pytest.raises(ValueError, match="both upload"):
        plan_uploads({"x": str(tmp_path / "a" / "d.zip"), "y": str(tmp_path / "b" / "d.zip")})


class FakeVolume:
    object_id = "vo-fake"

    def __init__(self, files):
        self.files = files
        self.put = []
        self.zipped = {}

    @property
    def client(self):
        return self

    def _get_metadata(self):
        return SimpleNamespace(version=1)

    def listdir(self, path):
        return [SimpleNamespace(path=p.lstrip("/"), size=s, type=FileEntryType.FILE)
                for p, s in self.files.items() if p.rsplit("/", 1)[0] == path]

    def batch_upload(self, progress_cb):
        volume = self

        class Batch:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                for size in volume.sizes:
                    task = progress_cb(name="f", size=size)
                    progress_cb(task, advance=size)
                    progress_cb(task_id=task, complete=True)
                progress_cb(complete=True)
                return False

            def put_file(self, local, remote):
                volume.put.append(remote)
                volume.sizes.append(Path(local).stat().st_size)
                if zipfile.is_zipfile(local):
                    volume.zipped[remote] = sorted(zipfile.ZipFile(local).namelist())

            def put_directory(self, local, remote):
                volume.put.append(remote)
                volume.sizes.extend(p.stat().st_size for p in Path(local).rglob("*") if p.is_file())

        self.sizes = []
        return Batch()


@pytest.fixture(autouse=True)
def fake_batches(monkeypatch):
    monkeypatch.setattr(AbstractVolumeUploadContextManager, "resolve",
                        lambda version, object_id, client, progress_cb: client.batch_upload(progress_cb))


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


def test_a_finished_upload_reports_its_total(tmp_path, capsys):
    session = tmp_path / "session"
    (session / "episodes").mkdir(parents=True)
    (session / "episodes" / "0.mp4").write_bytes(b"x" * 1536)
    (session / "session.json").write_bytes(b"x" * 512)

    upload_all(FakeVolume({}), [Upload(session, "/files/abc/session")])

    assert "  uploaded 2.0KB in 0s" in capsys.readouterr().out


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_progress_prints_bytes_sent_at_most_once_per_interval(capsys):
    clock = Clock()
    progress = UploadProgress(4096, interval_s=10, clock=clock)
    task = progress(name="episodes/0.mp4", size=4096)

    clock.now = 5
    progress(task, advance=1024)
    assert capsys.readouterr().out == ""

    clock.now = 10
    progress(task, advance=1024)
    assert capsys.readouterr().out == "  sent 2.0KB of 4.0KB (50%) at 204.8B/s\n"


def test_a_retried_attempt_is_taken_back_and_a_file_modal_holds_counts_as_sent(capsys):
    clock = Clock()
    progress = UploadProgress(3000, interval_s=10, clock=clock)
    retried = progress(name="a", size=1000)
    held = progress(name="b", size=2000)

    progress(retried, advance=600)
    progress(task_id=retried, advance=-600)
    progress(retried, advance=400)
    progress(retried, reset=True)
    progress(task_id=held, complete=True)
    clock.now = 10
    progress(task_id=retried, complete=True)

    assert progress.done == 3000
    assert "(100%)" in capsys.readouterr().out
