import pytest

from solarian.core.ai.system1.policy_trainer import ModalSpec
from solarian.services import Service
from solarian.services.launch import ServerSpec
from solarian_modal.commands.modal_serve import ModalServeCommand, container_checkpoint, is_container_checkpoint
from solarian_modal.launcher import image_packages
from solarian_modal.serve import CACHE_DIR, PORT, ServeOptions, app_name, container_command, serve_image_spec


class _Tracker(Service):
    server_module = "solarian_sam2.server"
    default_port = 8765


class _Policy(Service):
    server_module = "solarian_diffusion.policy_server"
    checkpoint_arg = "--input"

    @classmethod
    def modal_spec(cls):
        return ModalSpec(pip_packages=["torch==2.8.0", "uvicorn==0.30.0"], local_python_packages=["solarian_diffusion"])


def test_the_container_runs_the_local_command_on_modals_port():
    spec = ServerSpec(
        service="diffusion-policy", module="solarian_diffusion.policy_server",
        host="127.0.0.1", port=8003, checkpoint="/data/outputs/pick/latest.ckpt",
        checkpoint_arg="--input", args=["--device", "cuda"],
    )
    assert container_command(spec) == [
        "python", "-m", "solarian_diffusion.policy_server",
        "--host", "0.0.0.0", "--port", str(PORT),
        "--input", "/data/outputs/pick/latest.ckpt", "--device", "cuda",
    ]
    assert spec.port == 8003, "the caller's spec is left alone"


def test_a_service_without_a_spec_ships_its_package_and_the_web_stack():
    spec = serve_image_spec(_Tracker, _Tracker.server_module)
    assert spec.local_python_packages == ["solarian_sam2"]
    assert {"fastapi", "uvicorn"} <= set(spec.pip_packages)
    assert spec.env["HF_HOME"].startswith(CACHE_DIR) and spec.env["TORCH_HOME"].startswith(CACHE_DIR)

    _apt, pip, modules = image_packages(spec)
    assert modules[:1] == ["solarian_sam2"] and "solarian" in modules
    assert "opencv-python" in pip, "the tracker's own requirements come along"


def test_a_policy_is_served_in_the_image_it_trained_in():
    spec = serve_image_spec(_Policy, _Policy.server_module)
    assert spec.local_python_packages == ["solarian_diffusion"]
    assert spec.pip_packages[:2] == ["torch==2.8.0", "uvicorn==0.30.0"], "the trainer's pins win"
    assert "fastapi" in spec.pip_packages


class _Compiled(Service):
    server_module = "solarian_sam2.server"

    @classmethod
    def modal_spec(cls):
        return ModalSpec(local_python_packages=["solarian_sam2"], bake_warm_up=True)


class _Image:
    def __init__(self, calls):
        self.calls = calls

    def run_commands(self, command, gpu):
        self.calls.append((command, gpu))
        return self


@pytest.mark.parametrize("service, gpu, baked", [(_Compiled, "L4", True), (_Compiled, None, False), (_Tracker, "L4", False)])
def test_a_service_that_asks_is_warmed_up_in_the_build_on_its_gpu(monkeypatch, service, gpu, baked):
    from solarian_modal import serve

    calls, copies = [], []
    monkeypatch.setattr(serve, "build_image", lambda spec, copy_sources: copies.append(copy_sources) or _Image(calls))
    spec = ServerSpec(service="sam2-tracker", module="solarian_sam2.server", host="0.0.0.0", port=8765,
                      args=["--model", "tiny", "--compiled"])

    serve.serve_image(spec, service, gpu)

    assert copies == [baked], "a build step after the sources needs them copied in"
    if baked:
        [(command, on)] = calls
        assert on == "L4"
        assert command.endswith("python -m solarian_sam2.server --host 0.0.0.0 "
                                f"--port {PORT} --model tiny --compiled --warm-up")
    else:
        assert calls == []


@pytest.mark.parametrize("label", ["pnp", "sb-1a2b3c4d5e6f-bbox-tracker-url"])
def test_labels_that_make_a_url(label):
    assert app_name(ServeOptions(label=label).label) == f"solarian-serve-{label}"


@pytest.mark.parametrize("label", ["", "PnP", "-pnp", "pnp-", "a_b", "x" * 51])
def test_labels_that_do_not(label):
    with pytest.raises(ValueError, match="Label"):
        ServeOptions(label=label)


def test_a_volume_checkpoint_is_used_as_is(tmp_path):
    assert container_checkpoint("/data/outputs/pick/latest.ckpt") == ("/data/outputs/pick/latest.ckpt", [])
    assert container_checkpoint(None) == (None, [])


def test_a_bare_filename_is_the_servers_own_published_weights():
    assert is_container_checkpoint("/data/outputs/pick/latest.ckpt")
    assert is_container_checkpoint("tapnextpp_512.ckpt")
    assert not is_container_checkpoint("models/pick/latest.ckpt")
    assert serve_image_spec(_Tracker, _Tracker.server_module).env["SOLARIAN_MODELS_DIR"].startswith(CACHE_DIR)


def test_a_local_checkpoint_is_uploaded_first(tmp_path, monkeypatch):
    (tmp_path / "latest.ckpt").write_bytes(b"weights")
    monkeypatch.chdir(tmp_path)

    path, uploads = container_checkpoint("latest.ckpt")

    assert path == "/data/files/latest.ckpt"
    assert [u.local for u in uploads] == [tmp_path / "latest.ckpt"]


def test_arguments_after_a_double_dash_go_to_the_server():
    command = ModalServeCommand.__new__(ModalServeCommand)
    command.parse_args(["umi_pnp", "--label", "pnp", "--gpu", "none", "--region", "us-east", "--", "--model", "small"])
    assert (command.ns.name, command.ns.label, command.ns.gpu, command.ns.region) == ("umi_pnp", "pnp", "none", "us-east")
    assert command.server_args == ["--model", "small"]
    assert command.stop_label is None

    command.parse_args(["stop", "pnp"])
    assert command.stop_label == "pnp"


def test_forwarded_variables_must_be_set(monkeypatch):
    from solarian_modal.commands.modal_serve import local_env

    monkeypatch.setenv("HF_TOKEN", "hf_x")
    monkeypatch.delenv("MISSING_KEY", raising=False)
    assert local_env(["HF_TOKEN"]) == {"HF_TOKEN": "hf_x"}
    with pytest.raises(ValueError, match="MISSING_KEY"):
        local_env(["HF_TOKEN", "MISSING_KEY"])
