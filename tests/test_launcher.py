from solarian.core.ai.system1.policy_trainer import ModalSpec
from solarian_modal.launcher import image_packages, local_requirements, merge_requirements


def test_merge_keeps_pins():
    merged = merge_requirements(["numpy==2.2.6", "torch==2.14.1"], ["NumPy>=1", "scipy"])
    assert merged == ["numpy==2.2.6", "torch==2.14.1", "scipy"]


def test_local_requirements_drop_local_and_extras():
    reqs = local_requirements(["solarian", "solarian_modal"])
    names = [r.split("=")[0].split(">")[0].split("<")[0].split("[")[0] for r in reqs]
    assert "solarian" not in names
    assert "modal" in names
    # torch is only in solarian's "ai" extra.
    assert not any(n == "torch" for n in names)
    assert all(";" not in r for r in reqs)


def test_image_packages_ships_solarian_plugin_and_accelerate():
    apt, pip, modules = image_packages(ModalSpec(
        apt_packages=["ffmpeg"], pip_packages=["numpy==2.2.6"]))
    assert modules == ["solarian", "solarian_modal"]
    assert apt[:1] == ["build-essential"] and "ffmpeg" in apt
    assert pip[0] == "numpy==2.2.6"
    assert sum(p.lower().startswith("numpy") for p in pip) == 1
    assert "accelerate" in pip
