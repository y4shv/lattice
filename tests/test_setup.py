from lattice import utils


def test_setup_skips_completed_steps(sandbox, monkeypatch):
    calls = {"skills": 0, "venv": 0}

    def fake_skills(target_dir):
        calls["skills"] += 1
        target_dir.mkdir(parents=True, exist_ok=True)
        return 7

    def fake_venv(sandbox_path, packages):
        calls["venv"] += 1
        python = utils.venv_python(sandbox_path / ".venv")
        python.parent.mkdir(parents=True, exist_ok=True)
        python.touch()

    monkeypatch.setattr(utils, "download_scientific_skills", fake_skills)
    monkeypatch.setattr(utils, "setup_uv_environment", fake_venv)

    utils.setup_sandbox()
    assert calls == {"skills": 1, "venv": 1}

    utils.setup_sandbox()  # second start: nothing to redo
    assert calls == {"skills": 1, "venv": 1}

    utils.setup_sandbox(ml_packages=["numpy"])  # package list changed: reinstall only
    assert calls == {"skills": 1, "venv": 2}

    utils.setup_sandbox(refresh=True)
    assert calls == {"skills": 2, "venv": 3}


def test_failed_install_is_retried_next_time(sandbox, monkeypatch):
    monkeypatch.setattr(utils, "download_scientific_skills",
                        lambda target_dir: target_dir.mkdir(parents=True, exist_ok=True) or 1)

    def broken_venv(sandbox_path, packages):
        raise RuntimeError("network down")

    monkeypatch.setattr(utils, "setup_uv_environment", broken_venv)
    try:
        utils.setup_sandbox()
    except RuntimeError:
        pass
    assert "ml_packages" not in utils._read_state(sandbox)
    assert utils._read_state(sandbox)["skills_installed"] is True
