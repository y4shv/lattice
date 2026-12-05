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

    monkeypatch.setattr(utils, "install_skills", fake_skills)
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
    monkeypatch.setattr(utils, "install_skills",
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


def test_bundled_skills_install_offline(sandbox):
    count = utils.install_skills()
    installed = sorted(p.name for p in (sandbox / ".claude" / "skills").iterdir())
    assert count == len(installed) >= 4
    for name in installed:
        text = (sandbox / ".claude" / "skills" / name / "SKILL.md").read_text()
        assert text.startswith("---\n") and f"name: {name}\n" in text


def test_prompts_only_mention_existing_skills():
    import re

    bundled = {p.name for p in utils.BUNDLED_SKILLS_DIR.iterdir() if p.is_dir()}
    for text in [utils.load_instructions("main_agent"), utils.load_instructions("common_instructions"),
                 *utils.load_experts().values()]:
        for name in re.findall(r"`([a-z]+(?:-[a-z]+)+)`( skill| Skill)", text):
            assert name[0] in bundled, f"prompt mentions missing skill {name[0]}"
