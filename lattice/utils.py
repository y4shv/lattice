import argparse
import json
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import yaml

# Project root = the folder that contains the `lattice` package and launch.py.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_ML_PACKAGES = [
    "numpy",
    "pandas",
    "scikit-learn",
    "matplotlib",
    "seaborn",
    "torch",
    "torchvision",
    "torchaudio",
    "transformers",
    "datasets",
    "scipy",
    "requests",
    "pytorch-lightning",
    "torch-geometric",
]

SETUP_STATE_FILE = ".setup_state.json"


def get_sandbox_dir() -> Path:
    """Absolute path of the sandbox directory.

    Defaults to `<project root>/sandbox`, so it no longer depends on the folder
    the program was started from. Override with the LATTICE_SANDBOX env var.
    """
    override = os.getenv("LATTICE_SANDBOX")
    return Path(override).expanduser().resolve() if override else PROJECT_ROOT / "sandbox"


@lru_cache(maxsize=None)
def _load_yaml(filename: str) -> dict:
    with open(Path(__file__).parent / filename, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_instructions(name: str) -> str:
    """Load one named prompt block from prompts.yaml."""
    return _load_yaml("prompts.yaml")[name]


def load_experts() -> dict[str, str]:
    """Load the expert registry from experts.yaml: expert name -> system prompt."""
    return dict(_load_yaml("experts.yaml").get("experts") or {})


def venv_python(venv_path: Path) -> Path:
    """Path to the Python interpreter inside a virtual environment (cross-platform)."""
    if os.name == "nt":
        return venv_path / "Scripts" / "python.exe"
    return venv_path / "bin" / "python"


def _read_state(sandbox_path: Path) -> dict:
    try:
        return json.loads((sandbox_path / SETUP_STATE_FILE).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _write_state(sandbox_path: Path, state: dict) -> None:
    (sandbox_path / SETUP_STATE_FILE).write_text(json.dumps(state, indent=2), encoding="utf-8")


def download_scientific_skills(
    target_dir: str | Path | None = None,
    github_repo: str = "K-Dense-AI/scientific-agent-skills",
    source_path: str = "scientific-skills",
    branch: str = "main",
) -> int:
    """
    Download all directories from the scientific-skills folder in the GitHub repository
    and place them in the target directory using git clone.

    Args:
        target_dir: Local directory to save the skills to (default: sandbox/.claude/skills)
        github_repo: GitHub repository in format "owner/repo"
        source_path: Path within the repo to download from
        branch: Git branch to download from

    Returns:
        The number of skills copied.
    """
    target_path = Path(target_dir) if target_dir else get_sandbox_dir() / ".claude" / "skills"
    target_path.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        repo_url = f"https://github.com/{github_repo}.git"

        try:
            # Clone the repository with depth 1 for faster download
            print("Cloning Scientific Agent Skills repository (this may take a moment)...")
            subprocess.run(
                ["git", "clone", "--depth", "1", "--branch", branch, repo_url, str(temp_path)],
                check=True,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError:
            print("Error: 'git' command not found. Please install git.")
            raise
        except subprocess.CalledProcessError as e:
            print(f"Error cloning repository: {e.stderr}")
            raise

        source_dir = temp_path / source_path
        if not source_dir.exists():
            raise FileNotFoundError(f"Source path '{source_path}' not found in repository")

        print(f"\nCopying skills to {target_path}...")
        skill_count = 0
        for skill_dir in sorted(source_dir.iterdir()):
            if skill_dir.is_dir():
                dest_dir = target_path / skill_dir.name
                if dest_dir.exists():
                    shutil.rmtree(dest_dir)
                shutil.copytree(skill_dir, dest_dir)
                print(f"  [+] {skill_dir.name}")
                skill_count += 1

        print(f"\nSuccessfully downloaded {skill_count} scientific agent skills to {target_path}")
        return skill_count


def setup_uv_environment(
    sandbox_path: Path,
    ml_packages: list[str] | None = None,
) -> None:
    """
    Create a uv virtual environment and install machine learning packages.

    Args:
        sandbox_path: Path to the sandbox directory
        ml_packages: List of packages to install. If None, installs DEFAULT_ML_PACKAGES.
    """
    if ml_packages is None:
        ml_packages = DEFAULT_ML_PACKAGES

    venv_path = sandbox_path / ".venv"

    try:
        if not venv_python(venv_path).exists():
            print("\nCreating uv virtual environment...")
            subprocess.run(
                ["uv", "venv", str(venv_path)],
                check=True,
                capture_output=True,
                text=True,
            )
            print(f"  [+] Virtual environment created at {venv_path}")

        print("\nInstalling machine learning packages...")
        print(f"  Installing: {', '.join(ml_packages)}")
        print("  (This may take a few minutes...)")
        subprocess.run(
            ["uv", "pip", "install", "--python", str(venv_python(venv_path)), *ml_packages],
            check=True,
            capture_output=True,
            text=True,
        )
        print("  [+] All packages installed successfully")
        print(f"\nVirtual environment ready at {venv_path}")

    except subprocess.CalledProcessError as e:
        print(f"Error setting up uv environment: {e.stderr}")
        print("Make sure uv is installed: https://github.com/astral-sh/uv")
        raise
    except FileNotFoundError:
        print("Error: 'uv' command not found")
        print("Please install uv: https://github.com/astral-sh/uv")
        print("  curl -LsSf https://astral.sh/uv/install.sh | sh")
        raise


def copy_env_file() -> None:
    """Copy the .env file from the lattice package directory to the sandbox."""
    lattice_env = Path(__file__).parent / ".env"
    sandbox_env = get_sandbox_dir() / ".env"

    if not lattice_env.exists():
        print("\nWarning: .env file not found in lattice directory")
        print(f"  Looked for: {lattice_env}")
        return

    sandbox_env.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(lattice_env, sandbox_env)
    print(f"\n[+] Copied .env file to {sandbox_env}")


def setup_sandbox(refresh: bool = False, ml_packages: list[str] | None = None) -> bool:
    """
    Set up the sandbox directory with scientific skills and a uv environment.

    Steps that already completed successfully are skipped on later runs, so
    restarting the agent is fast. Pass refresh=True to redo everything.
    The ML packages are reinstalled automatically if the package list changes.
    """
    sandbox_path = get_sandbox_dir()
    sandbox_path.mkdir(parents=True, exist_ok=True)
    packages = list(ml_packages if ml_packages is not None else DEFAULT_ML_PACKAGES)
    state = {} if refresh else _read_state(sandbox_path)

    # Always re-copy .env: it is cheap and the user may have changed their keys.
    copy_env_file()

    skills_dir = sandbox_path / ".claude" / "skills"
    if state.get("skills_installed") and skills_dir.is_dir():
        print("\n[=] Scientific agent skills already installed (use --refresh to update)")
    else:
        print("\nSetting up scientific agent skills...")
        state["skills_count"] = download_scientific_skills(target_dir=skills_dir)
        state["skills_installed"] = True
        _write_state(sandbox_path, state)

    venv_ok = venv_python(sandbox_path / ".venv").exists()
    if venv_ok and state.get("ml_packages") == packages:
        print("[=] Python environment already set up (use --refresh to reinstall)")
    else:
        setup_uv_environment(sandbox_path, packages)
        state["ml_packages"] = packages
        _write_state(sandbox_path, state)

    print("\nSandbox setup complete!")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Set up the Lattice sandbox.")
    parser.add_argument("--refresh", action="store_true", help="Re-download skills and reinstall packages")
    args = parser.parse_args()
    setup_sandbox(refresh=args.refresh)
