"""Locations in the repository, shared by the tools and the modules' Python scripts."""
from pathlib import Path

REPO: Path = Path(__file__).resolve().parents[2]
MODULES: Path = REPO / "modules"


def module_dir(module: str) -> Path:
    """Source folder of a module: modules/<module>/."""
    return MODULES / module


def out_dir(module: str) -> Path:
    """Generated files of a module (training, conversion, checks): out/<module>/, git-ignored."""
    path = REPO / "out" / module
    path.mkdir(parents=True, exist_ok=True)
    return path


def module_of_script(script: str) -> str:
    """Module name of a script in modules/<module>/model/."""
    return Path(script).resolve().parents[1].name
