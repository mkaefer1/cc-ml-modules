"""Locations in the repository, shared by every command."""
from pathlib import Path

REPO: Path = Path(__file__).resolve().parents[1]
MODULES: Path = REPO / "modules"           # one folder per CC module
INCLUDE: Path = REPO / "include"           # shared HLS C++ (include/cc_ml/), copied into every deployed module
SWEEPS: Path = REPO / "sweeps"             # ns-3 sweep files
OUT: Path = REPO / "out"                   # generated files, git-ignored
NS3: Path = REPO / "ns3" / "simulator" / "ns-3.39"   # the ns-3 tree (HPCC-based RDMA model)


def out_dir(*parts: str) -> Path:
    """A folder under out/, created if missing, e.g. out_dir("ml_general", "train")."""
    path = OUT.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def dataset_dir(feature_set: str, sweep: str) -> Path:
    """Dataset of a feature set built from a sweep: out/datasets/<feature set>/<sweep>/. Modules with the same
    feature set share it."""
    return out_dir("datasets", feature_set, sweep)
