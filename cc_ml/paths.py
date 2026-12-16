"""Locations in the repository, shared by every command."""
from pathlib import Path


# ------------------------------------------------------------------------------------------------------------------
# Locations in the repository
# ------------------------------------------------------------------------------------------------------------------
REPO: Path = Path(__file__).resolve().parents[1]
MODULES: Path = REPO / "modules"           # one folder per CC module
INCLUDE: Path = REPO / "include"           # shared HLS C++ (include/cc_ml/), copied into every deployed module
SWEEPS: Path = REPO / "sweeps"             # ns-3 sweep files
OUT: Path = REPO / "out"                   # generated files, git-ignored
NS3: Path = REPO / "ns3" / "simulator" / "ns-3.39"   # the ns-3 tree (HPCC-based RDMA model)


# ------------------------------------------------------------------------------------------------------------------
# Output folders
# ------------------------------------------------------------------------------------------------------------------
def out_dir(*parts: str) -> Path:
    """A folder under out/, created (with its parents) if it does not exist yet.

    out/ holds everything the commands generate (sweeps, datasets, training runs, build files); it is git-ignored.

    Args:
        parts: the path below out/, one folder per argument, e.g. out_dir("ml_general", "train").

    Returns:
        The folder, e.g. <repository>/out/ml_general/train.
    """
    path = OUT.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def dataset_dir(feature_set: str, sweep: str) -> Path:
    """The dataset folder of a feature set built from a sweep: out/datasets/<feature set>/<sweep>/, created if
    missing.

    The dataset depends only on the feature set (the features and the expert's labels), not on the module, so all
    modules with the same feature set share it.

    Args:
        feature_set: e.g. "general_v1" (module.features).
        sweep: the sweep's name, i.e. the name of its folder under out/ns3/.

    Returns:
        The folder.
    """
    return out_dir("datasets", feature_set, sweep)
