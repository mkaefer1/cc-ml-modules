"""Deploy a module from this repository into a Coyote checkout.

The module lives here (modules/<module>) and its C++ is copied into Coyote's network stack as
hw/services/network/hls/cc_ext/<module>, where the shell build picks it up (CC_EXT_MODULES).
Copied: the build files, the top, features/ and model/ (model.hpp and the generated firmware/), keeping
the folder structure. Not copied: Python and its configs (training), tests, dataset/ (replay), READMEs.
The copy in Coyote is never edited by hand: it is replaced on every deploy and carries a
DEPLOYED.md marker with the source commit.

    uv run python tools/deploy.py ml_general --coyote ~/git/eth/Coyote

Afterwards commit the copy inside the network-stack submodule and bump the submodule in Coyote.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from cc_ml_modules.paths import REPO, module_dir

MARKER: str = "DEPLOYED.md"
# Everything in a module folder that does not belong into the hardware build
NOT_DEPLOYED = shutil.ignore_patterns("*.py", "*.toml", "__pycache__", "tests", "dataset", "README.md")


def source_revision(module: str) -> str:
    """Commit of this repository, with "-dirty" if the module has uncommitted changes."""
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
    except subprocess.CalledProcessError:
        return "unknown (no commit yet)"
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", f"modules/{module}"], cwd=REPO, capture_output=True, text=True,
        check=True
    ).stdout.strip()
    return rev + ("-dirty" if dirty else "")


def deploy(module: str, coyote: Path) -> Path:
    src = module_dir(module)
    if not src.is_dir():
        sys.exit(f"no module '{module}' in {src.parent}")
    cc_ext = coyote / "hw" / "services" / "network" / "hls" / "cc_ext"
    if not cc_ext.is_dir():
        sys.exit(f"{cc_ext} does not exist: is {coyote} a Coyote checkout with the network stack submodule?")

    dst = cc_ext / module
    if dst.exists():
        # Only replace earlier deployments, never a hand-written module (e.g. cc_ext/identity)
        if not (dst / MARKER).is_file():
            sys.exit(f"{dst} exists but was not deployed from here (no {MARKER}), not touching it")
        shutil.rmtree(dst)

    shutil.copytree(src, dst, ignore=NOT_DEPLOYED)
    (dst / MARKER).write_text(
        f"# Deployed copy, do not edit\n\n"
        f"This folder is copied from the cc-ml-modules repository (`modules/{module}`, revision "
        f"`{source_revision(module)}`) by its `tools/deploy.py`. Change the module there and deploy again.\n"
    )
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("module", help="module folder under modules/, e.g. ml_general")
    parser.add_argument("--coyote", type=Path, required=True, help="path to the Coyote checkout")
    args = parser.parse_args()
    dst = deploy(args.module, args.coyote.expanduser().resolve())
    print(f"deployed modules/{args.module} -> {dst}")


if __name__ == "__main__":
    main()
