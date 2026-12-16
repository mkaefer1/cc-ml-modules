"""ccml deploy: copy a module from this repository into a Coyote checkout.

The module lives here (modules/<module>) and its C++ is copied into Coyote's network stack as
hw/services/network/hls/cc_ext/<module>, where the shell build picks it up (CC_EXT_MODULES):

    cc_ext/<module>/
      module.hpp, model.hpp, firmware/      the module's C++ (everything except Python, configs, tests, READMEs)
      cc_ml/                                the shared headers (include/cc_ml/, without the g++-only *_main.hpp and tests),
                                            so the deployed module is frozen and self-contained
      module_config.hpp, <top>.cpp          generated from module.toml (HLS top, module ID, action range)
      CMakeLists.txt, make.tcl.in           generated build files
      DEPLOYED.md                           marker with the source revision

The copy in Coyote is never edited by hand: it is replaced on every deploy. Afterwards commit the copy inside the
network-stack submodule and bump the submodule in Coyote. Deploy also checks that the module is registered in
Coyote (module ID, supported list, software and driver names) and lists what is missing.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

from cc_ml.coyote.templates import write_build_files, write_generated_sources
from cc_ml.module import Module
from cc_ml.paths import INCLUDE, REPO


# ------------------------------------------------------------------------------------------------------------------
# Parameters
# ------------------------------------------------------------------------------------------------------------------
# Marker file of a deployed copy. Its presence lets deploy replace a folder; folders without it (hand-written
# modules in cc_ext/) are never touched.
MARKER: str = "DEPLOYED.md"

# What of a module's folder is not copied into Coyote, because it does not belong into the hardware build: Python,
# configurations, tests and READMEs.
NOT_DEPLOYED = shutil.ignore_patterns("*.py", "*.toml", "__pycache__", "tests", "README.md")

# What of the shared headers include/cc_ml/ is not copied: the g++-only main programs (*_main.hpp) and the tests.
SHARED_NOT_DEPLOYED = shutil.ignore_patterns("*_main.hpp", "tests", "__pycache__")


# ------------------------------------------------------------------------------------------------------------------
# ccml deploy
# ------------------------------------------------------------------------------------------------------------------
def run(module: Module, coyote: Path) -> None:
    """ccml deploy <module>: copies the module into a Coyote checkout and reports what is missing in Coyote's
    registration.

    A module without a converted network is deployed too, with a note: in hardware it then keeps the rate (like
    EXT_IDENTITY). After a deploy, commit the copy inside the network-stack submodule and bump the submodule in
    Coyote (see the module docstring).

    Args:
        module: the module.
        coyote: the Coyote checkout; ~ and relative paths are resolved.

    Raises:
        SystemExit: see deploy.
    """
    coyote = coyote.expanduser().resolve()
    dst = deploy(module, coyote)
    print(f"deployed modules/{module.name} -> {dst}")
    problems = registration_problems(module, coyote)
    if problems:
        print(f"\n{module.coyote} is not fully registered in {coyote}; add:")
        for p in problems:
            print(f"  {p}")
        print("(see wiki/workflow.md, 'Register a new module')")
    if not module.has_network:
        print(f"note: {module.name} has no network yet (firmware/), it behaves like EXT_IDENTITY")


# ------------------------------------------------------------------------------------------------------------------
# Copying the module into Coyote
# ------------------------------------------------------------------------------------------------------------------
def deploy(module: Module, coyote: Path) -> Path:
    """Replaces Coyote's copy of the module, hw/services/network/hls/cc_ext/<module>/, with a fresh one.

    The copy consists of the module's C++ (without NOT_DEPLOYED), the shared headers as cc_ml/ (without
    SHARED_NOT_DEPLOYED, so the deployed module is self-contained and does not change when this repository does), the
    generated sources and build files (templates.py) and the MARKER file with the source revision.

    Args:
        module: the module.
        coyote: the resolved Coyote checkout.

    Returns:
        The deployed folder.

    Raises:
        SystemExit: if the checkout has no cc_ext/ folder (not Coyote, or the network-stack submodule is not checked
            out), or if the target folder exists but was not deployed from here (no MARKER).
    """
    cc_ext = coyote / "hw" / "services" / "network" / "hls" / "cc_ext"
    if not cc_ext.is_dir():
        sys.exit(f"{cc_ext} does not exist: is {coyote} a Coyote checkout with the network stack submodule?")

    dst = cc_ext / module.name
    if dst.exists():
        # Only replace earlier deployments, never a hand-written module (e.g. cc_ext/identity)
        if not (dst / MARKER).is_file():
            sys.exit(f"{dst} exists but was not deployed from here (no {MARKER}), not touching it")
        shutil.rmtree(dst)

    shutil.copytree(module.dir, dst, ignore=NOT_DEPLOYED)
    shutil.copytree(INCLUDE / "cc_ml", dst / "cc_ml", ignore=SHARED_NOT_DEPLOYED)
    write_generated_sources(module, dst)
    write_build_files(module, dst)
    (dst / MARKER).write_text(
        f"# Deployed copy, do not edit\n\n"
        f"This folder is generated from the cc-ml-modules repository (`modules/{module.name}` and the shared "
        f"`include/cc_ml/`, revision `{source_revision(module)}`) by `ccml deploy {module.name}`. Change the module "
        f"there and deploy again.\n"
    )
    return dst


# ------------------------------------------------------------------------------------------------------------------
# Checking the registration in Coyote
# ------------------------------------------------------------------------------------------------------------------
def registration_problems(module: Module, coyote: Path) -> list[str]:
    """Checks that Coyote knows the module, and lists what is missing.

    A module must be registered in four places of Coyote (wiki/workflow.md, 'Register a new module'):
      - hls/ib_transport_protocol/cc/cc_types.hpp: its ID, CC_MOD_ID_<coyote> = <id>;
      - hls/rocev2/CMakeLists.txt: its name in CC_EXT_MODULES_SUPPORTED;
      - sw/include/coyote/cDefs.hpp: its name and ID in enum CcModule (software selects it by this);
      - driver/src/coyote_sysfs.c: its name for the ID (the sysfs printout).
    Each is checked with a regular expression on the file (case-insensitive).

    Args:
        module: the module.
        coyote: the Coyote checkout.

    Returns:
        One entry "<file relative to Coyote>: <what to add>" per missing registration; empty if complete.
    """
    stack = coyote / "hw" / "services" / "network" / "hls"
    checks = [
        (stack / "ib_transport_protocol" / "cc" / "cc_types.hpp",
         rf"CC_MOD_ID_{module.coyote}\s*=\s*{module.id}\s*;",
         f"static const uint8_t CC_MOD_ID_{module.coyote} = {module.id};"),
        (stack / "rocev2" / "CMakeLists.txt",
         rf"set\(CC_EXT_MODULES_SUPPORTED[^)]*\b{module.coyote}\b",
         f"{module.coyote} in CC_EXT_MODULES_SUPPORTED"),
        (coyote / "sw" / "include" / "coyote" / "cDefs.hpp",
         rf"\b{module.coyote}\s*=\s*{module.id}\b",
         f"{module.coyote} = {module.id}, in enum CcModule"),
        (coyote / "driver" / "src" / "coyote_sysfs.c",
         rf"case\s+0x{module.id:02x}\s*:\s*return\s+\"{module.coyote}\"",
         f'case 0x{module.id:02x}: return "{module.coyote}";'),
    ]
    problems = []
    for path, pattern, what in checks:
        if not path.is_file() or not re.search(pattern, path.read_text(), re.IGNORECASE):
            problems.append(f"{path.relative_to(coyote)}: {what}")
    return problems


# ------------------------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------------------------
def source_revision(module: Module) -> str:
    """The revision of this repository a deploy is made from, for the MARKER file.

    Args:
        module: the module (its folder and the shared files decide "dirty").

    Returns:
        The short commit hash, with "-dirty" if the module, include/ or the templates have uncommitted changes;
        "unknown (no commit yet)" in a repository without commits.
    """
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
    except subprocess.CalledProcessError:
        return "unknown (no commit yet)"
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", f"modules/{module.name}", "include", "cc_ml/coyote/templates"],
        cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()
    return rev + ("-dirty" if dirty else "")
