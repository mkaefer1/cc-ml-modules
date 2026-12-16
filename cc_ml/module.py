"""A CC module: its folder modules/<name>/ and its definition module.toml.

    modules/<name>/
      module.toml       definition (below)
      module.hpp        the module's logic in namespace <name>: QpState, step()
      model.hpp         the network call: <name>::model(features) -> log2 factor
      network.py        the network (Brevitas): build_model(), to_export(), build_export_model()
      loss.py           build_loss(params) for supervised training
      train.toml        training configuration
      firmware/         the network as HLS C++ (hls4ml), written by `ccml convert`
      tests/tb_<name>.cpp  software testbench (`ccml check-hls`)

module.toml:

    coyote = "EXT_ML_GENERAL"       Coyote's name of the module (CC_EXT_MODULES entry, CC_MOD_ID_<coyote>)
    id = 17                         Coyote's module ID (cc_types.hpp), 16 or higher
    description = "..."             one line, also the IP's display name
    features = "general_v1"         feature set: include/cc_ml/features/<features>.hpp, namespace cc_ml::<features>
    [action]
    min = -1.0                      range of y = log2(rate factor) per inference point: the rate integrator
    max = 0.25                      clamps to it, and supervised labels are clipped to it

Every ccml command that works on a module starts with load(name) and from then on asks the returned Module where
the module's files are and what its settings are, so the folder layout and naming conventions live here only:

    m = load("rl_general")
    m.dir, m.out, m.firmware_dir        modules/rl_general/, out/rl_general/, modules/rl_general/firmware/
    net = m.load_py("network")          the module's network.py, imported
    model = net.build_model()
"""
import importlib.util
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from cc_ml.paths import INCLUDE, MODULES, out_dir


# ------------------------------------------------------------------------------------------------------------------
# The module definition
# ------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Module:
    """One CC module: the values of its module.toml, plus the paths and names derived from them.

    A dataclass: the class only lists its fields, and @dataclass generates __init__ (Module(name=..., ...)),
    __repr__ (readable printing) and __eq__ (equal when all fields are). frozen=True makes the fields read-only
    after construction (assigning one raises FrozenInstanceError), since a loaded definition is a fixed fact
    that no command should change; frozen instances are also hashable.

    Create one with load(name), which reads and checks module.toml, not with Module(...) directly.

    The properties (read like fields: m.dir, not m.dir()) compute paths and names from the fields, so every
    command uses the same conventions.
    """
    name: str           # the folder name under modules/, e.g. "rl_general"; also the C++ namespace
    coyote: str         # Coyote's name of the module, e.g. "EXT_RL_GENERAL" (CC_MOD_ID_<coyote>)
    id: int             # Coyote's module ID, 16..254 for external modules (cc_types.hpp)
    description: str    # one line; also the display name of the HLS IP
    features: str       # feature set, e.g. "general_v1": include/cc_ml/features/<features>.hpp
    action_min: float   # range of the action y = log2(rate factor) per inference point; the rate integrator
    action_max: float   # clamps to it, supervised labels are clipped to it

    @property
    def dir(self) -> Path:
        """The module's folder: modules/<name>/."""
        return MODULES / self.name

    @property
    def out(self) -> Path:
        """Generated files of the module (training, conversion, checks): out/<name>/."""
        return out_dir(self.name)

    @property
    def firmware_dir(self) -> Path:
        """The converted network (HLS C++), written by ccml convert: modules/<name>/firmware/."""
        return self.dir / "firmware"

    @property
    def net_name(self) -> str:
        """Name of the hls4ml network function (unique per module, so several modules link into one binary)."""
        return f"{self.name}_net"

    @property
    def top_name(self) -> str:
        """Coyote's IP and HLS project name: cc_<coyote name in lower case>, e.g. cc_ext_ml_general."""
        return f"cc_{self.coyote.lower()}"

    @property
    def features_header(self) -> Path:
        """The C++ header of the module's feature set: include/cc_ml/features/<features>.hpp."""
        return INCLUDE / "cc_ml" / "features" / f"{self.features}.hpp"

    @property
    def has_network(self) -> bool:
        """True once ccml convert has written the network (firmware/<name>_net.h exists). Without it the module's
        model.hpp falls back to a fixed action."""
        return (self.firmware_dir / f"{self.net_name}.h").is_file()

    def load_py(self, stem: str) -> ModuleType:
        """Imports one of the module's own Python files, modules/<name>/<stem>.py, and returns it as a Python module.

        Use the result like an import: net = m.load_py("network"); net.build_model(). A plain `import network` cannot do
        this: modules/<name>/ is not a Python package, and every module has its own network.py. So the file is imported
        by its path, under the unique name ccml_module_<name>_<stem>, and two modules' files never collide. Imported
        files are kept in sys.modules: a second call returns the same object, and the file runs only once per process.

        Args:
            stem: the file name without .py, e.g. "network" or "loss".

        Returns:
            The imported Python module.

        Raises:
            FileNotFoundError: if the file does not exist.
        """
        path = self.dir / f"{stem}.py"
        if not path.is_file():
            raise FileNotFoundError(path)
        name = f"ccml_module_{self.name}_{stem}"
        if name in sys.modules:
            return sys.modules[name]              # imported before: the cached module
        # how to load the file (a spec), an empty module object from it, registered before running the file (as
        # Python's own import does, so imports inside the file that refer back to it work), then run the file
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod


# ------------------------------------------------------------------------------------------------------------------
# Loading modules
# ------------------------------------------------------------------------------------------------------------------
def load(name: str) -> Module:
    """Reads modules/<name>/module.toml and returns the checked Module.

    Every ccml command that works on a module calls this first (see cli.main).

    Args:
        name: the module's folder name under modules/, e.g. "rl_general".

    Returns:
        The Module.

    Raises:
        SystemExit: with a message when
          - the folder or its module.toml does not exist (the message lists the existing modules),
          - the Coyote name does not start with EXT_ or the ID is outside 16..254 (Coyote's range for external
            modules; lower IDs are its built-in ones),
          - the feature set has no header in include/cc_ml/features/,
          - the action range does not contain 0 or does not fit into [-2, 2), the range of the hardware's action
            type ap_fixed<12,2>.
        KeyError: if module.toml lacks a key.
    """
    path = MODULES / name / "module.toml"
    if not path.is_file():
        known = ", ".join(all_names()) or "none"
        raise SystemExit(f"no module '{name}' ({path} missing); modules: {known}")
    cfg = tomllib.loads(path.read_text())
    m = Module(
        name=name,
        coyote=cfg["coyote"],
        id=int(cfg["id"]),
        description=cfg["description"],
        features=cfg["features"],
        action_min=float(cfg["action"]["min"]),
        action_max=float(cfg["action"]["max"]),
    )
    if not m.coyote.startswith("EXT_") or m.id < 16 or m.id > 254:
        raise SystemExit(f"{path}: external modules are named EXT_* and have an ID in 16..254")
    if not m.features_header.is_file():
        raise SystemExit(f"{path}: feature set '{m.features}' does not exist ({m.features_header})")
    if not -2.0 <= m.action_min < 0.0 < m.action_max < 2.0:
        raise SystemExit(f"{path}: the action range must contain 0 and lie inside [-2, 2) (ap_fixed<12,2>)")
    return m


def all_names() -> list[str]:
    """The names of all modules: every folder under modules/ that has a module.toml.

    Used by ccml list, by load's error message and by commands that act on all modules (ccml sim without arguments).

    Returns:
        The folder names, sorted.
    """
    return sorted(p.parent.name for p in MODULES.glob("*/module.toml"))
