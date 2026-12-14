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
"""
import importlib.util
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from cc_ml.paths import INCLUDE, MODULES, out_dir


@dataclass(frozen=True)
class Module:
    name: str
    coyote: str
    id: int
    description: str
    features: str
    action_min: float
    action_max: float

    @property
    def dir(self) -> Path:
        return MODULES / self.name

    @property
    def out(self) -> Path:
        """Generated files of the module (training, conversion, checks): out/<name>/."""
        return out_dir(self.name)

    @property
    def firmware_dir(self) -> Path:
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
        return INCLUDE / "cc_ml" / "features" / f"{self.features}.hpp"

    @property
    def has_network(self) -> bool:
        return (self.firmware_dir / f"{self.net_name}.h").is_file()

    def load_py(self, stem: str) -> ModuleType:
        """Imports the module's own Python file <stem>.py (network, loss)."""
        path = self.dir / f"{stem}.py"
        if not path.is_file():
            raise FileNotFoundError(path)
        name = f"ccml_module_{self.name}_{stem}"
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod


def load(name: str) -> Module:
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
    return sorted(p.parent.name for p in MODULES.glob("*/module.toml"))
