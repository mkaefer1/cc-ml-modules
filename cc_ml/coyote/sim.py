"""ccml sim: build setup for compiling modules into a simulator (ns-3) as plain C++.

The simulator does not use a module's HLS top (streams, static state table). It talks to the modules through the
plain C++ interface include/cc_ml/sim/api.hpp: one Qp per simulated QP, step() per congestion signal, and an
optional policy that replaces the module's network (training). This command generates, for the given modules
(default: all), into one folder (default out/sim/):

    <out>/<module>/          module_config.hpp, rocev2_config.hpp, ap_axi_sdata.h stub, the HLS top (unused),
                             sim_<module>.cpp: the module behind the simulator interface (glue.hpp), flags.txt
    <out>/sim_registry.cpp   cc_ml_sim::all_modules(): the compiled modules
    <out>/cc_ml.cmake        sources and per-source compile options, for ns-3's src/point-to-point/CMakeLists.txt

Each module is compiled in its own translation unit with its own include paths (every module has a module.hpp
and a module_config.hpp). Each module's glue and hls4ml firmware are compiled with -Dnnet=nnet_<module>, so two
networks do not share template instantiations (their weights would be loaded from the wrong folder: WEIGHTS_DIR
is baked into nnet_helpers.h's templates).

ns-3 picks <repository>/out/sim/cc_ml.cmake up automatically (or -DCC_ML_SIM_CMAKE=<file> at configure). Rerun this
command after adding a module, converting a network for the first time or moving the repository, the venv or
the Coyote checkout; then rebuild ns-3. New weights of an existing network need no rebuild (loaded at runtime).
"""
import sys
from pathlib import Path

from cc_ml.coyote.hls_env import DEFAULT_CONFIG, HlsEnv, make_env
from cc_ml.coyote.templates import render
from cc_ml.module import Module
from cc_ml.paths import INCLUDE, OUT


# ------------------------------------------------------------------------------------------------------------------
# Parameters
# ------------------------------------------------------------------------------------------------------------------
# Default output folder; ns-3's CMake finds out/sim/cc_ml.cmake there without being told.
DEFAULT_OUT: Path = OUT / "sim"


# ------------------------------------------------------------------------------------------------------------------
# ccml sim
# ------------------------------------------------------------------------------------------------------------------
def run(modules: list[Module], coyote: Path, out: Path | None, sets: list[str], ack_ecn: bool) -> None:
    """ccml sim [module ...]: generates the build setup that compiles modules into ns-3.

    Per module, in <out>/<module>/: the build environment (hls_env.make_env), the glue sim_<module>.cpp (from
    templates/sim_module.cpp.in: the module behind the simulator interface include/cc_ml/sim/api.hpp) and flags.txt
    (the compiler flags, to compile the glue by hand). Then sim_registry.cpp (the list of compiled modules) and
    cc_ml.cmake (all sources with their compile options) for ns-3's CMake. Prints one line per module, and whether it
    has a network (without one its action is always 0: keep the rate).

    ns-3 must be rebuilt afterwards; ccml sweep and ccml rl do that.

    Args:
        modules: the modules to compile in.
        coyote: the Coyote checkout.
        out: output folder; None: out/sim/ (any other folder must be passed to ns-3's configure step).
        sets: --set KEY=VALUE overrides of Coyote build values (see parse_overrides).
        ack_ecn: build with EN_ACK_ECN.

    Raises:
        SystemExit: if an override is invalid or a module's build environment cannot be created.
    """
    out = (out or DEFAULT_OUT).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    overrides = parse_overrides(sets)
    parts = []
    for module in modules:
        gen = out / module.name
        try:
            env = make_env(module, coyote, gen, overrides, ack_ecn)
        except (FileNotFoundError, ValueError) as e:
            sys.exit(f"build environment of {module.name}: {e}")
        glue = gen / f"sim_{module.name}.cpp"
        glue.write_text(render("sim_module.cpp.in", module))
        flags = ["-Wno-unknown-pragmas", f"-Dnnet=nnet_{module.name}", *env.gcc_flags()]
        (gen / "flags.txt").write_text(" ".join(f"'{f}'" if '"' in f else f for f in flags) + "\n")
        parts.append(module_cmake(env, glue))
        net = "network" if env.sources else "no network (y = 0)"
        print(f"  {module.name:14s} {module.coyote} (ID {module.id}): {net}")

    registry_cpp = out / "sim_registry.cpp"
    registry_cpp.write_text(registry(modules))
    write_cmake(out, modules, parts, registry_cpp)
    print(f"{out / 'cc_ml.cmake'}")
    if out != DEFAULT_OUT:
        print(f"  configure ns-3 with -DCC_ML_SIM_CMAKE={out / 'cc_ml.cmake'}")
    print("  rebuild ns-3 (ccml sweep / ccml rl build it, or ./ns3 build)")


# ------------------------------------------------------------------------------------------------------------------
# Generated files
# ------------------------------------------------------------------------------------------------------------------
def module_cmake(env: HlsEnv, glue: Path) -> str:
    """The CMake lines that add one module to ns-3: its glue and its network's sources, each with its own options.

    Every source of the module gets -Dnnet=nnet_<module> and the environment's definitions, so two modules'
    networks never share hls4ml template instantiations (WEIGHTS_DIR is baked into them). The glue is compiled with
    the module's include paths and warnings on; the network's generated sources with -w. ns-3's precompiled headers
    are not used for them.

    Args:
        env: the module's build environment.
        glue: the module's sim_<module>.cpp.

    Returns:
        The lines, starting with a comment naming the module.
    """
    name = env.module.name
    defs = [f"nnet=nnet_{name}", *(f"{k}={v}" for k, v in env.definitions.items())]
    glue_opts = ["-Wno-unknown-pragmas", *(f"-I{d}" for d in env.own_include_dirs),
                 *(f"-isystem{d}" for d in env.system_include_dirs)]
    fw_opts = ["-w", *(f"-isystem{d}" for d in env.system_include_dirs)]
    lines = [
        f"# {name} ({env.module.coyote}, ID {env.module.id})",
        f"list(APPEND CC_ML_SOURCES {_q(str(glue))})",
        f"set_source_files_properties({_q(str(glue))} PROPERTIES",
        f"    COMPILE_OPTIONS {_q(_list(glue_opts))}",
        f"    COMPILE_DEFINITIONS {_q(_list(defs))}",
        "    SKIP_PRECOMPILE_HEADERS ON)",
    ]
    for src in env.sources:
        lines += [
            f"list(APPEND CC_ML_SOURCES {_q(str(src))})",
            f"set_source_files_properties({_q(str(src))} PROPERTIES",
            f"    COMPILE_OPTIONS {_q(_list(fw_opts))}",
            f"    COMPILE_DEFINITIONS {_q(_list(defs))}",
            "    SKIP_PRECOMPILE_HEADERS ON)",
        ]
    return "\n".join(lines)


def registry(modules: list[Module]) -> str:
    """The C++ of sim_registry.cpp: cc_ml_sim::all_modules(), which returns the compiled modules.

    Each module's glue defines ccml_sim_module_<name>(); the registry declares and calls them all. ns-3 looks a module
    up in this list by name (--ccModule).

    Args:
        modules: the compiled modules.

    Returns:
        The file's text.
    """
    decls = "\n".join(f"const cc_ml_sim::Module* ccml_sim_module_{m.name}();" for m in modules)
    calls = "\n".join(f"        ccml_sim_module_{m.name}()," for m in modules)
    return f"""// Generated by `ccml sim` (cc-ml-modules), do not edit: the modules compiled into the simulator
#include "cc_ml/sim/api.hpp"

{decls}

namespace cc_ml_sim {{

std::vector<const Module*> all_modules() {{
    return {{
{calls}
    }};
}}

}} // namespace cc_ml_sim
"""


def write_cmake(out: Path, modules: list[Module], parts: list[str], registry_cpp: Path) -> None:
    """Writes <out>/cc_ml.cmake, which ns-3's src/point-to-point/CMakeLists.txt includes.

    It sets CC_ML_MODULES (the names), CC_ML_INCLUDE_DIRS (include/, for cc_ml/sim/api.hpp) and CC_ML_SOURCES (the
    registry and every module's sources, see module_cmake). ns-3 adds them to its library and defines
    CC_ML_ENABLED.

    Args:
        out: the output folder.
        modules: the compiled modules.
        parts: module_cmake's lines of every module.
        registry_cpp: sim_registry.cpp.
    """
    names = " ".join(m.name for m in modules)
    (out / "cc_ml.cmake").write_text(
        f"""# Generated by `ccml sim {names}` (cc-ml-modules), do not edit (rerun the command)
#
# Included by ns-3's src/point-to-point/CMakeLists.txt, which adds CC_ML_SOURCES to the library, CC_ML_INCLUDE_DIRS
# to its include path (for cc_ml/sim/api.hpp) and defines CC_ML_ENABLED.

set(CC_ML_MODULES {_q(_list([m.name for m in modules]))})
set(CC_ML_INCLUDE_DIRS {_q(str(INCLUDE))})
set(CC_ML_SOURCES {_q(str(registry_cpp))})
set_source_files_properties({_q(str(registry_cpp))} PROPERTIES SKIP_PRECOMPILE_HEADERS ON)

{chr(10).join(parts)}
"""
    )


# ------------------------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------------------------
def parse_overrides(items: list[str]) -> dict[str, str]:
    """Parses the --set KEY=VALUE options of ccml sim.

    Args:
        items: the options' values, e.g. ["ROCE_STACK_MAX_QPS=1000"].

    Returns:
        KEY -> VALUE.

    Raises:
        SystemExit: if an item has no "=" or KEY is not a variable of DEFAULT_CONFIG.
    """
    overrides: dict[str, str] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or key not in DEFAULT_CONFIG:
            sys.exit(f"--set {item}: expected KEY=VALUE with KEY one of {', '.join(DEFAULT_CONFIG)}")
        overrides[key] = value
    return overrides


def _q(value: str) -> str:
    """A CMake string literal: the value in double quotes, with backslashes and quotes escaped."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _list(items: list[str]) -> str:
    """A CMake list: the items joined with ";" (semicolons inside items escaped)."""
    return ";".join(i.replace(";", "\\;") for i in items)
