"""ccml check-hls: compile a module with g++ and run the testbench of the shared headers
(include/cc_ml/tests/tb_cc_ml.cpp) and the module's own testbench (modules/<module>/tests/tb_<module>.cpp).

Needs no Vitis HLS: the build environment (shared headers, Coyote's CC interface, a generated rocev2_config.hpp with
the default build values, the generated HLS top, hls4ml's ap_types) comes from cc_ml.coyote.hls_env, the same one
`ccml sim` exports for ns-3. Synthesis (II, resources) still needs Vitis HLS.
"""
import subprocess
import sys
from pathlib import Path

from cc_ml.coyote.hls_env import make_env
from cc_ml.module import Module
from cc_ml.paths import INCLUDE


# ------------------------------------------------------------------------------------------------------------------
# ccml check-hls
# ------------------------------------------------------------------------------------------------------------------
def run(module: Module, coyote: Path) -> int:
    """ccml check-hls <module>: compiles and runs the two software testbenches of a module with g++.

    First the testbench of the shared headers (include/cc_ml/tests/tb_cc_ml.cpp: fixed-point helpers, rate
    integrator, feature sets), then the module's own (modules/<module>/tests/tb_<module>.cpp, linked with the
    module's hls4ml network if it has one). Both are built with -O1 -Wall in out/<module>/hls_check/, in the build
    environment of hls_env.make_env. Of the compiler's warnings only those located in the module or in the shared
    headers are printed: Coyote's, hls4ml's and the generated headers are system headers.

    Args:
        module: the module.
        coyote: the Coyote checkout (its CC interface and rocev2_config.hpp.in).

    Returns:
        0 if both testbenches pass, otherwise the exit code of the first one that failed (ccml exits with it).

    Raises:
        SystemExit: if the module has no testbench, the build environment cannot be created (e.g. the module is not
            registered in Coyote), or a testbench does not compile (the full compiler output is printed).
    """
    tb = module.dir / "tests" / f"tb_{module.name}.cpp"
    if not tb.is_file():
        sys.exit(f"missing testbench: {tb}")
    build = module.out / "hls_check"
    try:
        env = make_env(module, coyote, build / "include")
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"build environment: {e}")

    for src in (INCLUDE / "cc_ml" / "tests" / "tb_cc_ml.cpp", tb):
        exe = build / src.stem
        compiled = env.compile([src], exe, opt="-O1", with_firmware=(src == tb))
        # Show only warnings located in the module or the shared headers (vendor and generated headers are system
        # headers)
        own_paths = [str(p) for p in env.own_include_dirs]
        own = [l for l in compiled.stderr.splitlines()
               if any(l.startswith(p) for p in own_paths) and not l.startswith(str(env.firmware_dir))
               and (": warning:" in l or ": error:" in l)]
        if own:
            print("\n".join(own))
        if compiled.returncode != 0:
            print(compiled.stderr)
            sys.exit(f"compiling {src.name} failed")
        code = subprocess.run([str(exe)]).returncode
        if code != 0:
            return code
    return 0
