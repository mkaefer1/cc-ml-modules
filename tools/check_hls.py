"""Compile an HLS module with g++ and run its software testbench (modules/<module>/tests/tb_<module>.cpp).

Needs no Vitis HLS: the build environment (Coyote's CC interface, a generated rocev2_config.hpp with the
default build values, hls4ml's ap_types) comes from cc_ml_modules.hls_env, the same one sim_includes.py
exports for ns-3. Synthesis (II, resources) still needs Vitis HLS.

    uv run python tools/check_hls.py ml_general --coyote ~/git/eth/Coyote
"""
import argparse
import subprocess
import sys
from pathlib import Path

from cc_ml_modules.hls_env import make_env
from cc_ml_modules.paths import module_dir, out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("module", help="module folder under modules/, e.g. ml_general")
    parser.add_argument("--coyote", type=Path, required=True, help="path to the Coyote checkout")
    args = parser.parse_args()

    tb = module_dir(args.module) / "tests" / f"tb_{args.module}.cpp"
    if not tb.is_file():
        sys.exit(f"missing testbench: {tb}")
    build = out_dir(args.module) / "hls_check"
    try:
        env = make_env(args.module, args.coyote, build / "include")
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"build environment: {e}")

    exe = build / f"tb_{args.module}"
    cmd = ["g++", "-std=c++14", "-O1", "-Wall", "-Wno-unknown-pragmas", *env.gcc_flags(),
           str(tb), *map(str, env.sources), "-o", str(exe)]
    compiled = subprocess.run(cmd, capture_output=True, text=True)
    # Show only warnings located in the module or the testbench (vendor headers are system headers)
    own_paths = [str(env.module_dir)]
    own = [l for l in compiled.stderr.splitlines()
           if any(l.startswith(p) for p in own_paths) and not l.startswith(str(env.firmware_dir))
           and (": warning:" in l or ": error:" in l)]
    if own:
        print("\n".join(own))
    if compiled.returncode != 0:
        print(compiled.stderr)
        sys.exit("compilation failed")
    sys.exit(subprocess.run([str(exe)]).returncode)


if __name__ == "__main__":
    main()
