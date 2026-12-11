"""Check that the module's C++ model (model.hpp + the hls4ml network in firmware/) computes exactly what the
trained PyTorch network computes, on real feature vectors.

    uv run python modules/ml_general/model/check_model.py --coyote ~/git/eth/Coyote

Run after convert.py. Compiles tests/tb_model.cpp with g++ (no Vitis), feeds it out/ml_general/train/
convert_inputs.npy (validation features) and compares its actions with network(x) from out/ml_general/train/
model.pt. convert.py already compares hls4ml's own C++ with PyTorch; this adds the module's side: the feature
and action types in model.hpp and the call of the network.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from cc_ml_modules.hls_env import make_env
from cc_ml_modules.paths import module_dir, module_of_script, out_dir
from network import build_export_model

MODULE = module_of_script(__file__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coyote", type=Path, required=True, help="path to the Coyote checkout (CC interface)")
    args = parser.parse_args()

    out = out_dir(MODULE)
    build = out / "check_model"
    env = make_env(MODULE, args.coyote, build / "include")
    if not env.sources:
        sys.exit("no network in model/firmware/: run convert.py first")
    exe = build / "tb_model"
    tb = module_dir(MODULE) / "tests" / "tb_model.cpp"
    cmd = ["g++", "-std=c++14", "-O2", "-w", *env.gcc_flags(), str(tb), *map(str, env.sources), "-o", str(exe)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr)
        sys.exit("compiling tb_model.cpp failed")

    x = np.load(out / "train" / "convert_inputs.npy").astype(np.float32)
    raw = np.round(x * 32768).astype(np.int16)
    if not np.array_equal(raw.astype(np.float32) / 32768, x):
        sys.exit("convert_inputs.npy is not on the ap_fixed<16,1> grid")
    (build / "features.bin").write_bytes(raw.tobytes())
    r = subprocess.run([str(exe), str(build / "features.bin"), str(build / "actions.bin")], capture_output=True,
                       text=True)
    if r.returncode != 0:
        sys.exit(f"tb_model failed: {r.stderr.strip()}")
    y_cpp = np.fromfile(build / "actions.bin", dtype=np.int16).astype(np.float64) / 1024

    model = build_export_model()
    model.load_state_dict(torch.load(out / "train" / "model.pt"))
    model.eval()
    with torch.no_grad():
        y_torch = model(torch.from_numpy(x)).numpy().reshape(-1).astype(np.float64)

    same = y_cpp == y_torch
    print(f"rows: {len(x)}, bit-exact: {100 * same.mean():.2f} %, max |difference|: {np.abs(y_cpp - y_torch).max()}")
    if not same.all():
        sys.exit("the module's C++ model differs from PyTorch")
    print("check_model: ok")


if __name__ == "__main__":
    main()
