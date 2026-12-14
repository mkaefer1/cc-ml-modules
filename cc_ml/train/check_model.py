"""ccml check-model: check that the module's C++ model (model.hpp + the hls4ml network in firmware/) computes
exactly what the trained PyTorch network computes, on real feature vectors.

Run after ccml convert. Compiles include/cc_ml/tb_model_main.hpp for the module with g++ (no Vitis), feeds it
out/<module>/train/convert_inputs.npy (validation features) and compares its actions with network(x) from
out/<module>/train/model.pt. `ccml convert` already compares hls4ml's own C++ with PyTorch; this adds the module's
side: the feature and action types in model.hpp and the call of the network.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from cc_ml.contract import ACTION_SCALE, FEATURE_SCALE
from cc_ml.coyote.hls_env import make_env
from cc_ml.module import Module


def run(module: Module, coyote: Path) -> None:
    out = module.out
    build = out / "check_model"
    env = make_env(module, coyote, build / "include")
    if not env.sources:
        sys.exit("no network in firmware/: run ccml convert first")
    tb = build / "tb_model.cpp"
    tb.write_text(f'#include "model.hpp"\n#define CC_ML_MODULE {module.name}\n#include "cc_ml/tb_model_main.hpp"\n')
    exe = build / "tb_model"
    r = env.compile([tb], exe, opt="-O2", warnings=False)
    if r.returncode != 0:
        print(r.stderr)
        sys.exit("compiling the model test failed")

    x = np.load(out / "train" / "convert_inputs.npy").astype(np.float32)
    raw = np.round(x * FEATURE_SCALE).astype(np.int16)
    if not np.array_equal(raw.astype(np.float32) / FEATURE_SCALE, x):
        sys.exit("convert_inputs.npy is not on the ap_fixed<16,1> grid")
    (build / "features.bin").write_bytes(raw.tobytes())
    r = subprocess.run([str(exe), str(build / "features.bin"), str(build / "actions.bin")], capture_output=True,
                       text=True)
    if r.returncode != 0:
        sys.exit(f"tb_model failed: {r.stderr.strip()}")
    y_cpp = np.fromfile(build / "actions.bin", dtype=np.int16).astype(np.float64) / ACTION_SCALE

    model = module.load_py("network").build_export_model()
    model.load_state_dict(torch.load(out / "train" / "model.pt"))
    model.eval()
    with torch.no_grad():
        y_torch = model(torch.from_numpy(x)).numpy().reshape(-1).astype(np.float64)

    same = y_cpp == y_torch
    print(f"rows: {len(x)}, bit-exact: {100 * same.mean():.2f} %, max |difference|: {np.abs(y_cpp - y_torch).max()}")
    if not same.all():
        sys.exit("the module's C++ model differs from PyTorch")
    print("check-model: ok")
