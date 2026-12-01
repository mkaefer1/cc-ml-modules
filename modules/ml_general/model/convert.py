"""Convert the trained network to HLS C++: PyTorch/Brevitas -> QONNX -> hls4ml, checked bit-exactly.

    uv run python modules/ml_general/model/convert.py               -> model/firmware/ (the module's network)
    uv run python modules/ml_general/model/convert.py --no-install  -> only out/ml_general/hls_prj/
    uv run python modules/ml_general/model/convert.py --synth       + Vitis HLS synthesis report

Runs without Xilinx tools: hls_model.compile() builds the generated C++ with g++ (hls4ml ships the
ap_fixed headers). Synthesis (hls_model.build(), --synth) needs Vitis HLS.

The generated firmware/ (network function <module>_net(), types, weights, hls4ml's nnet_utils) is copied
next to this script, where model.hpp includes it and the module's build files pick it up.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import hls4ml
from brevitas.export import export_qonnx
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.channels_last import ConvertToChannelsLastAndClean
from qonnx.transformation.gemm_to_matmul import GemmToMatMul
from qonnx.util.cleanup import cleanup_model

from cc_ml_modules.paths import module_of_script, out_dir
from network import CcMlp

MODULE = module_of_script(__file__)
OUT = out_dir(MODULE)
FIRMWARE = Path(__file__).resolve().parent / "firmware"

# 1. Load the trained model
model = CcMlp()
model.load_state_dict(torch.load(OUT / "model.pt"))
model.eval()
x_test = np.load(OUT / "x_test.npy")

# 2. Export to QONNX: an ONNX graph plus "Quant" nodes that describe each fixed-point format
export_qonnx(model, torch.from_numpy(x_test[:1]), export_path=str(OUT / "model_qonnx.onnx"))

# 3. Clean up the graph into the form hls4ml expects
qmodel = ModelWrapper(str(OUT / "model_qonnx.onnx"))
qmodel = cleanup_model(qmodel)
qmodel = qmodel.transform(ConvertToChannelsLastAndClean())
qmodel = qmodel.transform(GemmToMatMul())
qmodel = cleanup_model(qmodel)
qmodel.save(str(OUT / "model_clean.onnx"))

# 4. hls4ml configuration. The precisions of quantized tensors come from the QONNX Quant nodes;
#    default_precision only applies to what is left (accumulators etc.). ReuseFactor trades
#    multipliers (area) for initiation interval.
config = hls4ml.utils.config_from_onnx_model(
    qmodel, granularity="name", backend="Vitis", default_precision="fixed<24,10>", default_reuse_factor=4
)
config["Model"]["Strategy"] = "Resource"
# The model input port: the same 8-bit format as the Brevitas input quantizer (round, saturate).
# The hardware feature stage then hands over exactly this type, and float inputs in predict()
# are rounded like Brevitas rounds them.
config["LayerName"]["global_in"]["Precision"] = "fixed<8,1,RND_CONV,SAT>"

hls_model = hls4ml.converters.convert_from_onnx_model(
    qmodel,
    hls_config=config,
    output_dir=str(OUT / "hls_prj"),
    # The network function is <project_name>(): unique per module, so several modules can be linked into one
    # simulator binary
    project_name=f"{MODULE}_net",
    backend="Vitis",
    io_type="io_parallel",
    part="xcu55c-fsvh2892-2L-e",
    clock_period=4,  # nclk, 250 MHz
)

# 5. Compile the generated C++ with g++ and compare with Brevitas
hls_model.compile()
y_hls = hls_model.predict(np.ascontiguousarray(x_test)).reshape(-1, 1)
with torch.no_grad():
    y_torch = model(torch.from_numpy(x_test)).numpy()

diff = np.abs(y_hls - y_torch)
print(f"samples:          {len(x_test)}")
print(f"bit-exact:        {np.mean(diff == 0) * 100:.2f} %")
print(f"max |difference|: {diff.max():.6f} (output step {1/128:.6f})")
print("layer precisions:")
for layer in hls_model.get_layers():
    print(f"  {layer.name:24s} {layer.class_name:16s} {layer.get_output_variable().type.precision}")

# 6. Install the generated network into the module (model/firmware/). Not copied: hls4ml's ap_types (Vitis
#    ships them; g++ builds get them from the hls4ml package) and the g++ libraries of step 5
if "--no-install" not in sys.argv:
    if FIRMWARE.exists():
        shutil.rmtree(FIRMWARE)
    shutil.copytree(OUT / "hls_prj" / "firmware", FIRMWARE, ignore=shutil.ignore_patterns("ap_types", "*.so"))
    print(f"installed the network into {FIRMWARE}")

# 7. Optional, on a machine with Vitis HLS on the PATH: synthesize and print latency, II and resources
if "--synth" in sys.argv:
    hls_model.build(csim=False, synth=True, export=True)  # export=True: packaged IP in out/<module>/hls_prj
    hls4ml.report.read_vivado_report(str(OUT / "hls_prj"))
