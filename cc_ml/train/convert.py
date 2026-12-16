"""ccml convert: convert a module's trained network to HLS C++: PyTorch/Brevitas -> QONNX -> hls4ml, checked
bit-exactly.

Reads out/<module>/train/model.pt and convert_inputs.npy (written by ccml train; real feature vectors from the
validation split) and the module's network.build_export_model() (the export form training saved).

    ccml convert ml_general               -> modules/ml_general/firmware/ (the module's network)
    ccml convert ml_general --no-install  -> only out/ml_general/hls_prj/
    ccml convert ml_general --synth       + Vitis HLS synthesis report

Runs without Xilinx tools: hls_model.compile() builds the generated C++ with g++ (hls4ml ships the ap_fixed
headers). Synthesis (hls_model.build(), --synth) needs Vitis HLS.

The generated firmware/ (network function <module>_net(), types, weights, hls4ml's nnet_utils) is copied into the
module's folder, where model.hpp includes it and the module's build files pick it up.
"""
import shutil
import sys

import numpy as np
import torch
import hls4ml
from brevitas.export import export_qonnx
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.channels_last import ConvertToChannelsLastAndClean
from qonnx.transformation.gemm_to_matmul import GemmToMatMul
from qonnx.util.cleanup import cleanup_model

from cc_ml.contract import ACTION_SCALE, INPUT_PRECISION, OUTPUT_PRECISION_PREFIX
from cc_ml.module import Module


# ------------------------------------------------------------------------------------------------------------------
# ccml convert
# ------------------------------------------------------------------------------------------------------------------
def run(module: Module, install: bool, synth: bool) -> None:
    """ccml convert <module>: converts the trained network into HLS C++ with hls4ml and checks it bit for bit.

    Steps (numbered like the comments in the code):
      1. load the export form (network.build_export_model()) with the weights of out/<module>/train/model.pt, and
         the validation inputs convert_inputs.npy;
      2. export it to QONNX: an ONNX graph whose Quant nodes describe every fixed-point format;
      3. clean the graph into the form hls4ml expects (channels last, Gemm as MatMul);
      4. convert with hls4ml (Vitis backend, io_parallel, Resource strategy, reuse factor 4, 250 MHz). The formats of
         quantized tensors come from the Quant nodes; the input port is set to the feature format, and the network
         function is named <module>_net() so several modules can be linked into one binary;
      5. compile the generated C++ with g++ and compare its outputs with PyTorch's on every validation input;
         prints the share of bit-exact outputs and every layer's precision;
      6. install the generated firmware/ into the module folder, replacing the old one (without hls4ml's ap_types
         and the g++ libraries), unless install is False;
      7. with synth: Vitis HLS synthesis and its report (latency, II, resources).
    Intermediate files go to out/<module>/ (model_qonnx.onnx, model_clean.onnx, hls_prj/).

    Args:
        module: the module.
        install: install the network into modules/<module>/firmware/ (--no-install: False).
        synth: run synthesis (needs Vitis HLS on the PATH).

    Raises:
        SystemExit: if the output's precision is not the action format, or any output differs from PyTorch; nothing
            is installed then.
    """
    out = module.out
    firmware = module.firmware_dir

    # 1. Load the trained model
    model = module.load_py("network").build_export_model()
    model.load_state_dict(torch.load(out / "train" / "model.pt"))
    model.eval()
    x_test = np.load(out / "train" / "convert_inputs.npy")

    # 2. Export to QONNX: an ONNX graph plus "Quant" nodes that describe each fixed-point format
    export_qonnx(model, torch.from_numpy(x_test[:1]), export_path=str(out / "model_qonnx.onnx"))

    # 3. Clean up the graph into the form hls4ml expects
    qmodel = ModelWrapper(str(out / "model_qonnx.onnx"))
    qmodel = cleanup_model(qmodel)
    qmodel = qmodel.transform(ConvertToChannelsLastAndClean())
    qmodel = qmodel.transform(GemmToMatMul())
    qmodel = cleanup_model(qmodel)
    qmodel.save(str(out / "model_clean.onnx"))

    # 4. hls4ml configuration. The precisions of quantized tensors come from the QONNX Quant nodes;
    #    default_precision only applies to what is left (accumulators etc.). ReuseFactor trades
    #    multipliers (area) for initiation interval.
    config = hls4ml.utils.config_from_onnx_model(
        qmodel, granularity="name", backend="Vitis", default_precision="fixed<24,10>", default_reuse_factor=4
    )
    config["Model"]["Strategy"] = "Resource"
    # The model input port: the feature format ap_fixed<16,1> (= network.input_quant()), so the feature
    # preprocessor's values pass unchanged, and float inputs in predict() are rounded like Brevitas rounds them.
    config["LayerName"]["global_in"]["Precision"] = INPUT_PRECISION

    hls_model = hls4ml.converters.convert_from_onnx_model(
        qmodel,
        hls_config=config,
        output_dir=str(out / "hls_prj"),
        # The network function is <project_name>(): unique per module, so several modules can be linked into one
        # simulator binary
        project_name=module.net_name,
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
    print(f"max |difference|: {diff.max():.6f} (output step {1 / ACTION_SCALE:.6f})")
    print("layer precisions:")
    for layer in hls_model.get_layers():
        print(f"  {layer.name:24s} {layer.class_name:16s} {layer.get_output_variable().type.precision}")

    # The network's output type must be the action type of model.hpp, and the C++ must match PyTorch exactly
    out_precision = str(list(hls_model.get_layers())[-1].get_output_variable().type.precision)
    if not out_precision.startswith(OUTPUT_PRECISION_PREFIX):
        sys.exit(f"output precision {out_precision}, expected {OUTPUT_PRECISION_PREFIX},...>: check network.output_quant()")
    if np.any(diff != 0):
        sys.exit("hls4ml C++ and PyTorch differ: not installing the network")

    # 6. Install the generated network into the module (firmware/). Not copied: hls4ml's ap_types (Vitis
    #    ships them; g++ builds get them from the hls4ml package) and the g++ libraries of step 5
    if install:
        if firmware.exists():
            shutil.rmtree(firmware)
        shutil.copytree(out / "hls_prj" / "firmware", firmware, ignore=shutil.ignore_patterns("ap_types", "*.so"))
        print(f"installed the network into {firmware}")

    # 7. Optional, on a machine with Vitis HLS on the PATH: synthesize and print latency, II and resources
    if synth:
        hls_model.build(csim=False, synth=True, export=True)  # export=True: packaged IP in out/<module>/hls_prj
        hls4ml.report.read_vivado_report(str(out / "hls_prj"))
