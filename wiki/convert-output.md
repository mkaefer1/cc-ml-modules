# What `ccml convert` produces

`ccml convert <module>` (`cc_ml/train/convert.py`) produces two kinds of output: **files in `out/<module>/`** and a **check printed to
the terminal**. It then installs the generated network into the module (`modules/<module>/firmware/`).
The examples below are from an early toy model of `ml_general` (4 inputs in `ap_fixed<8,1>`); the current
module uses 8 inputs in `ap_fixed<16,1>` and an `ap_fixed<12,2>` output (see [training.md](training.md)). The
network function is named `<module>_net()`.
The most important file is a C++ function that computes the neural network with fixed-point numbers,
which Vitis HLS can turn into hardware.

## 1. Intermediate files: the exported model

| File | Content |
|---|---|
| `out/ml_general/model_qonnx.onnx` (+ `.data`) | The model as exported by Brevitas: an ONNX graph with weights, plus `Quant` nodes recording each tensor's fixed-point format |
| `out/ml_general/model_clean.onnx` | The same graph after the QONNX cleanup, in the form hls4ml reads |

These are only needed for debugging. They can be viewed in [Netron](https://netron.app).

## 2. The main product: the HLS project `out/ml_general/hls_prj/`

### `firmware/`: what ends up on the FPGA

**`ml_general_net.cpp`** is the network as one C++ function (shortened):

```cpp
void ml_general_net(input_t global_in[4], result_t layer65_out[1]) {
    #pragma HLS INTERFACE ap_vld port=global_in,layer65_out   // ports with a "valid" signal
    #pragma HLS DATAFLOW                                      // layers run as a pipeline

    nnet::dense<...>(global_in,   layer63_out, w63, b63);  // 4  -> 32
    nnet::relu<...> (layer63_out, layer47_out);
    nnet::dense<...>(layer47_out, layer64_out, w64, b64);  // 32 -> 32
    nnet::relu<...> (layer64_out, layer51_out);
    nnet::dense<...>(layer51_out, layer65_out, w65, b65);  // 32 -> 1
}
```

It is a direct copy of the PyTorch model: Linear → ReLU → Linear → ReLU → Linear. The layers come from
hls4ml's library `nnet_utils/`, which holds templates for dense layers, activations and so on. The
`#pragma HLS` lines tell Vitis HLS how to build the hardware.

The other files in `firmware/`:

- **`ml_general_net.h`**: the function declaration. This is what a Coyote CC module `#include`s and calls.
- **`defines.h`**: the number type of every tensor, e.g.
  `typedef ap_fixed<8,1,AP_RND_CONV,AP_SAT> input_t;`. This is the quantization as C++ types.
- **`parameters.h`**: a config struct for each layer, e.g. `n_in = 4`, `n_out = 32`, `reuse_factor = 4`,
  `strategy = resource`, and `n_zeros` (weights rounded to 0 cost no multiplier).
- **`weights/w63.h`, `b63.h`, …**: the trained weights and biases as C++ constant arrays, e.g.
  `weight63_t w63[128] = {-0.000000, 0.265625, -0.406250, …}`. Every value lies on the fixed-point grid
  (here multiples of 1/64). In hardware these become constants inside the multipliers, not memory that
  is read at runtime. The `.txt` copies are only used in simulation.
- **`ap_types/`**: Xilinx's `ap_fixed`/`ap_int` headers, so the code also compiles with plain g++.
- **`ml_general_net-*.so`**: the g++-compiled library that `hls_model.predict()` calls for the comparison. One is
  created per run; they can be ignored.

### Project root: Vitis HLS scripts

- **`build_prj.tcl`, `project.tcl`**: the Vitis HLS project with top function `ml_general_net`, part `xcu55c`
  and a 4 ns clock (250 MHz). `--synth` runs this script: C synthesis (`csynth_design`), then
  `export_design` packages the hardware as a Vivado IP.
- **`ml_general_net_test.cpp`, `tb_data/`**: a C++ testbench for Vitis' own simulation. `tb_data/` is empty
  because `ccml convert` does not pass test data to hls4ml. The check in `ccml convert` covers this instead.
- **`ml_general_net_bridge.cpp`, `build_lib.sh`**: the glue that lets Python call the C++ for `predict()`.
- **`hls4ml_config.yml`**: the complete configuration that was used, for reproducing the build.
- **`vivado_synth.tcl`, `build_opt.tcl`**: optional extra steps (logic synthesis in Vivado, build options).

## 3. The check in the terminal

`ccml convert` runs the 20,000 test samples through both the PyTorch model and the compiled C++ and
compares the results:

```
bit-exact:        100.00 %       <- C++ (hardware) computes exactly what PyTorch computes
max |difference|: 0.000000
layer precisions:                <- the fixed-point type of every layer in hardware
  global_in   Input   fixed<8,1,...>
  ...
```

`bit-exact: 100.00 %` means the hardware will compute exactly the same thing as the trained model.

## 4. Only with `--synth`, on a machine with Vitis HLS

The script additionally creates `out/ml_general/hls_prj/ml_general_net_prj/`. It contains the synthesis reports (latency
in cycles, II, LUT/FF/DSP/BRAM usage) and, under `solution1/impl/ip/`, the exported IP.

## How this gets into Coyote

**The exported IP is not used directly.** Instead, `firmware/` (the C++ source) is compiled together
with the module's own C++. `ccml convert` copies `out/<module>/hls_prj/firmware/` (without hls4ml's `ap_types`
and the `.so` files) to `modules/<module>/firmware/`, where `model.hpp` calls the network and the
module's build files pick it up. `ccml deploy` copies the module, firmware included, to
`hw/services/network/hls/cc_ext/<module>/` in Coyote.
Roughly:

```cpp
void cc_ext_ml_top(stream<ccEvent>& init, stream<ccEvent>& ev, stream<ccExtRateUpd>& rate) {
    // per-QP feature state, ccEvent -> 4 features as input_t (same scaling as to_model_inputs)
    ml_general_net(features, out);                       // the hls4ml function
    // out (fraction of line rate) -> rate_mbps -> rate.write(...)
}
```

That is one HLS project, which yields one IP. Coyote's existing `CC_EXT_MODULES` flow builds it like
`cc_ext_identity`, so no SystemVerilog adapter is needed.
