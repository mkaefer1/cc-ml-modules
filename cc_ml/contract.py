"""The fixed-point formats every module shares (C++ side: include/cc_ml/types.hpp).

    feature  ap_fixed<16,1>   model input, range [-1, 1), step 2^-15 (cc_ml::feature_t)
    action   ap_fixed<12,2>   model output y = log2(rate factor), range [-2, 2), step 2^-10 (cc_ml::log2_factor_t)

The feature sets (include/cc_ml/features/) produce features in this format, the networks quantize their input and
output to it (cc_ml.train.quant), and `ccml convert` checks that hls4ml uses exactly these types at the ports.
"""

FEATURE_BITS: int = 16
FEATURE_SCALE: int = 1 << 15          # value * 2^15 = the raw int16
ACTION_BITS: int = 12
ACTION_SCALE: int = 1 << 10           # y * 2^10 = the raw 12-bit integer

# hls4ml precisions of the network ports
INPUT_PRECISION: str = "fixed<16,1,RND_CONV,SAT>"
OUTPUT_PRECISION_PREFIX: str = "fixed<12,2"
