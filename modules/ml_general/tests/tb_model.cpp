// Model test of ml_general, compiled with g++ by model/check_model.py: feeds feature vectors through
// ml_general_model() (model.hpp -> hls4ml network in firmware/) and writes the actions.
//   tb_model <features.bin> <actions.bin>
// features.bin: int16 per feature (value * 2^15), ML_GENERAL_N_FEATURES per row
// actions.bin:  int16 per row, y * 2^10
#include <cstdint>
#include <cstdio>

#include "model/model.hpp"

int main(int argc, char* argv[]) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <features.bin> <actions.bin>\n", argv[0]);
        return 2;
    }
#if !ML_GENERAL_HAS_NETWORK
    fprintf(stderr, "no network in model/firmware/: run convert.py first\n");
    return 1;
#else
    FILE* in = fopen(argv[1], "rb");
    FILE* out = fopen(argv[2], "wb");
    if (!in || !out) return 1;
    int16_t raw[ML_GENERAL_N_FEATURES];
    while (fread(raw, sizeof(raw), 1, in) == 1) {
        mlGeneralFeature_t x[ML_GENERAL_N_FEATURES];
        for (unsigned k = 0; k < ML_GENERAL_N_FEATURES; k++) x[k].range(15, 0) = ap_int<16>(raw[k]);
        mlGeneralAction a = ml_general_model(x);
        int16_t y = int16_t(a.log2_factor.range(11, 0).to_int() << 4) >> 4;   // sign-extend 12 bits
        fwrite(&y, sizeof(y), 1, out);
    }
    fclose(in);
    fclose(out);
    return 0;
#endif
}
