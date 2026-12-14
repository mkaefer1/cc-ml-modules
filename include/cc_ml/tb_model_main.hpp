/*
 * Copyright (c) 2026, Systems Group, ETH Zurich
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 * may be used to endorse or promote products derived from this software
 * without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
 * IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 * INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
#pragma once

/**
 * Model test, compiled with g++ by `ccml check-model`, which generates
 *
 *   #include "model.hpp"
 *   #define CC_ML_MODULE <module>
 *   #include "cc_ml/tb_model_main.hpp"
 *
 * Feeds feature vectors through <module>::model() (model.hpp -> hls4ml network in firmware/) and writes the actions.
 *   tb_model <features.bin> <actions.bin>
 * features.bin: int16 per feature (value * 2^15), N_FEATURES per row
 * actions.bin:  int16 per row, y * 2^10
 */
#include <cstdint>
#include <cstdio>

#ifndef CC_ML_MODULE
#error "define CC_ML_MODULE as the module's namespace"
#endif

int main(int argc, char* argv[]) {
    namespace mod = CC_ML_MODULE;
    if (argc != 3) {
        fprintf(stderr, "usage: %s <features.bin> <actions.bin>\n", argv[0]);
        return 2;
    }
    if (!mod::HAS_NETWORK) {
        fprintf(stderr, "no network in firmware/: run ccml convert first\n");
        return 1;
    }
    FILE* in = fopen(argv[1], "rb");
    FILE* out = fopen(argv[2], "wb");
    if (!in || !out) return 1;
    int16_t raw[mod::N_FEATURES];
    while (fread(raw, sizeof(raw), 1, in) == 1) {
        cc_ml::feature_t x[mod::N_FEATURES];
        for (unsigned k = 0; k < mod::N_FEATURES; k++) x[k].range(15, 0) = ap_int<16>(raw[k]);
        cc_ml::log2_factor_t a = mod::model(x);
        int16_t y = int16_t(a.range(11, 0).to_int() << 4) >> 4;   // sign-extend 12 bits
        fwrite(&y, sizeof(y), 1, out);
    }
    fclose(in);
    fclose(out);
    return 0;
}
