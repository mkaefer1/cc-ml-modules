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

#include "types.hpp"

/**
 * Fixed-point helpers for feature sets: cheap log2, EWMAs and the conversion of values into feature_t.
 */

namespace cc_ml {

/**
 * log2(x) with 8 fraction bits (result / 256), Mitchell's approximation: position of the leading one plus the
 * next 8 bits as a linear mantissa. log2(0) is taken as 0. Error below 0.09.
 */
inline ap_uint<13> log2_mitchell(ap_uint<32> x) {
    #pragma HLS INLINE
    ap_uint<5> msb = 0;
    for (int i = 0; i < 32; i++) {
        #pragma HLS UNROLL
        if (x[i]) msb = i;
    }
    ap_uint<32> norm = x << (31 - msb);     // leading one at bit 31
    ap_uint<13> res = (ap_uint<13>(msb) << 8) | ap_uint<13>(norm(30, 23));
    return res;
}

/**
 * Feature value from num / (256 * 2^scale_shift), i.e. a log2 difference (8 fraction bits) divided by
 * 2^scale_shift, saturated to [-1, 1).
 */
inline feature_t scaled_log2(ap_int<16> log2_diff, unsigned scale_shift) {
    #pragma HLS INLINE
    // value * 2^15 = log2_diff / 256 / 2^s * 2^15 = log2_diff * 2^(7 - s)
    ap_int<24> raw = (scale_shift <= 7) ? ap_int<24>(ap_int<24>(log2_diff) << (7 - scale_shift))
                                        : ap_int<24>(ap_int<24>(log2_diff) >> (scale_shift - 7));
    if (raw > 32767) raw = 32767;
    if (raw < -32768) raw = -32768;
    feature_t f;
    f.range(15, 0) = raw(15, 0);
    return f;
}

/** Feature value from an EWMA (value / 65536, in [0, 1)) */
inline feature_t fraction(ap_uint<16> ewma) {
    #pragma HLS INLINE
    feature_t f;
    f.range(15, 0) = ap_uint<16>(ewma >> 1);
    return f;
}

/** x + (target - x) / 2^shift on unsigned values (wrap safe, truncating) */
inline ap_uint<32> ewma32(ap_uint<32> x, ap_uint<32> target, unsigned shift) {
    #pragma HLS INLINE
    ap_int<34> diff = ap_int<34>(target) - ap_int<34>(x);
    return ap_uint<32>(ap_int<34>(x) + (diff >> shift));
}

/** EWMA of a 0/1 signal, value / 65536 */
inline ap_uint<16> ewma16(ap_uint<16> x, bool one, unsigned shift) {
    #pragma HLS INLINE
    ap_int<18> target = one ? ap_int<18>(65535) : ap_int<18>(0);
    ap_int<18> diff = target - ap_int<18>(x);
    return ap_uint<16>(ap_int<18>(x) + (diff >> shift));
}

} // namespace cc_ml
