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
 * Rate integrator for modules whose action is a log2 rate factor: rate *= 2^y per inference point.
 *
 * The rate is kept in Mb/s with 16 fraction bits, so that small steps also add up at low rates (at 10 Mb/s,
 * +0.07 % is 0.007 Mb/s). Rate updates to the stack carry the integer part.
 */

namespace cc_ml {

typedef ap_uint<34> rate_t;
static const unsigned RATE_FRAC_BITS = 16;

inline ap_uint<32> rate_mbps(rate_t rate) {
    #pragma HLS INLINE
    return ap_uint<32>(rate >> RATE_FRAC_BITS);
}

inline rate_t rate_from_mbps(ap_uint<32> mbps) {
    #pragma HLS INLINE
    return rate_t(mbps) << RATE_FRAC_BITS;
}

// 2^(i/64) * 65536 for i = 0..64
static const ap_uint<18> EXP2_TABLE[65] = {
    65536, 66250, 66971, 67700, 68438, 69183, 69936, 70698, 71468, 72246, 73032, 73828, 74632, 75444, 76266,
    77096, 77936, 78785, 79642, 80510, 81386, 82273, 83169, 84074, 84990, 85915, 86851, 87796, 88752, 89719,
    90696, 91684, 92682, 93691, 94711, 95743, 96785, 97839, 98905, 99982, 101070, 102171, 103283, 104408,
    105545, 106694, 107856, 109031, 110218, 111418, 112631, 113858, 115098, 116351, 117618, 118899, 120194,
    121502, 122825, 124163, 125515, 126882, 128263, 129660, 131072
};

/**
 * rate * 2^y. y = n + f with integer n and f in [0, 1) (10 bits); 2^f from a 64-entry table with linear
 * interpolation (relative error below 1e-5), 2^n as a shift.
 */
inline rate_t scale_rate(rate_t rate, log2_factor_t y) {
    #pragma HLS INLINE
    ap_int<12> y_raw = y.range(11, 0);
    ap_int<2> n = y_raw >> 10;                  // floor(y), -2..1
    ap_uint<10> f = y_raw(9, 0);
    ap_uint<6> idx = f(9, 4);
    ap_uint<4> rem = f(3, 0);
    ap_uint<18> lo = EXP2_TABLE[idx];
    ap_uint<18> hi = EXP2_TABLE[idx + 1];
    ap_uint<18> m = lo + ap_uint<18>((ap_uint<22>(hi - lo) * rem) >> 4);   // 2^f * 65536
    ap_uint<52> scaled = (ap_uint<52>(rate) * m) >> 16;
    if (n < 0) {
        scaled = scaled >> ap_uint<2>(-n);
    } else {
        scaled = scaled << ap_uint<2>(n);
    }
    return rate_t(scaled);
}

/**
 * rate *= 2^y with y clamped to [y_min, y_max] (the module's action range) and the rate clamped to
 * [CC_MIN_RATE_MBPS, CC_LINE_RATE_MBPS]. Returns true when the rate sent to the stack (integer Mb/s) changed.
 */
inline bool apply_log2_factor(rate_t& rate, log2_factor_t y, double y_min, double y_max) {
    #pragma HLS INLINE
    if (y < log2_factor_t(y_min)) y = log2_factor_t(y_min);
    if (y > log2_factor_t(y_max)) y = log2_factor_t(y_max);
    if (y == 0) {
        return false;
    }
    const rate_t lo = rate_from_mbps(CC_MIN_RATE_MBPS);
    const rate_t hi = rate_from_mbps(CC_LINE_RATE_MBPS);
    rate_t r = scale_rate(rate, y);
    if (r < lo) r = lo;
    if (r > hi) r = hi;
    bool changed = rate_mbps(r) != rate_mbps(rate);
    rate = r;
    return changed;
}

} // namespace cc_ml
