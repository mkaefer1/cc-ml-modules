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

#include "features/features.hpp"
#include "model/model.hpp"

/**
 * ML CC module EXT_ML_GENERAL (ID CC_MOD_ID_EXT_ML_GENERAL = 17): an ML model trained scenario agnostic.
 *
 *   ccEvent -> features/ (per-QP state; every 16.4 us: feature vector) -> model/ (network -> y) ->
 *   rate integrator (here: rate *= 2^y, clamped) -> rate update
 *
 * Source of truth: the cc-ml-modules repository (modules/ml_general). Coyote's hls/cc_ext/ml_general is a
 * deployed copy (tools/deploy.py), do not edit it there.
 *
 * This header holds everything except the streams, so the same code runs outside HLS (ns-3, dataset
 * replay): the state is an explicit struct passed by reference, never a static variable inside the logic.
 * The HLS top (cc_ext_ml_general.cpp) keeps one state per QP in a table.
 *
 * Until the network exists the model returns y = 0, so the module behaves like EXT_IDENTITY (line rate
 * after INIT, never throttles), but every event already goes through the feature preprocessor.
 */

// Rate inside the module: Mb/s with 16 fraction bits, so that small steps also add up at low rates
// (at 10 Mb/s, +0.07 % is 0.007 Mb/s). Rate updates carry the integer part.
typedef ap_uint<34> mlGeneralRate_t;
static const unsigned ML_GENERAL_RATE_FRAC_BITS = 16;

struct mlGeneralQpState {
    ap_uint<1>      valid;          // set by INIT
    mlGeneralRate_t rate;           // current rate, owned by the rate integrator
    mlGeneralFeatureState features;

    mlGeneralQpState()
        :valid(0), rate(0) {}
};

inline ap_uint<32> ml_general_rate_mbps(mlGeneralRate_t rate) {
    #pragma HLS INLINE
    return ap_uint<32>(rate >> ML_GENERAL_RATE_FRAC_BITS);
}

// 2^(i/64) * 65536 for i = 0..64
static const ap_uint<18> ML_GENERAL_EXP2_TABLE[65] = {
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
inline mlGeneralRate_t ml_general_scale_rate(mlGeneralRate_t rate, mlGeneralLog2Factor_t y) {
    #pragma HLS INLINE
    ap_int<12> y_raw = y.range(11, 0);
    ap_int<2> n = y_raw >> 10;                  // floor(y), -2..1
    ap_uint<10> f = y_raw(9, 0);
    ap_uint<6> idx = f(9, 4);
    ap_uint<4> rem = f(3, 0);
    ap_uint<18> lo = ML_GENERAL_EXP2_TABLE[idx];
    ap_uint<18> hi = ML_GENERAL_EXP2_TABLE[idx + 1];
    ap_uint<18> m = lo + ap_uint<18>((ap_uint<22>(hi - lo) * rem) >> 4);   // 2^f * 65536
    ap_uint<52> scaled = (ap_uint<52>(rate) * m) >> 16;
    if (n < 0) {
        scaled = scaled >> ap_uint<2>(-n);
    } else {
        scaled = scaled << ap_uint<2>(n);
    }
    return mlGeneralRate_t(scaled);
}

/**
 * Rate integrator: rate *= 2^y with y clamped to [ML_GENERAL_ACTION_MIN, ML_GENERAL_ACTION_MAX] and the rate
 * clamped to [CC_MIN_RATE_MBPS, CC_LINE_RATE_MBPS]. Returns true when the rate sent to the stack (integer Mb/s)
 * changed.
 */
inline bool ml_general_apply(mlGeneralQpState& s, const mlGeneralAction& a) {
    #pragma HLS INLINE
    mlGeneralLog2Factor_t y = a.log2_factor;
    if (y < mlGeneralLog2Factor_t(ML_GENERAL_ACTION_MIN)) y = mlGeneralLog2Factor_t(ML_GENERAL_ACTION_MIN);
    if (y > mlGeneralLog2Factor_t(ML_GENERAL_ACTION_MAX)) y = mlGeneralLog2Factor_t(ML_GENERAL_ACTION_MAX);
    if (y == 0) {
        return false;
    }
    const mlGeneralRate_t lo = mlGeneralRate_t(CC_MIN_RATE_MBPS) << ML_GENERAL_RATE_FRAC_BITS;
    const mlGeneralRate_t hi = mlGeneralRate_t(CC_LINE_RATE_MBPS) << ML_GENERAL_RATE_FRAC_BITS;
    mlGeneralRate_t r = ml_general_scale_rate(s.rate, y);
    if (r < lo) r = lo;
    if (r > hi) r = hi;
    bool changed = ml_general_rate_mbps(r) != ml_general_rate_mbps(s.rate);
    s.rate = r;
    return changed;
}

/**
 * Processes one event of a QP. Returns true and sets rate_mbps when a rate update has to be sent.
 */
inline bool ml_general_step(mlGeneralQpState& s, const ccEvent& ev, ap_uint<32>& rate_mbps) {
    #pragma HLS INLINE
    if (ev.type == CC_EV_INIT) {
        // New QP: fresh state, start at line rate
        s = mlGeneralQpState();
        s.valid = 1;
        s.rate = mlGeneralRate_t(CC_LINE_RATE_MBPS) << ML_GENERAL_RATE_FRAC_BITS;
        ml_general_features_init(s.features, ev.ts);
        rate_mbps = ml_general_rate_mbps(s.rate);
        return true;
    }
    if (!s.valid) {
        return false; // signal for a QP without INIT
    }
    if (ml_general_features_update(s.features, ev)) {
        mlGeneralFeature_t x[ML_GENERAL_N_FEATURES];
        ml_general_features_infer(s.features, ev.ts, ml_general_rate_mbps(s.rate), x);
        if (ml_general_apply(s, ml_general_model(x))) {
            rate_mbps = ml_general_rate_mbps(s.rate);
            return true;
        }
    }
    return false;
}
