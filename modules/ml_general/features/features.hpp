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

// Coyote interface (ccEvent, module IDs, constants). Include path: <Coyote>/hw/services/network/hls
#include "ib_transport_protocol/cc/cc_types.hpp"
#include "ap_fixed.h"

/**
 * Feature preprocessor of EXT_ML_GENERAL: turns the stream of ccEvents of one QP into the model's inputs.
 *
 * Per QP it keeps a state (base-RTT tracker, RTT EWMAs, ECN EWMAs, timestamps), updates it on every event and
 * decides when the model runs (inference points). At an inference point it produces the feature vector.
 * See cc-ml-modules wiki/model-design.md and wiki/data-generation.md.
 *
 * The same code runs in the HLS module, in ns-3 and when building the training dataset (dataset/replay.cpp),
 * so the model sees bit-identical features everywhere. Plain C++ with ap_int/ap_fixed, integer arithmetic only,
 * state only in the explicit struct.
 *
 * Inference points: the first ACK at least ML_GENERAL_INFER_INTERVAL cycles after the previous inference point
 * (or after INIT), once an RTT sample exists. Labels in the dataset are defined over the same intervals.
 *
 * Features (all scale free, in [-1, 1), see ml_general_features_infer for the exact scaling):
 *   0 q_fast        queueing delay of the fast RTT EWMA:  log2(rtt_fast / base RTT) / 8
 *   1 q_slow        queueing delay of the slow RTT EWMA:  log2(rtt_slow / base RTT) / 8
 *   2 rtt_trend     log2(rtt_fast / rtt_slow) / 2
 *   3 ecn_fast      per-ACK EWMA of the ECN echo (gain 1/8)
 *   4 ecn_alpha     per-interval EWMA of "ECN seen in this interval" (gain 1/64), DCQCN-alpha-like
 *   5 t_since_ecn   log2(cycles since the last ECN echo or CNP) / 32, 1 if there was none yet
 *   6 t_since_infer log2(cycles since the previous inference point) / 32
 *   7 rate          log2(current rate / line rate) / 16
 * log2 is Mitchell's approximation (leading one + linear mantissa), which is cheap in hardware.
 */

// ------------------------------------------------------------------------------------------------
// Parameters
// ------------------------------------------------------------------------------------------------

static const unsigned ML_GENERAL_N_FEATURES = 8;
static const uint32_t ML_GENERAL_INFER_INTERVAL = 4096;      // cycles between inference points (16.4 us at 250 MHz)
static const uint32_t ML_GENERAL_MIN_RTT_WINDOW = 1u << 23;   // base-RTT window (33.6 ms at 250 MHz)
static const unsigned ML_GENERAL_RTT_FAST_SHIFT = 2;          // RTT EWMA gains: 1/4 and 1/32 per RTT sample
static const unsigned ML_GENERAL_RTT_SLOW_SHIFT = 5;
static const unsigned ML_GENERAL_ECN_FAST_SHIFT = 3;          // ECN EWMA gain per ACK: 1/8
static const unsigned ML_GENERAL_ECN_ALPHA_SHIFT = 6;         // ECN EWMA gain per inference interval: 1/64

// Model input: [-1, 1) with 15 fraction bits
typedef ap_fixed<16, 1> mlGeneralFeature_t;

// ------------------------------------------------------------------------------------------------
// Per-QP state
// ------------------------------------------------------------------------------------------------

struct mlGeneralFeatureState {
    ap_uint<1>  rtt_seen;           // at least one valid RTT sample
    ap_uint<32> rtt_fast;           // RTT EWMAs (cycles)
    ap_uint<32> rtt_slow;
    ap_uint<32> min_cur;            // base RTT: two-window minimum (cycles)
    ap_uint<32> min_prev;
    ap_uint<32> min_window_start;
    ap_uint<16> ecn_fast;           // EWMAs of the ECN echo, value / 65536
    ap_uint<16> ecn_alpha;
    ap_uint<1>  ecn_in_interval;    // ECN echo or CNP since the last inference point
    ap_uint<1>  ecn_seen;           // ECN echo or CNP since INIT
    ap_uint<32> last_ecn_ts;
    ap_uint<32> last_infer_ts;      // previous inference point (INIT at first)
    ap_uint<16> ack_count;          // ACKs since INIT, saturating

    mlGeneralFeatureState()
        :rtt_seen(0), rtt_fast(0), rtt_slow(0), min_cur(0), min_prev(0), min_window_start(0), ecn_fast(0),
         ecn_alpha(0), ecn_in_interval(0), ecn_seen(0), last_ecn_ts(0), last_infer_ts(0), ack_count(0) {}
};

// ------------------------------------------------------------------------------------------------
// Helpers
// ------------------------------------------------------------------------------------------------

/**
 * log2(x) with 8 fraction bits (result / 256), Mitchell's approximation: position of the leading one plus the
 * next 8 bits as a linear mantissa. log2(0) is taken as 0. Error below 0.09.
 */
inline ap_uint<13> ml_general_log2(ap_uint<32> x) {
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
inline mlGeneralFeature_t ml_general_scaled(ap_int<16> log2_diff, unsigned scale_shift) {
    #pragma HLS INLINE
    // value * 2^15 = log2_diff / 256 / 2^s * 2^15 = log2_diff * 2^(7 - s)
    ap_int<24> raw = (scale_shift <= 7) ? ap_int<24>(ap_int<24>(log2_diff) << (7 - scale_shift))
                                        : ap_int<24>(ap_int<24>(log2_diff) >> (scale_shift - 7));
    if (raw > 32767) raw = 32767;
    if (raw < -32768) raw = -32768;
    mlGeneralFeature_t f;
    f.range(15, 0) = raw(15, 0);
    return f;
}

/** Feature value from an EWMA (value / 65536, in [0, 1)) */
inline mlGeneralFeature_t ml_general_fraction(ap_uint<16> ewma) {
    #pragma HLS INLINE
    mlGeneralFeature_t f;
    f.range(15, 0) = ap_uint<16>(ewma >> 1);
    return f;
}

/** x + (target - x) / 2^shift on unsigned values (wrap safe, truncating) */
inline ap_uint<32> ml_general_ewma32(ap_uint<32> x, ap_uint<32> target, unsigned shift) {
    #pragma HLS INLINE
    ap_int<34> diff = ap_int<34>(target) - ap_int<34>(x);
    return ap_uint<32>(ap_int<34>(x) + (diff >> shift));
}

inline ap_uint<16> ml_general_ewma16(ap_uint<16> x, bool one, unsigned shift) {
    #pragma HLS INLINE
    ap_int<18> target = one ? ap_int<18>(65535) : ap_int<18>(0);
    ap_int<18> diff = target - ap_int<18>(x);
    return ap_uint<16>(ap_int<18>(x) + (diff >> shift));
}

inline void ml_general_ecn_mark(mlGeneralFeatureState& f, ap_uint<32> ts) {
    #pragma HLS INLINE
    f.ecn_in_interval = 1;
    f.ecn_seen = 1;
    f.last_ecn_ts = ts;
}

// ------------------------------------------------------------------------------------------------
// Preprocessor
// ------------------------------------------------------------------------------------------------

/** INIT: fresh state, the first interval starts now */
inline void ml_general_features_init(mlGeneralFeatureState& f, ap_uint<32> ts) {
    #pragma HLS INLINE
    f = mlGeneralFeatureState();
    f.last_infer_ts = ts;
}

/**
 * Updates the feature state with one signal (every event type except INIT).
 * Returns true when the model should run after this event (an inference point); then call
 * ml_general_features_infer with the same timestamp.
 */
inline bool ml_general_features_update(mlGeneralFeatureState& f, const ccEvent& ev) {
    #pragma HLS INLINE
    switch (unsigned(ev.type)) {
    case CC_EV_ACK: {
        if (f.ack_count != ap_uint<16>(0xFFFF)) {
            f.ack_count++;
        }
        if (ev.rtt_valid && ev.rtt != 0) {
            if (!f.rtt_seen) {
                f.rtt_seen = 1;
                f.rtt_fast = ev.rtt;
                f.rtt_slow = ev.rtt;
                f.min_cur = ev.rtt;
                f.min_prev = ev.rtt;
                f.min_window_start = ev.ts;
            } else {
                f.rtt_fast = ml_general_ewma32(f.rtt_fast, ev.rtt, ML_GENERAL_RTT_FAST_SHIFT);
                f.rtt_slow = ml_general_ewma32(f.rtt_slow, ev.rtt, ML_GENERAL_RTT_SLOW_SHIFT);
                ap_uint<32> since_window = ev.ts - f.min_window_start;
                if (since_window >= ML_GENERAL_MIN_RTT_WINDOW) {
                    // two-window minimum: forget windows older than the previous one
                    f.min_prev = f.min_cur;
                    f.min_cur = ev.rtt;
                    f.min_window_start = ev.ts;
                } else if (ev.rtt < f.min_cur) {
                    f.min_cur = ev.rtt;
                }
            }
        }
        f.ecn_fast = ml_general_ewma16(f.ecn_fast, ev.ece == 1, ML_GENERAL_ECN_FAST_SHIFT);
        if (ev.ece) {
            ml_general_ecn_mark(f, ev.ts);
        }
        ap_uint<32> since_infer = ev.ts - f.last_infer_ts;
        return f.rtt_seen && since_infer >= ML_GENERAL_INFER_INTERVAL;
    }
    case CC_EV_CNP:
        ml_general_ecn_mark(f, ev.ts);
        return false;
    default:
        // NAK, TIMEOUT: not used yet
        return false;
    }
}

/**
 * At an inference point (ts = the event's timestamp): closes the interval and writes the feature vector.
 * rate_mbps is the QP's current rate (the module's own rate; in the dataset, the expert's rate).
 */
inline void ml_general_features_infer(mlGeneralFeatureState& f, ap_uint<32> ts, ap_uint<32> rate_mbps,
                                      mlGeneralFeature_t x[ML_GENERAL_N_FEATURES]) {
    #pragma HLS INLINE
    // The interval's ECN goes into the alpha-like EWMA first, so the features include it
    f.ecn_alpha = ml_general_ewma16(f.ecn_alpha, f.ecn_in_interval == 1, ML_GENERAL_ECN_ALPHA_SHIFT);

    ap_uint<32> base = (f.min_prev < f.min_cur) ? f.min_prev : f.min_cur;
    ap_int<16> l_base = ml_general_log2(base);
    ap_int<16> l_fast = ml_general_log2(f.rtt_fast);
    ap_int<16> l_slow = ml_general_log2(f.rtt_slow);
    ap_int<16> l_rate = ml_general_log2(rate_mbps);
    ap_int<16> l_line = ml_general_log2(CC_LINE_RATE_MBPS);

    x[0] = ml_general_scaled(l_fast - l_base, 3);
    x[1] = ml_general_scaled(l_slow - l_base, 3);
    x[2] = ml_general_scaled(l_fast - l_slow, 1);
    x[3] = ml_general_fraction(f.ecn_fast);
    x[4] = ml_general_fraction(f.ecn_alpha);
    x[5] = f.ecn_seen ? ml_general_scaled(ml_general_log2(ts - f.last_ecn_ts), 5) : ml_general_scaled(32767, 0);
    x[6] = ml_general_scaled(ml_general_log2(ts - f.last_infer_ts), 5);
    x[7] = ml_general_scaled(l_rate - l_line, 4);

    f.ecn_in_interval = 0;
    f.last_infer_ts = ts;
}
