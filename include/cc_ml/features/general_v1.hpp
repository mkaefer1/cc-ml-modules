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

#include "../fixed_math.hpp"

/**
 * Feature set general_v1: turns the stream of ccEvents of one QP into 8 model inputs, without a fixed base RTT
 * (see cc-ml-modules wiki/model-design.md and wiki/data-generation.md). Used by ml_general and rl_general.
 *
 * Per QP it keeps a state (base-RTT tracker, RTT EWMAs, ECN EWMAs, timestamps), updates it on every event and
 * decides when the model runs (inference points). At an inference point it produces the feature vector.
 *
 * The same code runs in the HLS modules, in ns-3 and when building the training dataset (ccml dataset, through
 * replay_main.hpp), so the model sees bit-identical features everywhere. Do not change its results: a change is a
 * new feature set (see types.hpp).
 *
 * Inference points: the first ACK at least INFER_INTERVAL cycles after the previous inference point (or after
 * INIT), once an RTT sample exists. Labels in the dataset are defined over the same intervals.
 *
 * Features (all scale free, in [-1, 1), see infer() for the exact scaling):
 *   0 q_fast        queueing delay of the fast RTT EWMA:  log2(rtt_fast / base RTT) / 8
 *   1 q_slow        queueing delay of the slow RTT EWMA:  log2(rtt_slow / base RTT) / 8
 *   2 rtt_trend     log2(rtt_fast / rtt_slow) / 2
 *   3 ecn_fast      per-ACK EWMA of the ECN echo (gain 1/8)
 *   4 ecn_alpha     per-interval EWMA of "ECN seen in this interval" (gain 1/64), DCQCN-alpha-like
 *   5 t_since_ecn   log2(cycles since the last ECN echo or CNP) / 32, 1 if there was none yet
 *   6 t_since_infer log2(cycles since the previous inference point) / 32
 *   7 rate          log2(current rate / line rate) / 16
 * log2 is Mitchell's approximation (leading one + linear mantissa), which is cheap in hardware.
 *
 * Interface of every feature set (used by modules, replay_main.hpp and the ns-3 adapter):
 *   N_FEATURES, INFER_INTERVAL, NAMES (not in synthesis), struct State,
 *   init(State&, ts), update(State&, ccEvent) -> inference point?, infer(State&, ts, rate_mbps, x[N_FEATURES])
 */

namespace cc_ml {
namespace general_v1 {

// ------------------------------------------------------------------------------------------------
// Parameters
// ------------------------------------------------------------------------------------------------

static const unsigned N_FEATURES = 8;
static const uint32_t INFER_INTERVAL = 4096;      // cycles between inference points (16.4 us at 250 MHz)
static const uint32_t MIN_RTT_WINDOW = 1u << 23;   // base-RTT window (33.6 ms at 250 MHz)
static const unsigned RTT_FAST_SHIFT = 2;          // RTT EWMA gains: 1/4 and 1/32 per RTT sample
static const unsigned RTT_SLOW_SHIFT = 5;
static const unsigned ECN_FAST_SHIFT = 3;          // ECN EWMA gain per ACK: 1/8
static const unsigned ECN_ALPHA_SHIFT = 6;         // ECN EWMA gain per inference interval: 1/64

#ifndef __SYNTHESIS__
static const char* const NAMES[N_FEATURES] = {
    "q_fast", "q_slow", "rtt_trend", "ecn_fast", "ecn_alpha", "t_since_ecn", "t_since_infer", "rate"
};
#endif

// ------------------------------------------------------------------------------------------------
// Per-QP state
// ------------------------------------------------------------------------------------------------

struct State {
    ap_uint<1>  rtt_seen;           // at least one valid RTT sample since INIT (no inference point before)
    ap_uint<32> rtt_fast;           // fast RTT EWMA, gain 1/4 per RTT sample (cycles)
    ap_uint<32> rtt_slow;           // slow RTT EWMA, gain 1/32 per RTT sample (cycles)
    ap_uint<32> min_cur;            // smallest RTT of the current base-RTT window (cycles)
    ap_uint<32> min_prev;           // smallest RTT of the previous window; base RTT = min(min_prev, min_cur)
    ap_uint<32> min_window_start;   // timestamp where the current window began (windows of MIN_RTT_WINDOW cycles)
    ap_uint<16> ecn_fast;           // per-ACK EWMA of the ECN echo, gain 1/8 (value / 65536)
    ap_uint<16> ecn_alpha;          // per-interval EWMA of ecn_in_interval, gain 1/64 (value / 65536)
    ap_uint<1>  ecn_in_interval;    // ECN echo or CNP since the last inference point
    ap_uint<1>  ecn_seen;           // ECN echo or CNP since INIT
    ap_uint<32> last_ecn_ts;        // timestamp of the last ECN echo or CNP (valid when ecn_seen)
    ap_uint<32> last_infer_ts;      // timestamp of the previous inference point (INIT at first)
    ap_uint<16> ack_count;          // ACKs since INIT, saturating at 65535 (counted only, not a feature)

    State()
        :rtt_seen(0), rtt_fast(0), rtt_slow(0), min_cur(0), min_prev(0), min_window_start(0), ecn_fast(0),
         ecn_alpha(0), ecn_in_interval(0), ecn_seen(0), last_ecn_ts(0), last_infer_ts(0), ack_count(0) {}
};

inline void ecn_mark(State& f, ap_uint<32> ts) {
    #pragma HLS INLINE
    f.ecn_in_interval = 1;
    f.ecn_seen = 1;
    f.last_ecn_ts = ts;
}

// ------------------------------------------------------------------------------------------------
// Preprocessor
// ------------------------------------------------------------------------------------------------

/** INIT: fresh state, the first interval starts now */
inline void init(State& f, ap_uint<32> ts) {
    #pragma HLS INLINE
    f = State();
    f.last_infer_ts = ts;
}

/**
 * Updates the feature state with one signal (every event type except INIT).
 * Returns true when the model should run after this event (an inference point); then call infer() with the same
 * timestamp.
 */
inline bool update(State& f, const ccEvent& ev) {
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
                f.rtt_fast = ewma32(f.rtt_fast, ev.rtt, RTT_FAST_SHIFT);
                f.rtt_slow = ewma32(f.rtt_slow, ev.rtt, RTT_SLOW_SHIFT);
                ap_uint<32> since_window = ev.ts - f.min_window_start;
                if (since_window >= MIN_RTT_WINDOW) {
                    // two-window minimum: forget windows older than the previous one
                    f.min_prev = f.min_cur;
                    f.min_cur = ev.rtt;
                    f.min_window_start = ev.ts;
                } else if (ev.rtt < f.min_cur) {
                    f.min_cur = ev.rtt;
                }
            }
        }
        f.ecn_fast = ewma16(f.ecn_fast, ev.ece == 1, ECN_FAST_SHIFT);
        if (ev.ece) {
            ecn_mark(f, ev.ts);
        }
        ap_uint<32> since_infer = ev.ts - f.last_infer_ts;
        return f.rtt_seen && since_infer >= INFER_INTERVAL;
    }
    case CC_EV_CNP:
        ecn_mark(f, ev.ts);
        return false;
    default:
        // NAK, TIMEOUT: not used
        return false;
    }
}

/**
 * At an inference point (ts = the event's timestamp): closes the interval and writes the feature vector.
 * rate_mbps is the QP's current rate (the module's own rate; in the dataset, the expert's rate).
 */
inline void infer(State& f, ap_uint<32> ts, ap_uint<32> rate_mbps, feature_t x[N_FEATURES]) {
    #pragma HLS INLINE
    // The interval's ECN goes into the alpha-like EWMA first, so the features include it
    f.ecn_alpha = ewma16(f.ecn_alpha, f.ecn_in_interval == 1, ECN_ALPHA_SHIFT);

    ap_uint<32> base = (f.min_prev < f.min_cur) ? f.min_prev : f.min_cur;
    ap_int<16> l_base = log2_mitchell(base);
    ap_int<16> l_fast = log2_mitchell(f.rtt_fast);
    ap_int<16> l_slow = log2_mitchell(f.rtt_slow);
    ap_int<16> l_rate = log2_mitchell(rate_mbps);
    ap_int<16> l_line = log2_mitchell(CC_LINE_RATE_MBPS);

    x[0] = scaled_log2(l_fast - l_base, 3);
    x[1] = scaled_log2(l_slow - l_base, 3);
    x[2] = scaled_log2(l_fast - l_slow, 1);
    x[3] = fraction(f.ecn_fast);
    x[4] = fraction(f.ecn_alpha);
    x[5] = f.ecn_seen ? scaled_log2(log2_mitchell(ts - f.last_ecn_ts), 5) : scaled_log2(32767, 0);
    x[6] = scaled_log2(log2_mitchell(ts - f.last_infer_ts), 5);
    x[7] = scaled_log2(l_rate - l_line, 4);

    f.ecn_in_interval = 0;
    f.last_infer_ts = ts;
}

} // namespace general_v1
} // namespace cc_ml
