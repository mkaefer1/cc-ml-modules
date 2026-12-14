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
// Testbench of the shared headers (include/cc_ml/), compiled with g++ and run by `ccml check-hls` before every
// module's own testbench
#include <cassert>
#include <cmath>
#include <cstdio>

#include "cc_ml/features/general_v1.hpp"
#include "cc_ml/rate_integrator.hpp"

namespace feat = cc_ml::general_v1;

static double fval(const cc_ml::feature_t& x) { return x.to_double(); }

static ccEvent ack_event(ap_uint<16> qpn, uint32_t ts, uint32_t rtt, bool ece) {
    ccEvent ev(CC_EV_ACK, qpn);
    ev.ts = ts;
    ev.rtt = rtt;
    ev.rtt_valid = 1;
    ev.n_acked = 1;
    ev.ece = ece;
    return ev;
}

// Mitchell log2: within 0.09 of the exact value
static void test_log2() {
    const uint32_t xs[] = {1, 2, 3, 5, 1000, 4096, 4116, 12345, 100000, 0xFFFFFFFFu};
    for (uint32_t x : xs) {
        double approx = cc_ml::log2_mitchell(x).to_uint() / 256.0;
        assert(std::fabs(approx - std::log2(double(x))) < 0.09);
    }
    assert(cc_ml::log2_mitchell(4096).to_uint() == 12 * 256);
}

// Inference points and feature values
static void test_general_v1() {
    feat::State f;
    feat::init(f, 0);
    cc_ml::feature_t x[feat::N_FEATURES];

    // Line rate, constant RTT of 1000 cycles, an ACK every 84 cycles (4 KB at 100 Gb/s), no ECN
    unsigned points = 0;
    uint32_t ts = 0, last_point = 0;
    for (int i = 0; i < 1200; i++) {
        ts += 84;
        if (feat::update(f, ack_event(0, ts, 1000, false))) {
            assert(ts - last_point >= feat::INFER_INTERVAL);       // never earlier than the interval
            assert(ts - last_point < feat::INFER_INTERVAL + 84);   // the first ACK after it
            last_point = ts;
            points++;
            feat::infer(f, ts, CC_LINE_RATE_MBPS, x);
        }
    }
    assert(points == 1200 * 84 / 4116);             // 4116 = first multiple of 84 >= 4096
    for (unsigned k = 0; k < feat::N_FEATURES; k++) assert(fval(x[k]) >= -1.0 && fval(x[k]) < 1.0);
    assert(fval(x[0]) == 0.0 && fval(x[1]) == 0.0 && fval(x[2]) == 0.0);   // RTT = base RTT
    assert(fval(x[3]) == 0.0 && fval(x[4]) == 0.0);                       // no ECN
    assert(fval(x[5]) > 0.99);                                            // no ECN yet
    assert(std::fabs(fval(x[6]) - std::log2(4116.0) / 32) < 0.01);       // time since the last point
    assert(fval(x[7]) == 0.0);                                            // at line rate

    // Congestion: RTT doubles, every ACK carries an ECN echo, the rate is at 1/4 of line rate
    for (int i = 0; i < 400; i++) {
        ts += 84;
        if (feat::update(f, ack_event(0, ts, 2000, true))) {
            feat::infer(f, ts, CC_LINE_RATE_MBPS / 4, x);
        }
    }
    assert(fval(x[0]) > 0.11 && fval(x[0]) < 0.14);     // log2(2) / 8 = 0.125 (Mitchell: exact at powers of 2)
    assert(fval(x[1]) > 0.0 && fval(x[1]) < fval(x[0])); // the slow EWMA lags behind
    assert(fval(x[2]) > 0.0);                            // RTT rising
    assert(fval(x[3]) > 0.9);                            // almost every ACK marked
    assert(fval(x[4]) > 0.05 && fval(x[4]) < 0.2);       // alpha-like: 8 marked intervals at gain 1/64
    assert(fval(x[5]) < 0.01);                           // marked just now: log2(0) = 0
    assert(std::fabs(fval(x[7]) + 2.0 / 16) < 0.01);     // log2(1/4) / 16
}

// Rate integrator (with ml_general's action range)
static void test_integrator() {
    const double y_min = -1.0, y_max = 0.25;
    cc_ml::rate_t rate = cc_ml::rate_from_mbps(CC_LINE_RATE_MBPS);

    assert(cc_ml::apply_log2_factor(rate, -1, y_min, y_max));          // halve
    assert(cc_ml::rate_mbps(rate) == CC_LINE_RATE_MBPS / 2);
    assert(!cc_ml::apply_log2_factor(rate, 0, y_min, y_max));          // keep

    cc_ml::apply_log2_factor(rate, 0.25, y_min, y_max);                // +19 %
    assert(std::fabs(cc_ml::rate_mbps(rate).to_double() - 50000 * std::pow(2.0, 0.25)) <= 2.0);

    cc_ml::apply_log2_factor(rate, -1.75, y_min, y_max);               // clamped to -1
    assert(std::fabs(cc_ml::rate_mbps(rate).to_double() - 50000 * std::pow(2.0, 0.25) / 2) <= 2.0);

    for (int i = 0; i < 40; i++) cc_ml::apply_log2_factor(rate, -1, y_min, y_max);   // never below the floor
    assert(cc_ml::rate_mbps(rate) == CC_MIN_RATE_MBPS);

    cc_ml::log2_factor_t step = 1.0 / 1024;                            // smallest step adds up at the floor
    for (int i = 0; i < 1024; i++) cc_ml::apply_log2_factor(rate, step, y_min, y_max);
    assert(std::fabs(cc_ml::rate_mbps(rate).to_double() - 2.0 * CC_MIN_RATE_MBPS) <= 1.0);

    for (int i = 0; i < 200; i++) cc_ml::apply_log2_factor(rate, 0.25, y_min, y_max);  // never above line rate
    assert(cc_ml::rate_mbps(rate) == CC_LINE_RATE_MBPS);
}

int main() {
    test_log2();
    test_general_v1();
    test_integrator();
    printf("tb_cc_ml: ok\n");
    return 0;
}
