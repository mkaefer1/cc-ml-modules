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
 * Dataset replay of a feature set: runs the feature set (the same code as on the FPGA) over the events of one ns-3
 * run and writes the feature vector at every inference point. Compiled with g++ by `ccml dataset`, which generates
 *
 *   #include "cc_ml/features/<set>.hpp"
 *   #define CC_ML_FEATURES cc_ml::<set>
 *   #include "cc_ml/replay_main.hpp"
 *
 * and computes the labels in Python (cc_ml/dataset/build.py).
 *
 *   replay <events.bin> <points.bin>
 *   replay --info                      feature names, count and inference interval (JSON)
 *
 * events.bin: the run's sender-side rows in time order (DATA_TX, ACK, NACK), struct ReplayEvent.
 * points.bin: one struct ReplayPoint per inference point.
 *
 * Teacher forcing: the rate passed to the feature set is the expert's (DCQCN's) current rate, i.e. the latest
 * rate_bps logged for the flow, not a rate a model chose.
 */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

#ifndef CC_ML_FEATURES
#error "define CC_ML_FEATURES as the feature set's namespace, e.g. cc_ml::general_v1"
#endif

namespace replay {

namespace fs = CC_ML_FEATURES;

enum Kind : int32_t { KIND_DATA_TX = 0, KIND_ACK = 1, KIND_NACK = 2 };

struct Event {              // must match EVENT_DTYPE in cc_ml/dataset/replay.py
    int64_t  time_ns;
    uint64_t flow;
    int32_t  kind;
    int32_t  ece;
    int64_t  rtt_ns;
    int64_t  rate_bps;
};
static_assert(sizeof(Event) == 40, "Event layout");

struct Point {              // must match point_dtype() in cc_ml/dataset/replay.py
    uint64_t flow;
    int64_t  time_ns;
    int64_t  rate_bps;      // expert's rate at this inference point
    int16_t  x[fs::N_FEATURES];  // features, value * 2^15
};
static_assert(sizeof(Point) == 24 + ((2 * fs::N_FEATURES + 7) / 8) * 8, "Point layout");

struct FlowState {
    fs::State f;
    int64_t rate_bps = 0;
};

inline ap_uint<32> to_cycles(int64_t ns) {
    // Coyote's nclk; wraps at 2^32 like the hardware cycle counter
    return ap_uint<32>(uint64_t(double(ns) / CLOCK_PERIOD_NS));
}

inline void print_info() {
    printf("{\"n_features\": %u, \"inference_interval_cycles\": %u, \"point_bytes\": %zu, \"features\": [",
           fs::N_FEATURES, unsigned(fs::INFER_INTERVAL), sizeof(Point));
    for (unsigned k = 0; k < fs::N_FEATURES; k++) {
        printf("%s\"%s\"", k ? ", " : "", fs::NAMES[k]);
    }
    printf("]}\n");
}

} // namespace replay

int main(int argc, char* argv[]) {
    using namespace replay;
    if (argc == 2 && strcmp(argv[1], "--info") == 0) {
        print_info();
        return 0;
    }
    if (argc != 3) {
        fprintf(stderr, "usage: %s <events.bin> <points.bin> | --info\n", argv[0]);
        return 2;
    }
    FILE* in = fopen(argv[1], "rb");
    FILE* out = fopen(argv[2], "wb");
    if (!in || !out) {
        fprintf(stderr, "cannot open %s or %s\n", argv[1], argv[2]);
        return 1;
    }

    std::unordered_map<uint64_t, FlowState> flows;
    std::vector<Event> buf(1 << 16);
    size_t n;
    uint64_t events = 0, points = 0;
    while ((n = fread(buf.data(), sizeof(Event), buf.size(), in)) > 0) {
        for (size_t i = 0; i < n; i++) {
            const Event& e = buf[i];
            events++;
            auto it = flows.find(e.flow);
            if (it == flows.end()) {
                // INIT at the flow's first row
                it = flows.emplace(e.flow, FlowState()).first;
                fs::init(it->second.f, to_cycles(e.time_ns));
            }
            FlowState& st = it->second;
            if (e.rate_bps > 0) {
                st.rate_bps = e.rate_bps;   // every row carries the flow's current rate
            }
            if (e.kind == KIND_DATA_TX) {
                continue;
            }

            ccEvent ev(e.kind == KIND_NACK ? CC_EV_NAK : CC_EV_ACK, 0);
            ev.ts = to_cycles(e.time_ns);
            ev.n_acked = 1;
            ev.ece = e.ece != 0;
            // ns-3 reports the absolute time as RTT when it did not record the packet's send time
            bool rtt_ok = e.rtt_ns > 0 && e.rtt_ns < e.time_ns;
            ev.rtt_valid = rtt_ok;
            ev.rtt = rtt_ok ? to_cycles(e.rtt_ns) : ap_uint<32>(0);

            if (fs::update(st.f, ev)) {
                cc_ml::feature_t x[fs::N_FEATURES];
                uint64_t mbps = uint64_t(st.rate_bps / 1000000);
                fs::infer(st.f, ev.ts, ap_uint<32>(mbps), x);
                Point p;
                memset(&p, 0, sizeof(p));
                p.flow = e.flow;
                p.time_ns = e.time_ns;
                p.rate_bps = st.rate_bps;
                for (unsigned k = 0; k < fs::N_FEATURES; k++) {
                    p.x[k] = int16_t(x[k].range(15, 0).to_int());
                }
                fwrite(&p, sizeof(p), 1, out);
                points++;
            }
        }
    }
    fclose(in);
    fclose(out);
    fprintf(stderr, "replay: %llu events, %zu flows, %llu inference points\n",
            (unsigned long long)events, flows.size(), (unsigned long long)points);
    return 0;
}
