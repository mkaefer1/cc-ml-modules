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

/**
 * Feature preprocessor of EXT_ML_GENERAL: turns the stream of ccEvents of one QP into the model's inputs.
 *
 * It keeps a per-QP state (windows, EWMAs, base-RTT tracker, counters), updates it on every event and decides
 * when the model runs (inference points). See cc-ml-modules wiki/model-design.md.
 *
 * The same code runs in the HLS module, in ns-3 and when building the training dataset, so the model sees
 * bit-identical features everywhere. Plain C++ with ap_int/ap_fixed, state only in the explicit struct.
 *
 * Scaffold: only ACK counting and the last ACK timestamp so far.
 */

struct mlGeneralFeatureState {
    ap_uint<32> last_ack_ts;    // ts of the last ACK (for ACK spacing)
    ap_uint<16> ack_count;      // ACKs since INIT, saturating (window warm-up)
    // TODO: min-RTT tracker, RTT EWMAs, ECN state

    mlGeneralFeatureState()
        :last_ack_ts(0), ack_count(0) {}
};

/**
 * Updates the feature state with one signal (every event type except INIT, which resets the state).
 * Returns true when the model should run after this event (an inference point).
 */
inline bool ml_general_features_update(mlGeneralFeatureState& f, const ccEvent& ev) {
    #pragma HLS INLINE
    switch (unsigned(ev.type)) {
    case CC_EV_ACK:
        if (f.ack_count != ap_uint<16>(0xFFFF)) {
            f.ack_count++;
        }
        f.last_ack_ts = ev.ts;
        // TODO: RTT (only if ev.rtt_valid), ECN echo (ev.ece)
        return false; // TODO: inference point, e.g. every ACK once the window is warm
    default:
        // CNP, NAK, TIMEOUT: TODO
        return false;
    }
}

// TODO: ml_general_features_vector(f, rate_mbps, x[]): the model input vector (scaled into the input format)
