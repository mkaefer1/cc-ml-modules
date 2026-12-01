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
 *   ccEvent -> features/ (per-QP feature state) -> model/ (network -> action) -> rate integrator (here) -> rate
 *
 * Source of truth: the cc-ml-modules repository (modules/ml_general). Coyote's hls/cc_ext/ml_general is a
 * deployed copy (tools/deploy.py), do not edit it there.
 *
 * This header holds everything except the streams, so the same code runs outside HLS (ns-3, dataset
 * replay): the state is an explicit struct passed by reference, never a static variable inside the logic.
 * The HLS top (cc_ext_ml_general.cpp) keeps one state per QP in a table.
 *
 * Scaffold: until features and model exist, the module behaves like EXT_IDENTITY (line rate after INIT,
 * never throttles), but every event already goes through the per-QP state.
 */

struct mlGeneralQpState {
    ap_uint<1>  valid;              // set by INIT
    ap_uint<32> rate_mbps;          // current rate, owned by the rate integrator
    mlGeneralFeatureState features;

    mlGeneralQpState()
        :valid(0), rate_mbps(0) {}
};

/**
 * Rate integrator: applies the model's action to the QP's rate, clamped to [CC_MIN_RATE_MBPS,
 * CC_LINE_RATE_MBPS]. Returns true when the rate changed.
 */
inline bool ml_general_apply(mlGeneralQpState& s, const mlGeneralAction& a) {
    #pragma HLS INLINE
    if (!a.change) {
        return false;
    }
    // TODO: s.rate_mbps = clamp(apply(a, s.rate_mbps))
    (void)s; // unused until actions are defined (simulators build with -Werror=unused-parameter)
    return false;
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
        s.rate_mbps = CC_LINE_RATE_MBPS;
        rate_mbps = s.rate_mbps;
        return true;
    }
    if (!s.valid) {
        return false; // signal for a QP without INIT
    }
    if (ml_general_features_update(s.features, ev)
        && ml_general_apply(s, ml_general_model(s.features, s.rate_mbps))) {
        rate_mbps = s.rate_mbps;
        return true;
    }
    return false;
}
