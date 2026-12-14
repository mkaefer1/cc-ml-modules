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

// Coyote's CC interface (ccEvent, module IDs, CC_LINE_RATE_MBPS, ...). Include path: <Coyote>/hw/services/network/hls
#include "ib_transport_protocol/cc/cc_types.hpp"
#include "ap_fixed.h"

/**
 * Formats every cc-ml-modules module shares (Python side: cc_ml/contract.py).
 *
 * Shared code in include/cc_ml/ is copied into every deployed module (ccml deploy), so a deployed module never
 * changes when this folder changes. Rules for the shared code:
 *   - plain C++ with ap_int/ap_fixed, integer arithmetic, state only in explicit structs (no static variables),
 *     so the same code runs in HLS, ns-3 and the dataset replay;
 *   - a feature set (features/) never changes its results once a model was trained on it: a change in behavior
 *     is a new feature set (general_v2, ...), because trained models and datasets depend on it bit for bit.
 */

namespace cc_ml {

// Model input: [-1, 1) with 15 fraction bits
typedef ap_fixed<16, 1> feature_t;

// Model output y = log2(rate factor): [-2, 2) with 10 fraction bits (smallest step 2^(1/1024) = +0.07 %)
typedef ap_fixed<12, 2> log2_factor_t;

} // namespace cc_ml
