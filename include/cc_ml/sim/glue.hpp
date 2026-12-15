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
 * Glue between a module's C++ and the simulator interface (api.hpp). Included only by the translation unit that
 * `ccml sim` generates per module (cc_ml/coyote/templates/sim_module.cpp.in), which defines the module's traits:
 *
 *   struct Traits {
 *       typedef <module>::QpState QpState;                    // with the member rate (cc_ml::rate_t)
 *       static const unsigned N = <module>::N_FEATURES;
 *       template <class M> static bool step(QpState&, const ccEvent&, ap_uint<32>& rate_mbps, M& model);
 *       static cc_ml::log2_factor_t network(const cc_ml::feature_t x[N]);
 *   };
 *
 * Event conversion is the same as in the dataset replay (replay_main.hpp): times in FPGA cycles
 * (time / CLOCK_PERIOD_NS, wrapping at 32 bits like the hardware's cycle counter).
 */

#include "api.hpp"
#include "../types.hpp"
#include "../rate_integrator.hpp"

namespace cc_ml_sim {

inline ap_uint<32> to_cycles(uint64_t ns) {
    return ap_uint<32>(uint64_t(double(ns) / CLOCK_PERIOD_NS));
}

inline ccEvent to_cc_event(const Event& e) {
    ccEvent ev(static_cast<ccEventType>(e.type), ap_uint<16>(e.qpn & 0xffff));
    ev.ts = to_cycles(e.time_ns);
    ev.psn = e.psn & 0xffffff;
    ev.n_acked = e.n_acked > 0xffff ? 0xffff : e.n_acked;
    ev.ece = e.ece;
    ev.rtt_valid = e.rtt_valid;
    ev.rtt = e.rtt_valid ? to_cycles(e.rtt_ns) : ap_uint<32>(0);
    ev.aux = e.aux & 0xff;
    return ev;
}

/** y from a policy (double) as the model output type: clamped first, so it never wraps */
inline cc_ml::log2_factor_t to_log2_factor(double y, double y_min, double y_max) {
    if (!(y >= y_min)) y = y_min;          // also NaN
    if (y > y_max) y = y_max;
    return cc_ml::log2_factor_t(y);
}

template <class T>
class GlueModule;

template <class T>
class GlueQp : public Qp {
public:
    GlueQp(const ModuleInfo& info, Policy* policy) : info_(info), policy_(policy) {}

    bool step(const Event& e, uint32_t& rate_mbps) override {
        ccEvent ev = to_cc_event(e);
        ap_uint<32> r = 0;
        bool update;
        if (policy_) {
            PolicyModel m{policy_, uint32_t(cc_ml::rate_mbps(s_.rate)), info_.action_min, info_.action_max};
            update = T::step(s_, ev, r, m);
        } else {
            update = T::step(s_, ev, r);
        }
        if (update) {
            rate_mbps = r.to_uint();
        }
        return update;
    }

    void set_rate_mbps(uint32_t rate_mbps) override {
        s_.rate = cc_ml::rate_from_mbps(rate_mbps);
    }

    uint32_t rate_mbps() const override {
        return cc_ml::rate_mbps(s_.rate).to_uint();
    }

private:
    struct PolicyModel {
        Policy* policy;
        uint32_t rate_mbps;
        double y_min, y_max;
        cc_ml::log2_factor_t operator()(const cc_ml::feature_t x[T::N]) {
            double xd[T::N];
            for (unsigned k = 0; k < T::N; k++) {
                xd[k] = x[k].to_double();
            }
            return to_log2_factor(policy->act(xd, rate_mbps), y_min, y_max);
        }
    };

    const ModuleInfo& info_;
    Policy* policy_;
    typename T::QpState s_;
};

template <class T>
class GlueModule : public Module {
public:
    explicit GlueModule(const ModuleInfo& info) : info_(info) {}

    const ModuleInfo& info() const override {
        return info_;
    }

    double network(const double* x) const override {
        cc_ml::feature_t xf[T::N];
        for (unsigned k = 0; k < T::N; k++) {
            xf[k] = x[k];
        }
        return T::network(xf).to_double();
    }

    std::unique_ptr<Qp> new_qp(Policy* policy) const override {
        return std::unique_ptr<Qp>(new GlueQp<T>(info_, policy));
    }

private:
    const ModuleInfo& info_;
};

} // namespace cc_ml_sim
