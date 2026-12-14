// Software testbench of rl_general, compiled with g++ by `ccml check-hls` (no Vitis HLS needed). The shared headers
// have their own testbench (include/cc_ml/tests/tb_cc_ml.cpp), run before this one
#include <cassert>
#include <cmath>
#include <cstdio>

#include "cc_ext_rl_general.cpp"     // the HLS top, generated from module.toml

static ccEvent ack_event(ap_uint<16> qpn, uint32_t ts, uint32_t rtt, bool ece) {
    ccEvent ev(CC_EV_ACK, qpn);
    ev.ts = ts;
    ev.rtt = rtt;
    ev.rtt_valid = 1;
    ev.n_acked = 1;
    ev.ece = ece;
    return ev;
}

// HLS top: INIT, unknown QPs, no rate change while the model returns y = 0
static void test_top() {
    hls::stream<ccEvent> init, ev;
    hls::stream<ccExtRateUpd> rate;
    const ap_uint<16> qpn = 3;

    ev.write(ack_event(qpn, 0, 1000, false));       // QP without INIT: ignored
    cc_ext_rl_general_top(init, ev, rate);
    assert(rate.empty());

    init.write(ccEvent(CC_EV_INIT, qpn));            // INIT: line rate, tagged with the module's ID
    cc_ext_rl_general_top(init, ev, rate);
    assert(!rate.empty());
    ccExtRateUpd upd = rate.read();
    assert(upd.module_id == CC_MOD_ID_EXT_RL_GENERAL);
    assert(upd.qpn == qpn);
    assert(upd.rate_mbps == CC_LINE_RATE_MBPS);

    for (uint32_t i = 1; i <= 2000; i++) {           // many inference points
        ev.write(ack_event(qpn, i * 84, 1000, false));
        cc_ext_rl_general_top(init, ev, rate);
    }
#if RL_GENERAL_HAS_NETWORK
    while (!rate.empty()) {                          // a network may change the rate: updates must be well formed
        upd = rate.read();
        assert(upd.module_id == CC_MOD_ID_EXT_RL_GENERAL && upd.qpn == qpn);
        assert(upd.rate_mbps >= CC_MIN_RATE_MBPS && upd.rate_mbps <= CC_LINE_RATE_MBPS);
    }
#else
    assert(rate.empty());                            // without a network the model keeps the rate
#endif
}

// Module configuration from module.toml
static void test_config() {
    assert(rl_general::config::MODULE_ID == CC_MOD_ID_EXT_RL_GENERAL);
    assert(rl_general::config::ACTION_MIN == -1.0 && rl_general::config::ACTION_MAX == 0.25);
}

int main() {
    test_top();
    test_config();
    printf("tb_rl_general: ok (%s)\n", rl_general::HAS_NETWORK ? "with network" : "without network");
    return 0;
}
