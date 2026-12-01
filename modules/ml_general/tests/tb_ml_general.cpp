// Software testbench of the module, compiled with g++ by tools/check_hls.py (no Vitis HLS needed)
#include <cassert>
#include <cstdio>

#include "cc_ext_ml_general.cpp"

int main() {
    hls::stream<ccEvent> init, ev;
    hls::stream<ccExtRateUpd> rate;
    const ap_uint<16> qpn = 3;

    // A signal for a QP without INIT is ignored
    ccEvent ack(CC_EV_ACK, qpn);
    ev.write(ack);
    cc_ext_ml_general_top(init, ev, rate);
    assert(rate.empty());

    // INIT: one rate update at line rate, tagged with the module's ID
    init.write(ccEvent(CC_EV_INIT, qpn));
    cc_ext_ml_general_top(init, ev, rate);
    assert(!rate.empty());
    ccExtRateUpd upd = rate.read();
    assert(upd.module_id == CC_MOD_ID_EXT_ML_GENERAL);
    assert(upd.qpn == qpn);
    assert(upd.rate_mbps == CC_LINE_RATE_MBPS);

    // ACKs: no model yet, so no rate change
    for (int i = 0; i < 20; i++) {
        ack.ts = i * 100;
        ev.write(ack);
        cc_ext_ml_general_top(init, ev, rate);
    }
    assert(rate.empty());

    printf("tb_ml_general: ok\n");
    return 0;
}
