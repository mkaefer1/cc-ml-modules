// Software testbench of the module, compiled with g++ by tools/check_hls.py (no Vitis HLS needed)
#include <cassert>
#include <cmath>
#include <cstdio>

#include "cc_ext_ml_general.cpp"

static double fval(const mlGeneralFeature_t& x) { return x.to_double(); }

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
    cc_ext_ml_general_top(init, ev, rate);
    assert(rate.empty());

    init.write(ccEvent(CC_EV_INIT, qpn));            // INIT: line rate, tagged with the module's ID
    cc_ext_ml_general_top(init, ev, rate);
    assert(!rate.empty());
    ccExtRateUpd upd = rate.read();
    assert(upd.module_id == CC_MOD_ID_EXT_ML_GENERAL);
    assert(upd.qpn == qpn);
    assert(upd.rate_mbps == CC_LINE_RATE_MBPS);

    for (uint32_t i = 1; i <= 2000; i++) {           // many inference points
        ev.write(ack_event(qpn, i * 84, 1000, false));
        cc_ext_ml_general_top(init, ev, rate);
    }
#if ML_GENERAL_HAS_NETWORK
    while (!rate.empty()) {                          // a network may change the rate: updates must be well formed
        upd = rate.read();
        assert(upd.module_id == CC_MOD_ID_EXT_ML_GENERAL && upd.qpn == qpn);
        assert(upd.rate_mbps >= CC_MIN_RATE_MBPS && upd.rate_mbps <= CC_LINE_RATE_MBPS);
    }
#else
    assert(rate.empty());                            // without a network the model keeps the rate
#endif
}

// Mitchell log2: within 0.09 of the exact value
static void test_log2() {
    const uint32_t xs[] = {1, 2, 3, 5, 1000, 4096, 4116, 12345, 100000, 0xFFFFFFFFu};
    for (uint32_t x : xs) {
        double approx = ml_general_log2(x).to_uint() / 256.0;
        assert(std::fabs(approx - std::log2(double(x))) < 0.09);
    }
    assert(ml_general_log2(4096).to_uint() == 12 * 256);
}

// Inference points and feature values
static void test_features() {
    mlGeneralFeatureState f;
    ml_general_features_init(f, 0);
    mlGeneralFeature_t x[ML_GENERAL_N_FEATURES];

    // Line rate, constant RTT of 1000 cycles, an ACK every 84 cycles (4 KB at 100 Gb/s), no ECN
    unsigned points = 0;
    uint32_t ts = 0, last_point = 0;
    for (int i = 0; i < 1200; i++) {
        ts += 84;
        if (ml_general_features_update(f, ack_event(0, ts, 1000, false))) {
            assert(ts - last_point >= ML_GENERAL_INFER_INTERVAL);       // never earlier than the interval
            assert(ts - last_point < ML_GENERAL_INFER_INTERVAL + 84);   // the first ACK after it
            last_point = ts;
            points++;
            ml_general_features_infer(f, ts, CC_LINE_RATE_MBPS, x);
        }
    }
    assert(points == 1200 * 84 / 4116);             // 4116 = first multiple of 84 >= 4096
    for (unsigned k = 0; k < ML_GENERAL_N_FEATURES; k++) assert(fval(x[k]) >= -1.0 && fval(x[k]) < 1.0);
    assert(fval(x[0]) == 0.0 && fval(x[1]) == 0.0 && fval(x[2]) == 0.0);   // RTT = base RTT
    assert(fval(x[3]) == 0.0 && fval(x[4]) == 0.0);                       // no ECN
    assert(fval(x[5]) > 0.99);                                            // no ECN yet
    assert(std::fabs(fval(x[6]) - std::log2(4116.0) / 32) < 0.01);       // time since the last point
    assert(fval(x[7]) == 0.0);                                            // at line rate

    // Congestion: RTT doubles, every ACK carries an ECN echo, the rate is at 1/4 of line rate
    for (int i = 0; i < 400; i++) {
        ts += 84;
        if (ml_general_features_update(f, ack_event(0, ts, 2000, true))) {
            ml_general_features_infer(f, ts, CC_LINE_RATE_MBPS / 4, x);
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

// Rate integrator
static void test_integrator() {
    mlGeneralQpState s;
    ap_uint<32> mbps;
    ccEvent init(CC_EV_INIT, 0);
    ml_general_step(s, init, mbps);
    assert(mbps == CC_LINE_RATE_MBPS);

    mlGeneralAction a;
    a.log2_factor = -1;                                  // halve
    assert(ml_general_apply(s, a));
    assert(ml_general_rate_mbps(s.rate) == CC_LINE_RATE_MBPS / 2);

    a.log2_factor = 0.25;                                // +19 %
    ml_general_apply(s, a);
    assert(std::fabs(ml_general_rate_mbps(s.rate).to_double() - 50000 * std::pow(2.0, 0.25)) <= 2.0);

    a.log2_factor = -1.75;                               // clamped to -1
    ml_general_apply(s, a);
    assert(std::fabs(ml_general_rate_mbps(s.rate).to_double() - 50000 * std::pow(2.0, 0.25) / 2) <= 2.0);

    for (int i = 0; i < 40; i++) {                       // never below the floor
        a.log2_factor = -1;
        ml_general_apply(s, a);
    }
    assert(ml_general_rate_mbps(s.rate) == CC_MIN_RATE_MBPS);

    a.log2_factor = mlGeneralLog2Factor_t(1.0 / 1024);   // smallest step adds up at the floor: 1024 x -> 2x
    for (int i = 0; i < 1024; i++) ml_general_apply(s, a);
    assert(std::fabs(ml_general_rate_mbps(s.rate).to_double() - 2.0 * CC_MIN_RATE_MBPS) <= 1.0);

    for (int i = 0; i < 200; i++) {                      // never above line rate
        a.log2_factor = 0.25;
        ml_general_apply(s, a);
    }
    assert(ml_general_rate_mbps(s.rate) == CC_LINE_RATE_MBPS);
}

int main() {
    test_top();
    test_log2();
    test_features();
    test_integrator();
    printf("tb_ml_general: ok (%s)\n", ML_GENERAL_HAS_NETWORK ? "with network" : "without network");
    return 0;
}
