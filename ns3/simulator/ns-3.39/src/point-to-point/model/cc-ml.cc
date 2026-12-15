/*
 * CC mode 12: congestion control by a cc-ml-modules module. See cc-ml.h.
 */
#include "cc-ml.h"

#include "ns3/fatal-error.h"
#include "ns3/simulator.h"

#ifdef CC_ML_ENABLED

#include "cc_ml/sim/api.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace ns3 {

namespace {

// ---------------------------------------------------------------------------------------------------------------
// Policy network for training, written by `ccml rl` / `ccml rl-qat` (cc_ml/rl/policy.py)
//
//   ccml_mlp <1|2>
//   log_std <value>                         standard deviation of the sampled action: exp(log_std)
//   input_quant <scale> <min> <max>         version 2 only (scale 0: none)
//   layers <L>
//   <in> <out> <relu|tanh|linear>           version 1, or
//   <in> <out> <act> <scale> <min> <max>    version 2: output quantizer of the layer (after the activation)
//   then out*in weights (row-major, [out][in]) and out biases, per layer
//
// Version 1 is a float MLP (PPO), version 2 the module's quantized actor (quantization-aware fine-tuning): a
// quantizer maps v to clamp(round_half_even(v / scale), min, max) * scale, which is Brevitas' arithmetic on
// power-of-two grids (exact in double), and so the network that ccml convert turns into firmware.
// ---------------------------------------------------------------------------------------------------------------
struct Quant {
    double scale = 0;                 // 0: no quantization
    double lo = 0, hi = 0;
    double operator()(double v) const {
        if (scale <= 0) return v;
        double i = std::nearbyint(v / scale);   // default rounding mode: to nearest, ties to even
        return std::min(std::max(i, lo), hi) * scale;
    }
};

struct Mlp {
    struct Layer {
        unsigned in = 0, out = 0;
        std::string act;
        Quant q;
        std::vector<double> w, b;
    };
    std::vector<Layer> layers;
    double log_std = -3.0;
    Quant input_q;

    void Load(const std::string& path) {
        std::ifstream f(path);
        std::string tag;
        int version = 0;
        if (!(f >> tag >> version) || tag != "ccml_mlp" || (version != 1 && version != 2)) {
            NS_FATAL_ERROR("cc-ml: " << path << " is not a ccml_mlp file (version 1 or 2)");
        }
        unsigned n = 0;
        f >> tag >> log_std;
        if (version == 2) {
            f >> tag >> input_q.scale >> input_q.lo >> input_q.hi;
        }
        f >> tag >> n;
        layers.resize(n);
        for (Layer& l : layers) {
            f >> l.in >> l.out >> l.act;
            if (version == 2) {
                f >> l.q.scale >> l.q.lo >> l.q.hi;
            }
            l.w.resize(size_t(l.in) * l.out);
            l.b.resize(l.out);
            for (double& v : l.w) f >> v;
            for (double& v : l.b) f >> v;
        }
        if (!f || layers.empty() || layers.back().out != 1) {
            NS_FATAL_ERROR("cc-ml: cannot read the MLP in " << path);
        }
    }

    double Forward(const double* x, unsigned n) const {
        if (layers.front().in != n) {
            NS_FATAL_ERROR("cc-ml: MLP has " << layers.front().in << " inputs, the module " << n << " features");
        }
        std::vector<double> a(x, x + n), z;
        for (double& v : a) v = input_q(v);
        for (const Layer& l : layers) {
            z.assign(l.out, 0.0);
            for (unsigned o = 0; o < l.out; o++) {
                double s = l.b[o];
                const double* w = &l.w[size_t(o) * l.in];
                for (unsigned i = 0; i < l.in; i++) s += w[i] * a[i];
                if (l.act == "relu") s = s > 0 ? s : 0;
                else if (l.act == "tanh") s = std::tanh(s);
                z[o] = l.q(s);
            }
            a.swap(z);
        }
        return a[0];
    }
};

// ---------------------------------------------------------------------------------------------------------------
// Decision log: one record per decision of a QP, plus a last record when the QP finishes or the simulation ends.
// A record carries the decision (features, mean, action, rate) and the statistics of the interval that ENDED with
// it (since the QP's previous record): the reward of a decision is in the QP's next record.
// ---------------------------------------------------------------------------------------------------------------
enum RecordKind : uint32_t { REC_DECISION = 1, REC_QP_DONE = 2, REC_SIM_END = 3 };

struct Stats {
    uint64_t acked_bytes = 0;
    uint32_t n_ack = 0, n_ecn = 0, n_nak = 0, n_rtt = 0, n_cnp = 0;
    double rtt_sum_ns = 0;
    uint64_t rtt_min_ns = 0, rtt_max_ns = 0;
};

#pragma pack(push, 1)
struct RecordHead {
    uint64_t key, flow;
    int64_t time_ns, dt_ns;           // time of the record, length of the interval it closes
    uint32_t kind, rate_mbps;         // rate_mbps: the QP's rate during the closed interval (= before the decision)
    float mu, y;                      // policy mean and the action taken (before the module's clamp)
    uint64_t acked_bytes;
    uint32_t n_ack, n_ecn, n_nak, n_rtt, n_cnp, pad;
    double rtt_sum_ns;
    uint64_t rtt_min_ns, rtt_max_ns;
    // followed by float x[n_features], then zero padding to a multiple of 8 bytes
};
#pragma pack(pop)
static_assert(sizeof(RecordHead) == 104, "RecordHead layout (cc_ml/rl/transitions.py)");

struct Runtime;

struct QpData;

class TrainingPolicy : public cc_ml_sim::Policy {
public:
    TrainingPolicy(Runtime* rt, QpData* q) : rt_(rt), q_(q) {}
    double act(const double* x, uint32_t rate_mbps) override;

private:
    Runtime* rt_;
    QpData* q_;
};

struct QpData {
    uint64_t key = 0, flow = 0;
    uint64_t now_ns = 0;              // time of the signal being processed
    uint64_t last_ns = 0;             // time of the previous record (or INIT)
    Stats stats;                      // since the previous record
    std::unique_ptr<TrainingPolicy> policy;
    std::unique_ptr<cc_ml_sim::Qp> qp;
};

struct Runtime {
    CcMlConfig cfg;
    const cc_ml_sim::Module* module = nullptr;
    unsigned n = 0;
    std::unique_ptr<Mlp> mlp;
    std::mt19937_64 rng;
    std::normal_distribution<double> n01{0.0, 1.0};
    FILE* log = nullptr;
    size_t record_bytes = 0;
    std::vector<char> buf;
    std::unordered_map<uint64_t, std::unique_ptr<QpData>> qps;

    bool NeedsPolicy() const {
        return mlp || log || cfg.sample;
    }

    void Write(const QpData& q, uint32_t kind, uint32_t rate_mbps, double mu, double y, const double* x) {
        if (!log) return;
        RecordHead h;
        std::memset(&h, 0, sizeof(h));
        h.key = q.key;
        h.flow = q.flow;
        h.time_ns = int64_t(q.now_ns);
        h.dt_ns = int64_t(q.now_ns - q.last_ns);
        h.kind = kind;
        h.rate_mbps = rate_mbps;
        h.mu = float(mu);
        h.y = float(y);
        h.acked_bytes = q.stats.acked_bytes;
        h.n_ack = q.stats.n_ack;
        h.n_ecn = q.stats.n_ecn;
        h.n_nak = q.stats.n_nak;
        h.n_rtt = q.stats.n_rtt;
        h.n_cnp = q.stats.n_cnp;
        h.rtt_sum_ns = q.stats.rtt_sum_ns;
        h.rtt_min_ns = q.stats.rtt_min_ns;
        h.rtt_max_ns = q.stats.rtt_max_ns;
        std::fill(buf.begin(), buf.end(), 0);
        std::memcpy(buf.data(), &h, sizeof(h));
        float* xf = reinterpret_cast<float*>(buf.data() + sizeof(h));
        for (unsigned k = 0; k < n; k++) xf[k] = x ? float(x[k]) : 0.0f;
        std::fwrite(buf.data(), 1, record_bytes, log);
    }

    void CloseQp(QpData& q, uint32_t kind) {
        Write(q, kind, q.qp->rate_mbps(), 0.0, 0.0, nullptr);
    }
};

Runtime* g_rt = nullptr;

double TrainingPolicy::act(const double* x, uint32_t rate_mbps) {
    double mu = rt_->mlp ? rt_->mlp->Forward(x, rt_->n) : rt_->module->network(x);
    double y = mu;
    if (rt_->cfg.sample) {
        double sigma = rt_->mlp ? std::exp(rt_->mlp->log_std) : 0.0;
        y = mu + sigma * rt_->n01(rt_->rng);
    }
    rt_->Write(*q_, REC_DECISION, rate_mbps, mu, y, x);
    q_->stats = Stats();
    q_->last_ns = q_->now_ns;
    return y;
}

void Finish() {
    if (!g_rt) return;
    uint64_t now = uint64_t(Simulator::Now().GetNanoSeconds());
    for (auto& kv : g_rt->qps) {
        kv.second->now_ns = now;
        g_rt->CloseQp(*kv.second, REC_SIM_END);
    }
    g_rt->qps.clear();
    if (g_rt->log) {
        std::fclose(g_rt->log);
        g_rt->log = nullptr;
    }
}

std::string JsonEscape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        o += c;
    }
    return o;
}

QpData* Find(uint64_t key) {
    if (!g_rt) return nullptr;
    auto it = g_rt->qps.find(key);
    return it == g_rt->qps.end() ? nullptr : it->second.get();
}

bool Step(QpData& q, const cc_ml_sim::Event& ev, uint32_t& rate_mbps) {
    q.now_ns = ev.time_ns;
    return q.qp->step(ev, rate_mbps);
}

} // namespace

bool CcMl::Available() {
    return true;
}

std::string CcMl::Modules() {
    std::ostringstream s;
    for (const cc_ml_sim::Module* m : cc_ml_sim::all_modules()) {
        s << " " << m->info().name << " (" << m->info().id << (m->info().has_network ? "" : ", no network") << ")";
    }
    return s.str();
}

void CcMl::Configure(const CcMlConfig& config) {
    if (config.module.empty()) return;
    const cc_ml_sim::Module* m = cc_ml_sim::find_module(config.module);
    if (!m) {
        NS_FATAL_ERROR("cc-ml: module '" << config.module << "' is not compiled in; compiled:" << Modules());
    }
    delete g_rt;
    g_rt = new Runtime();
    g_rt->cfg = config;
    g_rt->module = m;
    g_rt->n = m->info().n_features;
    g_rt->rng.seed(config.seed);
    if (!config.policy.empty() && config.policy != "network") {
        g_rt->mlp.reset(new Mlp());
        g_rt->mlp->Load(config.policy);
    }
    if (!config.log.empty()) {
        g_rt->log = std::fopen(config.log.c_str(), "wb");
        if (!g_rt->log) NS_FATAL_ERROR("cc-ml: cannot write " << config.log);
        g_rt->record_bytes = (sizeof(RecordHead) + 4 * g_rt->n + 7) / 8 * 8;
        g_rt->buf.assign(g_rt->record_bytes, 0);
        const cc_ml_sim::ModuleInfo& info = m->info();
        std::ofstream j(config.log + ".json");
        j << "{\n  \"version\": 1,\n  \"module\": \"" << info.name << "\",\n  \"module_id\": " << info.id
          << ",\n  \"feature_set\": \"" << info.features << "\",\n  \"features\": [";
        for (unsigned k = 0; k < info.n_features; k++) {
            j << (k ? ", " : "") << "\"" << info.feature_names[k] << "\"";
        }
        j << "],\n  \"action_min\": " << info.action_min << ",\n  \"action_max\": " << info.action_max
          << ",\n  \"policy\": \"" << JsonEscape(config.policy.empty() ? "network" : config.policy)
          << "\",\n  \"sample\": " << (config.sample ? "true" : "false")
          << ",\n  \"log_std\": " << (g_rt->mlp ? g_rt->mlp->log_std : 0.0)
          << ",\n  \"record_bytes\": " << g_rt->record_bytes << ",\n  \"head_bytes\": " << sizeof(RecordHead)
          << "\n}\n";
    }
    Simulator::ScheduleDestroy(&Finish);
}

bool CcMl::QpInit(uint64_t key, uint64_t flow, uint32_t qpn, uint64_t now_ns, uint32_t& rate_mbps) {
    if (!g_rt) NS_FATAL_ERROR("cc-ml: CC mode 12 without a module (--ccModule)");
    std::unique_ptr<QpData> q(new QpData());
    q->key = key;
    q->flow = flow;
    q->last_ns = now_ns;
    if (g_rt->NeedsPolicy()) {
        q->policy.reset(new TrainingPolicy(g_rt, q.get()));
    }
    q->qp = g_rt->module->new_qp(q->policy.get());
    cc_ml_sim::Event ev;
    ev.type = cc_ml_sim::EV_INIT;
    ev.qpn = qpn;
    ev.time_ns = now_ns;
    bool upd = Step(*q, ev, rate_mbps);
    if (g_rt->cfg.initRateMbps > 0) {
        q->qp->set_rate_mbps(uint32_t(g_rt->cfg.initRateMbps));
        rate_mbps = q->qp->rate_mbps();
        upd = true;
    }
    g_rt->qps[key] = std::move(q);
    return upd;
}

bool CcMl::Ack(uint64_t key, const CcMlAck& a, uint32_t& rate_mbps) {
    QpData* q = Find(key);
    if (!q) return false;
    Stats& s = q->stats;
    s.acked_bytes += a.acked_bytes;
    s.n_ack += a.nak ? 0 : 1;
    s.n_nak += a.nak ? 1 : 0;
    s.n_ecn += a.ece ? 1 : 0;
    if (a.rtt_valid) {
        s.rtt_min_ns = s.n_rtt == 0 ? a.rtt_ns : std::min(s.rtt_min_ns, a.rtt_ns);
        s.rtt_max_ns = std::max(s.rtt_max_ns, a.rtt_ns);
        s.rtt_sum_ns += double(a.rtt_ns);
        s.n_rtt++;
    }
    cc_ml_sim::Event ev;
    ev.type = a.nak ? cc_ml_sim::EV_NAK : cc_ml_sim::EV_ACK;
    ev.qpn = uint32_t(key & 0xffff);
    ev.time_ns = a.now_ns;
    ev.psn = a.psn;
    ev.n_acked = a.n_acked;
    ev.ece = a.ece;
    ev.rtt_valid = a.rtt_valid;
    ev.rtt_ns = a.rtt_ns;
    return Step(*q, ev, rate_mbps);
}

bool CcMl::Cnp(uint64_t key, uint64_t now_ns, uint32_t& rate_mbps) {
    QpData* q = Find(key);
    if (!q) return false;
    q->stats.n_cnp++;
    cc_ml_sim::Event ev;
    ev.type = cc_ml_sim::EV_CNP;
    ev.qpn = uint32_t(key & 0xffff);
    ev.time_ns = now_ns;
    return Step(*q, ev, rate_mbps);
}

void CcMl::QpDone(uint64_t key, uint64_t now_ns) {
    QpData* q = Find(key);
    if (!q) return;
    q->now_ns = now_ns;
    g_rt->CloseQp(*q, REC_QP_DONE);
    g_rt->qps.erase(key);
}

} // namespace ns3

#else // !CC_ML_ENABLED

namespace ns3 {

bool CcMl::Available() {
    return false;
}

std::string CcMl::Modules() {
    return "";
}

void CcMl::Configure(const CcMlConfig& config) {
    if (!config.module.empty()) {
        NS_FATAL_ERROR("cc-ml: this ns-3 build has no cc-ml-modules modules (run `ccml sim` in cc-ml-modules, "
                       "then reconfigure and rebuild ns-3)");
    }
}

bool CcMl::QpInit(uint64_t, uint64_t, uint32_t, uint64_t, uint32_t&) {
    NS_FATAL_ERROR("cc-ml: CC mode 12 is not available in this build");
    return false;
}

bool CcMl::Ack(uint64_t, const CcMlAck&, uint32_t&) {
    return false;
}

bool CcMl::Cnp(uint64_t, uint64_t, uint32_t&) {
    return false;
}

void CcMl::QpDone(uint64_t, uint64_t) {}

} // namespace ns3

#endif // CC_ML_ENABLED
