#include "tap_scope.h"
#include "token_decoder.h"

#include <QClipboard>
#include <QFile>
#include <QGuiApplication>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMetaObject>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPointer>
#include <QRadialGradient>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <thread>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct TapHeaderV1 {
    std::uint32_t magic;
    std::uint16_t version;
    std::uint16_t phase;
    std::uint16_t num_taps;
    std::uint16_t hidden_dim;
    std::uint32_t seq;
    std::int32_t token_id;
    std::int32_t pos;
    std::uint16_t spec_accepted;
    std::uint16_t spec_width;
    std::uint32_t reserved;
    std::uint64_t timestamp_us;
};
static_assert(sizeof(TapHeaderV1) == 40);

struct TapTokenHeaderV1 {
    std::uint32_t magic;       // 0x4B4F5449 ("ITOK")
    std::uint16_t version;     // 1
    std::uint16_t phase;       // 0=Prefill tail, 1=Decode
    std::uint16_t num_tokens;
    std::uint16_t reserved;
    std::int32_t pos;
    std::uint64_t timestamp_us;
};
static_assert(sizeof(TapTokenHeaderV1) == 24);

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
};

inline Vec3 rotate3(const Vec3 &v, double yaw, double pitch) {
    const double sy = std::sin(yaw), cy = std::cos(yaw);
    const double yx = v.x * cy - v.z * sy;
    const double yy = v.y;
    const double yz = v.x * sy + v.z * cy;
    const double sx = std::sin(pitch), cx = std::cos(pitch);
    return {yx, yy * cx - yz * sx, yy * sx + yz * cx};
}

inline bool project3(double cx, double cy, double rad, const Vec3 &p, QPointF &out, double &depthOut) {
    const double depth = p.z + 2.7;
    if (depth <= 0.15)
        return false;
    const double scale = (rad * 2.42) / depth;
    out = QPointF(cx + p.x * scale, cy + p.y * scale * 0.94);
    depthOut = depth;
    return true;
}

inline float bf16_to_f32(std::uint16_t b) {
    std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float fp16_to_f32(std::uint16_t h) {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000u) << 16;
    const std::uint32_t exp = (static_cast<std::uint32_t>(h) >> 10) & 0x1Fu;
    const std::uint32_t mant = static_cast<std::uint32_t>(h) & 0x03FFu;
    std::uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            // Subnormal fp16
            std::uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline QString sanitizeToken(QString s) {
    s.replace("\n", "↵");
    s.replace("\r", "");
    s.replace("\t", "⇥");
    if (s.isEmpty()) return "∅";
    return s;
}

inline QColor nuBarColor(float nu) {
    if (nu >= 0.55f) return QColor("#2de2e6");  // early-readable
    if (nu >= 0.30f) return QColor("#f59e0b");  // mid-loop
    return QColor("#a855f7");                   // late / dark
}

struct LensBinaryHeader {
    char magic[4];
    std::uint32_t version;
    std::uint32_t H;
    std::uint32_t n_comp;
    std::uint32_t n_fisher;
    std::uint32_t V_top;
    float softcap;
    std::uint32_t reserved;
};
static_assert(sizeof(LensBinaryHeader) == 32);

inline QColor lerpColor(const QColor &a, const QColor &b, double t) {
    t = std::clamp(t, 0.0, 1.0);
    return QColor::fromRgbF(a.redF() + (b.redF() - a.redF()) * t,
                            a.greenF() + (b.greenF() - a.greenF()) * t,
                            a.blueF() + (b.blueF() - a.blueF()) * t,
                            a.alphaF() + (b.alphaF() - a.alphaF()) * t);
}

}  // namespace

struct TapScopeItem::LensBundle {
    int H = 0;
    int n_comp = 0;
    int n_fisher = 0;
    int V_top = 0;
    int V_scan = 0;
    float softcap = 30.f;
    std::vector<float> J;          // [3 * H * H]
    std::vector<float> b;          // [3 * H]
    std::vector<float> mu3;        // [H]
    std::vector<float> filt32;     // [n_comp * H]
    std::vector<float> lam32;      // [n_comp]
    std::vector<float> sqrtLam32;  // [n_comp]
    std::vector<float> nu;         // [4 * n_comp]
    std::vector<float> meanNu;     // [n_comp]
    std::vector<float> fisherU;    // [n_fisher * H]
    std::vector<std::int32_t> topIds; // [V_top]
    std::vector<float> WTop;       // [V_scan * H]
    std::vector<float> Q3;         // [3 * H] orthonormal top-3 causal basis for shared 3D word space
    float cloudScale = 1.f;

    std::array<float, 3> projectUnitQ3(const float *vec) const {
        double n2 = 0.0;
        for (int c = 0; c < H; ++c) n2 += double(vec[c]) * double(vec[c]);
        const double invN = 1.0 / (std::sqrt(n2) + 1e-8);
        std::array<float, 3> out{};
        for (int k = 0; k < 3; ++k) {
            const float *qk = Q3.data() + std::size_t(k) * H;
            double d = 0.0;
            for (int c = 0; c < H; ++c) d += double(qk[c]) * double(vec[c]);
            out[static_cast<std::size_t>(k)] = static_cast<float>(d * invN * double(cloudScale));
        }
        // Softly clamp radius inside unit sphere so outliers stay visible
        const float r = std::sqrt(out[0] * out[0] + out[1] * out[1] + out[2] * out[2]);
        if (r > 0.94f) {
            const float s = 0.94f / r;
            out[0] *= s; out[1] *= s; out[2] *= s;
        }
        return out;
    }

    bool loadFile(const QString &path) {
        std::ifstream f(path.toStdString(), std::ios::binary);
        if (!f)
            return false;
        LensBinaryHeader hdr{};
        if (!f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr)))
            return false;
        if (std::memcmp(hdr.magic, "SLNS", 4) != 0 || hdr.version != 1)
            return false;
        if (hdr.H == 0 || hdr.H > 16384 || hdr.n_comp < 3 || hdr.n_comp > 64 || hdr.V_top == 0 || hdr.V_top > 65536)
            return false;

        H = static_cast<int>(hdr.H);
        n_comp = static_cast<int>(hdr.n_comp);
        n_fisher = static_cast<int>(hdr.n_fisher);
        V_top = static_cast<int>(hdr.V_top);
        V_scan = std::min(V_top, 4096);
        softcap = (hdr.softcap > 1.f) ? hdr.softcap : 30.f;

        auto readVec = [&](std::vector<float> &v, std::size_t n) -> bool {
            v.resize(n);
            return static_cast<bool>(f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(n * sizeof(float))));
        };

        if (!readVec(J, std::size_t(3) * H * H)) return false;
        if (!readVec(b, std::size_t(3) * H)) return false;
        if (!readVec(mu3, std::size_t(H))) return false;
        if (!readVec(filt32, std::size_t(n_comp) * H)) return false;
        if (!readVec(lam32, std::size_t(n_comp))) return false;
        if (!readVec(nu, std::size_t(4) * n_comp)) return false;
        if (!readVec(fisherU, std::size_t(n_fisher) * H)) return false;

        topIds.resize(static_cast<std::size_t>(V_top));
        if (!f.read(reinterpret_cast<char *>(topIds.data()), static_cast<std::streamsize>(topIds.size() * sizeof(std::int32_t))))
            return false;

        std::vector<std::uint16_t> w16(std::size_t(V_scan) * H);
        if (!f.read(reinterpret_cast<char *>(w16.data()), static_cast<std::streamsize>(w16.size() * sizeof(std::uint16_t))))
            return false;
        WTop.resize(w16.size());
        for (std::size_t i = 0; i < w16.size(); ++i)
            WTop[i] = fp16_to_f32(w16[i]);

        sqrtLam32.resize(static_cast<std::size_t>(n_comp));
        meanNu.resize(static_cast<std::size_t>(n_comp));
        for (int i = 0; i < n_comp; ++i) {
            sqrtLam32[i] = std::sqrt(std::max(0.f, lam32[i]));
            meanNu[i] = (nu[i] + nu[n_comp + i] + nu[2 * n_comp + i]) / 3.f;
        }

        // Build strictly orthonormal 3 x H semantic basis via Gram-Schmidt on top-3 causal Fisher filters
        Q3.assign(std::size_t(3) * H, 0.f);
        for (int k = 0; k < 3; ++k) {
            float *qk = Q3.data() + std::size_t(k) * H;
            const float *src = filt32.data() + std::size_t(k) * H;
            for (int c = 0; c < H; ++c) qk[c] = src[c];
            for (int j = 0; j < k; ++j) {
                const float *qj = Q3.data() + std::size_t(j) * H;
                double dot = 0.0;
                for (int c = 0; c < H; ++c) dot += double(qk[c]) * double(qj[c]);
                for (int c = 0; c < H; ++c) qk[c] -= static_cast<float>(dot) * qj[c];
            }
            double n2 = 0.0;
            for (int c = 0; c < H; ++c) n2 += double(qk[c]) * double(qk[c]);
            const float inv = static_cast<float>(1.0 / (std::sqrt(n2) + 1e-8));
            for (int c = 0; c < H; ++c) qk[c] *= inv;
        }
        // Calibrate radial scale so W_top word cloud fills ~0.72 sphere radius nicely
        double sumR = 0.0;
        const int nCal = std::min(V_scan, 512);
        for (int v = 0; v < nCal; ++v) {
            const float *w = WTop.data() + std::size_t(v) * H;
            double wn2 = 0.0;
            for (int c = 0; c < H; ++c) wn2 += double(w[c]) * double(w[c]);
            const double invW = 1.0 / (std::sqrt(wn2) + 1e-8);
            double r2 = 0.0;
            for (int k = 0; k < 3; ++k) {
                const float *qk = Q3.data() + std::size_t(k) * H;
                double d = 0.0;
                for (int c = 0; c < H; ++c) d += double(qk[c]) * double(w[c]);
                const double p = d * invW;
                r2 += p * p;
            }
            sumR += std::sqrt(r2);
        }
        const double meanR = sumR / std::max(1, nCal);
        cloudScale = static_cast<float>(0.58 / std::max(meanR, 1e-4));
        return true;
    }
};

TapScopeItem::TapScopeItem(QQuickItem *parent) : QQuickPaintedItem(parent) {
    setAntialiasing(true);
    setOpaquePainting(true);
    setAcceptedMouseButtons(Qt::LeftButton);

    // Smooth 30 FPS orbit + telemetry refresh
    m_animTimer.setInterval(33);
    connect(&m_animTimer, &QTimer::timeout, this, [this] {
        if (!m_dragging) {
            m_yaw += (m_phase == "decode") ? 0.012 : 0.0045;
            if (m_yaw > 2.0 * kPi)
                m_yaw -= 2.0 * kPi;
        }
        if (m_telemetryDirty) {
            m_telemetryDirty = false;
            emit telemetryChanged();
        }
        if (m_outputDirty) {
            m_outputDirty = false;
            emit outputChanged();
        }
        update();
    });
    m_animTimer.start();
    const QString envSock = qEnvironmentVariable("SQUIDLING_TAP_SOCKET");
    if (!envSock.isEmpty())
        m_socketPath = envSock;
    openSocket();
}

TapScopeItem::~TapScopeItem() { closeSocket(); }

void TapScopeItem::setSocketPath(const QString &path) {
    if (path == m_socketPath)
        return;
    m_socketPath = path;
    openSocket();
    emit socketPathChanged();
}

void TapScopeItem::setTokenizerPath(const QString &path) {
    if (path == m_tokenizerPath)
        return;
    m_tokenizerPath = path;
    emit tokenizerPathChanged();
    if (path.isEmpty())
        return;
    QPointer<TapScopeItem> self(this);
    std::thread([self, path]() {
        auto dec = std::make_shared<TokenDecoder>();
        if (!dec->loadFile(path))
            return;
        if (!self)
            return;
        QMetaObject::invokeMethod(self, [self, dec]() {
            if (!self)
                return;
            self->m_decoder = dec;
            self->rebuildWordAnchors();
        }, Qt::QueuedConnection);
    }).detach();
}

void TapScopeItem::rebuildWordAnchors() {
    if (!m_lens || !m_decoder)
        return;
    const auto &lens = *m_lens;
    const auto &dec = *m_decoder;
    std::vector<WordAnchor> out;
    out.reserve(140);
    const int V = std::min(lens.V_scan, 2400);
    // Stride across frequency ranks to sample a clean, semantically rich cloud of ~135 real words
    const int step = std::max(1, V / 420);
    for (int v = 0; v < V && int(out.size()) < 135; v += step) {
        const int id = lens.topIds[static_cast<std::size_t>(v)];
        std::string pend;
        QString s = dec.decodeToken(id, pend).trimmed();
        if (s.size() < 2 || s.size() > 12)
            continue;
        bool ok = true;
        bool hasAlpha = false, hasDigit = false, hasSym = false, startsUpper = false;
        for (int ci = 0; ci < s.size(); ++ci) {
            const ushort u = s[ci].unicode();
            if (u < 33 || u >= 127) { ok = false; break; }
            if ((u >= 'A' && u <= 'Z') || (u >= 'a' && u <= 'z')) {
                hasAlpha = true;
                if (ci == 0 && u >= 'A' && u <= 'Z') startsUpper = true;
            } else if (u >= '0' && u <= '9') {
                hasDigit = true;
            } else {
                hasSym = true;
            }
        }
        if (!ok) continue;
        bool dup = false;
        for (const auto &e : out) {
            if (e.tok == s) { dup = true; break; }
        }
        if (dup) continue;
        const auto p3 = lens.projectUnitQ3(lens.WTop.data() + std::size_t(v) * lens.H);
        WordAnchor wa;
        wa.id = id;
        wa.tok = s;
        wa.x = p3[0];
        wa.y = p3[1];
        wa.z = p3[2];
        wa.group = hasDigit ? 3 : (hasSym && !hasAlpha ? 0 : (startsUpper ? 2 : 1));
        out.push_back(std::move(wa));
    }
    m_wordAnchors = std::move(out);
}

void TapScopeItem::setLensPath(const QString &path) {
    if (path == m_lensPath)
        return;
    m_lensPath = path;
    emit lensPathChanged();
    if (path.isEmpty())
        return;
    QPointer<TapScopeItem> self(this);
    std::thread([self, path]() {
        auto bundle = std::make_shared<LensBundle>();
        if (!bundle->loadFile(path))
            return;

        // Also parse companion inkling2-lens.json for DLA labels, anatomy stats & steering audits
        LensMeta meta;
        QString jsonPath = path;
        if (jsonPath.endsWith(".bin"))
            jsonPath.replace(jsonPath.size() - 4, 4, ".json");
        QFile jf(jsonPath);
        if (jf.open(QIODevice::ReadOnly)) {
            const auto doc = QJsonDocument::fromJson(jf.readAll());
            if (doc.isObject()) {
                const QJsonObject root = doc.object();
                meta.loaded = true;
                meta.model = root.value("model").toString("Inkling-2-Mini");
                meta.d3Align = float(root.value("d3_token_alignment").toDouble(0.0));
                const QJsonObject fObj = root.value("fisher").toObject();
                meta.resampleKl = float(fObj.value("resample_kl").toDouble(0.0));
                meta.prCausal = float(fObj.value("pr_causal").toDouble(0.0));
                meta.prVar = float(fObj.value("pr_variance").toDouble(0.0));
                meta.top64Cov = float(fObj.value("top64_coverage").toDouble(0.0));

                const QJsonObject dObj = root.value("depths").toObject();
                const char *dKeys[3] = {"D0", "D1", "D2"};
                for (int d = 0; d < 3; ++d) {
                    const QJsonObject dd = dObj.value(dKeys[d]).toObject();
                    DepthBench db;
                    db.label = dd.value("label").toString(dKeys[d]);
                    const QJsonObject rj = dd.value("raw_logit_lens").toObject();
                    const QJsonObject rg = dd.value("ridge_lens").toObject();
                    const QJsonObject kl = dd.value("kl_lens").toObject();
                    db.rawKl = float(rj.value("kl").toDouble(0.0));
                    db.rawTop1 = float(rj.value("top1").toDouble(0.0));
                    db.ridgeKl = float(rg.value("kl").toDouble(0.0));
                    db.ridgeTop1 = float(rg.value("top1").toDouble(0.0));
                    db.klKl = float(kl.value("kl").toDouble(0.0));
                    db.klTop1 = float(kl.value("top1").toDouble(0.0));
                    db.klTop5 = float(kl.value("top5").toDouble(0.0));
                    db.nuMean = float(dd.value("nu_weighted_mean").toDouble(0.0));
                    meta.depths[static_cast<std::size_t>(d)] = std::move(db);
                }

                for (const QJsonValue &cv : root.value("causal_components").toArray()) {
                    const QJsonObject co = cv.toObject();
                    CausalCompMeta cm;
                    cm.rank = co.value("rank").toInt();
                    cm.share = float(co.value("share").toDouble(0.0));
                    for (const QJsonValue &tv : co.value("promotes").toArray())
                        cm.promotes.push_back(sanitizeToken(tv.toString()));
                    for (const QJsonValue &tv : co.value("suppresses").toArray())
                        cm.suppresses.push_back(sanitizeToken(tv.toString()));
                    meta.components.push_back(std::move(cm));
                }

                for (const QJsonValue &sv : root.value("steering_audits").toArray()) {
                    const QJsonObject so = sv.toObject();
                    SteerAuditMeta sm;
                    sm.slug = so.value("slug").toString();
                    sm.fisherAlign = float(so.value("fisher_alignment").toDouble(1.0));
                    sm.klAt1x = float(so.value("kl_at_1x").toDouble(0.0));
                    sm.klMatchedScale = float(so.value("kl_matched_scale").toDouble(1.0));
                    sm.causalTop32 = float(so.value("causal_top32_share").toDouble(0.0));
                    sm.dlaKurt = float(so.value("dla_kurt").toDouble(0.0));
                    for (const QJsonValue &tv : so.value("dla_up").toArray())
                        sm.dlaUp.push_back(sanitizeToken(tv.toString()));
                    for (const QJsonValue &tv : so.value("dla_dn").toArray())
                        sm.dlaDn.push_back(sanitizeToken(tv.toString()));
                    meta.steering.push_back(std::move(sm));
                }
            }
        }

        if (!self)
            return;
        QMetaObject::invokeMethod(self, [self, bundle, meta = std::move(meta)]() mutable {
            if (!self)
                return;
            self->m_lens = bundle;
            self->m_lensMeta = std::move(meta);
            for (int i = 0; i < std::min(32, bundle->n_comp); ++i)
                self->m_causalMeanNu[static_cast<std::size_t>(i)] = bundle->meanNu[static_cast<std::size_t>(i)];
            self->m_lensActive = true;
            self->rebuildWordAnchors();
            self->m_telemetryDirty = true;
            self->update();
        }, Qt::QueuedConnection);
    }).detach();
}

void TapScopeItem::decodeLensDepths(const std::uint16_t *bf, int H) {
    const auto lens = m_lens;
    const auto dec = m_decoder;
    if (!lens || H != lens->H)
        return;
    bool expected = false;
    if (!m_lensBusy->compare_exchange_strong(expected, true, std::memory_order_acq_rel))
        return;

    std::vector<std::uint16_t> snap(bf, bf + std::size_t(4) * H);
    QPointer<TapScopeItem> self(this);
    auto busy = m_lensBusy;

    // Run 4-depth KL Loop Lens decode asynchronously (~6 ms AVX2) so the Qt UI thread never blocks
    std::thread([self, lens, dec, busy, snap = std::move(snap), H]() {
        std::array<std::vector<float>, 4> h4;
        std::vector<float> tmp(static_cast<std::size_t>(H));
        for (int d = 0; d < 3; ++d) {
            const std::uint16_t *src = snap.data() + std::size_t(d) * H;
            for (int c = 0; c < H; ++c)
                tmp[static_cast<std::size_t>(c)] = bf16_to_f32(src[c]);
            h4[d].resize(static_cast<std::size_t>(H));
            const float *Jd = lens->J.data() + std::size_t(d) * H * H;
            const float *bd = lens->b.data() + std::size_t(d) * H;
            for (int r = 0; r < H; ++r) {
                const float *Jr = Jd + std::size_t(r) * H;
                float acc = bd[r];
                for (int c = 0; c < H; ++c)
                    acc += Jr[c] * tmp[static_cast<std::size_t>(c)];
                h4[d][static_cast<std::size_t>(r)] = acc;
            }
        }
        h4[3].resize(static_cast<std::size_t>(H));
        const std::uint16_t *src3 = snap.data() + std::size_t(3) * H;
        for (int c = 0; c < H; ++c)
            h4[3][static_cast<std::size_t>(c)] = bf16_to_f32(src3[c]);

        const int V = lens->V_scan;
        const float sc = lens->softcap;
        const float invSc = 1.f / sc;

        std::array<std::vector<float>, 4> logits;
        std::array<float, 4> maxL = {-1e30f, -1e30f, -1e30f, -1e30f};
        std::array<int, 4> best1 = {0, 0, 0, 0};
        std::array<int, 4> best2 = {0, 0, 0, 0};
        std::array<float, 4> max2 = {-1e30f, -1e30f, -1e30f, -1e30f};
        for (int d = 0; d < 4; ++d)
            logits[d].resize(static_cast<std::size_t>(V));

        const float *h0p = h4[0].data();
        const float *h1p = h4[1].data();
        const float *h2p = h4[2].data();
        const float *h3p = h4[3].data();

        for (int v = 0; v < V; ++v) {
            const float *w = lens->WTop.data() + std::size_t(v) * H;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            for (int c = 0; c < H; ++c) {
                const float wc = w[c];
                s0 += wc * h0p[c];
                s1 += wc * h1p[c];
                s2 += wc * h2p[c];
                s3 += wc * h3p[c];
            }
            const float l[4] = {
                sc * std::tanh(s0 * invSc),
                sc * std::tanh(s1 * invSc),
                sc * std::tanh(s2 * invSc),
                sc * std::tanh(s3 * invSc),
            };
            for (int d = 0; d < 4; ++d) {
                logits[d][static_cast<std::size_t>(v)] = l[d];
                if (l[d] > maxL[d]) {
                    max2[d] = maxL[d];
                    best2[d] = best1[d];
                    maxL[d] = l[d];
                    best1[d] = v;
                } else if (l[d] > max2[d]) {
                    max2[d] = l[d];
                    best2[d] = v;
                }
            }
        }

        std::array<DepthPred, 4> preds{};
        std::array<double, 4> invSums{};
        for (int d = 0; d < 4; ++d) {
            double sumExp = 0.0;
            double sumPLogP = 0.0;
            const float ml = maxL[d];
            for (int v = 0; v < V; ++v) {
                const double e = std::exp(double(logits[d][static_cast<std::size_t>(v)] - ml));
                sumExp += e;
                logits[d][static_cast<std::size_t>(v)] = static_cast<float>(e);
            }
            const double invSum = 1.0 / std::max(sumExp, 1e-12);
            invSums[static_cast<std::size_t>(d)] = invSum;
            for (int v = 0; v < V; ++v) {
                const double p = double(logits[d][static_cast<std::size_t>(v)]) * invSum;
                if (p > 1e-9)
                    sumPLogP += p * std::log(p);
            }
            const int id1 = lens->topIds[static_cast<std::size_t>(best1[d])];
            const int id2 = lens->topIds[static_cast<std::size_t>(best2[d])];
            DepthPred dp;
            dp.topId = id1;
            dp.topProb = static_cast<float>(double(logits[d][static_cast<std::size_t>(best1[d])]) * invSum);
            dp.altProb = static_cast<float>(double(logits[d][static_cast<std::size_t>(best2[d])]) * invSum);
            dp.entropy = static_cast<float>(-sumPLogP);
            if (dec) {
                std::string pend1, pend2;
                dp.topTok = sanitizeToken(dec->decodeToken(id1, pend1));
                dp.altTok = sanitizeToken(dec->decodeToken(id2, pend2));
            } else {
                dp.topTok = QString("#%1").arg(id1);
                dp.altTok = QString("#%1").arg(id2);
            }
            preds[static_cast<std::size_t>(d)] = std::move(dp);
        }

        // Top-5 competing candidate tokens across all 4 depths for the Logit Race view
        std::vector<int> candRows;
        auto addCand = [&](int rowIdx) {
            if (std::find(candRows.begin(), candRows.end(), rowIdx) == candRows.end())
                candRows.push_back(rowIdx);
        };
        for (int d = 3; d >= 0; --d) addCand(best1[d]);
        for (int d = 3; d >= 0; --d) addCand(best2[d]);
        std::vector<RaceCandidate> race;
        race.reserve(candRows.size());
        for (int rowIdx : candRows) {
            RaceCandidate rc;
            rc.id = lens->topIds[static_cast<std::size_t>(rowIdx)];
            if (dec) {
                std::string pend;
                rc.tok = sanitizeToken(dec->decodeToken(rc.id, pend));
            } else {
                rc.tok = QString("#%1").arg(rc.id);
            }
            for (int d = 0; d < 4; ++d) {
                rc.probs[static_cast<std::size_t>(d)] =
                    static_cast<float>(double(logits[d][static_cast<std::size_t>(rowIdx)]) * invSums[static_cast<std::size_t>(d)]);
            }
            race.push_back(std::move(rc));
        }
        std::sort(race.begin(), race.end(), [](const RaceCandidate &a, const RaceCandidate &b) {
            const float ma = std::max({a.probs[0], a.probs[1], a.probs[2], a.probs[3]});
            const float mb = std::max({b.probs[0], b.probs[1], b.probs[2], b.probs[3]});
            return ma > mb;
        });
        if (race.size() > 5) race.resize(5);

        // Shared 3D Embedded Word Space coordinates for D0..D3 trajectory & winning word anchor
        std::array<std::array<float, 3>, 4> depthPos{};
        for (int d = 0; d < 4; ++d)
            depthPos[static_cast<std::size_t>(d)] = lens->projectUnitQ3(h4[d].data());
        const auto targetPos = lens->projectUnitQ3(lens->WTop.data() + std::size_t(best1[3]) * H);

        // 16D normalized causal signature for hyperbolic Poincaré semantic similarity chords
        std::array<float, 16> sig16{};
        double sn2 = 0.0;
        const int nSig = std::min(16, lens->n_comp);
        for (int i = 0; i < nSig; ++i) {
            const float *fi = lens->filt32.data() + std::size_t(i) * H;
            double dot = 0.0;
            for (int c = 0; c < H; ++c)
                dot += double(fi[c]) * double(h4[3][static_cast<std::size_t>(c)] - lens->mu3[static_cast<std::size_t>(c)]);
            sig16[static_cast<std::size_t>(i)] = static_cast<float>(dot);
            sn2 += dot * dot;
        }
        const float invSig = static_cast<float>(1.0 / (std::sqrt(sn2) + 1e-8));
        for (int i = 0; i < nSig; ++i) sig16[static_cast<std::size_t>(i)] *= invSig;

        const int tgtId = preds[3].topId;
        int conv = 3;
        for (int d = 0; d < 4; ++d) {
            if (preds[static_cast<std::size_t>(d)].topId == tgtId) {
                conv = d;
                break;
            }
        }

        busy->store(false, std::memory_order_release);
        if (!self)
            return;
        QMetaObject::invokeMethod(self, [self, preds = std::move(preds), depthPos, targetPos, sig16, race = std::move(race), conv]() mutable {
            if (!self)
                return;
            self->m_depthPreds = preds;
            self->m_convergeDepth = conv;
            self->m_convHistory.push_back(conv);
            while (self->m_convHistory.size() > kMaxConvHistory)
                self->m_convHistory.pop_front();

            DepthSnapshot ds;
            ds.preds = preds;
            ds.depthPos = depthPos;
            ds.targetPos = targetPos;
            ds.sig16 = sig16;
            ds.race = std::move(race);
            ds.convergeDepth = conv;
            ds.fisherKl = static_cast<float>(self->m_fisherSurprisal);
            ds.entropyD3 = preds[3].entropy;
            ds.causalConc = self->m_latestCausalConc;
            ds.pos = self->m_pos;
            self->m_depthHistory.push_back(std::move(ds));
            while (self->m_depthHistory.size() > kMaxDepthHistory)
                self->m_depthHistory.pop_front();

            // Rolling attractor / collapse diagnostics over the latest window
            const std::size_t winN = std::min<std::size_t>(16, self->m_depthHistory.size());
            if (winN >= 4) {
                double sumH = 0.0, sumKl = 0.0;
                int dupPairs = 0;
                const std::size_t start = self->m_depthHistory.size() - winN;
                for (std::size_t i = start; i < self->m_depthHistory.size(); ++i) {
                    const auto &cur = self->m_depthHistory[i];
                    sumH += cur.entropyD3;
                    sumKl += cur.fisherKl;
                    const int id = cur.preds[3].topId;
                    bool seenPrev = false;
                    for (std::size_t j = start; j < i; ++j) {
                        if (self->m_depthHistory[j].preds[3].topId == id) {
                            seenPrev = true;
                            break;
                        }
                    }
                    if (seenPrev) ++dupPairs;
                }
                self->m_meanEntropy = static_cast<float>(sumH / double(winN));
                self->m_meanFisherKl = static_cast<float>(sumKl / double(winN));
                self->m_repeatRate = static_cast<float>(double(dupPairs) / double(winN));
            }
            self->m_telemetryDirty = true;
        }, Qt::QueuedConnection);
    }).detach();
}

void TapScopeItem::clearOutput() {
    m_liveOutput.clear();
    m_utf8Pending.clear();
    m_liveTokens = 0;
    m_lastOutputPhase = -1;
    m_outputDirty = false;
    emit outputChanged();
}

void TapScopeItem::copyOutput() {
    if (auto *cb = QGuiApplication::clipboard())
        cb->setText(m_liveOutput);
}

void TapScopeItem::setAccentColor(const QColor &c) {
    if (c == m_accent)
        return;
    m_accent = c;
    update();
    emit accentColorChanged();
}

void TapScopeItem::clearTrace() {
    m_history.clear();
    m_spectrum.fill(0.f);
    m_causalSpec.fill(0.f);
    m_depthCos = {1.f, 1.f, 1.f};
    m_convHistory.clear();
    m_depthHistory.clear();
    m_causalHistory.clear();
    m_prevFinal.clear();
    m_curX = m_curY = m_curZ = 0.f;
    m_dirX = m_dirY = 0.f;
    m_dirZ = 1.f;
    m_prevPos = -1;
    m_tokPerSec = 0.0;
    m_specRatio = 0.0;
    m_loopDrift = 0.0;
    m_latentVelocity = 0.0;
    m_fisherSurprisal = 0.0;
    m_convergeDepth = 3;
    m_repeatRate = 0.f;
    m_meanEntropy = 0.f;
    m_meanFisherKl = 0.f;
    m_depthPreds = {};
    update();
    emit telemetryChanged();
}

void TapScopeItem::resetCamera() {
    m_yaw = 0.52;
    m_pitch = 0.34;
    update();
}

void TapScopeItem::mousePressEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton && m_sphereRect.contains(event->position())) {
        m_dragging = true;
        m_lastMouse = event->position();
        event->accept();
        return;
    }
    event->ignore();
}

void TapScopeItem::mouseMoveEvent(QMouseEvent *event) {
    if (m_dragging) {
        const QPointF d = event->position() - m_lastMouse;
        m_lastMouse = event->position();
        m_yaw += d.x() * 0.009;
        m_pitch = std::clamp(m_pitch + d.y() * 0.008, -1.25, 1.25);
        update();
        event->accept();
        return;
    }
    event->ignore();
}

void TapScopeItem::mouseReleaseEvent(QMouseEvent *event) {
    if (m_dragging) {
        m_dragging = false;
        event->accept();
        return;
    }
    event->ignore();
}

void TapScopeItem::mouseDoubleClickEvent(QMouseEvent *event) {
    if (m_sphereRect.contains(event->position())) {
        resetCamera();
        event->accept();
        return;
    }
    event->ignore();
}

void TapScopeItem::closeSocket() {
    if (m_notifier) {
        m_notifier->setEnabled(false);
        delete m_notifier;
        m_notifier = nullptr;
    }
    if (m_fd >= 0) {
        ::close(m_fd);
        m_fd = -1;
    }
}

void TapScopeItem::openSocket() {
    closeSocket();
    if (m_socketPath.isEmpty())
        return;
    const QByteArray p = m_socketPath.toUtf8();
    if (p.size() >= static_cast<int>(sizeof(sockaddr_un::sun_path)))
        return;
    ::unlink(p.constData());
    m_fd = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (m_fd < 0)
        return;
    int rcvbuf = 1 << 20;
    ::setsockopt(m_fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));

    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, p.constData(), static_cast<std::size_t>(p.size()));
    if (::bind(m_fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        ::close(m_fd);
        m_fd = -1;
        return;
    }
    m_notifier = new QSocketNotifier(m_fd, QSocketNotifier::Read, this);
    connect(m_notifier, &QSocketNotifier::activated, this, &TapScopeItem::onSocketReadable);
}

void TapScopeItem::onSocketReadable() {
    std::uint8_t buf[32768];
    for (int iter = 0; iter < 64; ++iter) {
        const ssize_t n = ::recv(m_fd, buf, sizeof(buf), MSG_DONTWAIT);
        if (n <= 0)
            break;
        handlePacket(buf, static_cast<std::size_t>(n));
    }
}

void TapScopeItem::appendDecodedText(const QString &text) {
    if (text.isEmpty())
        return;
    m_liveOutput.append(text);
    constexpr qsizetype kMaxChars = 6500;
    if (m_liveOutput.size() > kMaxChars)
        m_liveOutput.remove(0, m_liveOutput.size() - kMaxChars);
    m_outputDirty = true;
}

void TapScopeItem::handleTokenPacket(const std::uint8_t *data, std::size_t len) {
    if (len < sizeof(TapTokenHeaderV1))
        return;
    TapTokenHeaderV1 hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (hdr.version != 1 || hdr.num_tokens == 0)
        return;
    const std::size_t need = sizeof(TapTokenHeaderV1) + std::size_t(hdr.num_tokens) * sizeof(std::int32_t);
    if (len < need)
        return;

    m_exactStream = true;
    const auto *ids = reinterpret_cast<const std::int32_t *>(data + sizeof(TapTokenHeaderV1));
    if (hdr.phase == 0) {
        m_utf8Pending.clear();
        QString hdrLine = QString("%1── REQ (ctx %2) ──\n")
                              .arg(m_liveOutput.isEmpty() ? "" : "\n\n")
                              .arg(hdr.pos);
        appendDecodedText(hdrLine);
        if (m_decoder) {
            QString promptTail;
            for (std::uint16_t i = 0; i < hdr.num_tokens; ++i)
                promptTail.append(m_decoder->decodeToken(ids[i], m_utf8Pending));
            promptTail = promptTail.trimmed();
            if (!promptTail.isEmpty())
                appendDecodedText(promptTail + "\n");
        }
        m_utf8Pending.clear();
        m_lastOutputPhase = 0;
        return;
    }

    if (m_lastOutputPhase != 1 && !m_liveOutput.isEmpty() && !m_liveOutput.endsWith('\n'))
        appendDecodedText("\n");
    m_lastOutputPhase = 1;
    m_liveTokens += hdr.num_tokens;
    if (!m_decoder)
        return;
    QString chunk;
    for (std::uint16_t i = 0; i < hdr.num_tokens; ++i)
        chunk.append(m_decoder->decodeToken(ids[i], m_utf8Pending));
    appendDecodedText(chunk);
}

void TapScopeItem::handlePacket(const std::uint8_t *data, std::size_t len) {
    if (len < 4)
        return;
    std::uint32_t magic = 0;
    std::memcpy(&magic, data, sizeof(magic));
    if (magic == 0x4B4F5449u) {  // "ITOK"
        handleTokenPacket(data, len);
        return;
    }
    if (len < sizeof(TapHeaderV1))
        return;
    TapHeaderV1 hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (hdr.magic != 0x50415449u || hdr.version != 1)
        return;

    ++m_packetsTotal;
    m_pos = hdr.pos;
    m_specAcc = hdr.spec_accepted;
    m_specWidth = hdr.spec_width;

    if (hdr.phase == 2 || hdr.num_taps == 0 || hdr.hidden_dim == 0) {
        m_phase = "idle";
        m_lastDecodeUs = 0;
        m_telemetryDirty = true;
        return;
    }
    m_phase = (hdr.phase == 0) ? "prefill" : "decode";

    // Reset latent sphere walk origin on new prompt/generation
    const bool newReq = (hdr.phase == 0 || (m_prevPos >= 0 && hdr.pos < m_prevPos));
    if (newReq) {
        m_curX = m_curY = m_curZ = 0.f;
    }
    // Fallback token decoding from ITAP packets when connected to an older ingine-serve before restart
    if (!m_exactStream && m_decoder && hdr.token_id >= 0) {
        if (newReq && m_lastOutputPhase != 0) {
            m_utf8Pending.clear();
            appendDecodedText(QString("%1── REQ (pos %2) ──\n")
                                  .arg(m_liveOutput.isEmpty() ? "" : "\n\n")
                                  .arg(hdr.pos));
            m_lastOutputPhase = 0;
        }
        if (hdr.phase == 1) {
            m_lastOutputPhase = 1;
            ++m_liveTokens;
            appendDecodedText(m_decoder->decodeToken(hdr.token_id, m_utf8Pending));
        }
    }
    m_prevPos = hdr.pos;

    const int nt = std::min<int>(4, hdr.num_taps);
    const int H = hdr.hidden_dim;
    const std::size_t need = sizeof(TapHeaderV1) + std::size_t(hdr.num_taps) * std::size_t(H) * 2;
    if (len < need)
        return;

    const auto *bf = reinterpret_cast<const std::uint16_t *>(data + sizeof(TapHeaderV1));

    Sample s{};
    for (int t = 0; t < nt; ++t) {
        double ss = 0.0;
        const std::uint16_t *row = bf + std::size_t(t) * H;
        for (int c = 0; c < H; ++c) {
            const float v = bf16_to_f32(row[c]);
            ss += double(v) * double(v);
        }
        s.rms[t] = static_cast<float>(std::sqrt(ss / std::max(1, H)));
    }

    if (nt >= 2) {
        for (int k = 0; k < std::min(3, nt - 1); ++k) {
            double dot = 0.0, n1 = 0.0, n2 = 0.0;
            const std::uint16_t *r1 = bf + std::size_t(k) * H;
            const std::uint16_t *r2 = bf + std::size_t(k + 1) * H;
            for (int c = 0; c < H; ++c) {
                const float a = bf16_to_f32(r1[c]);
                const float b = bf16_to_f32(r2[c]);
                dot += double(a) * double(b);
                n1 += double(a) * double(a);
                n2 += double(b) * double(b);
            }
            m_depthCos[static_cast<std::size_t>(k)] = static_cast<float>(dot / (std::sqrt(n1 * n2) + 1e-9));
        }
        if (nt >= 3) {
            s.drift = static_cast<float>(std::clamp(1.0 - double(m_depthCos[1]), 0.0, 2.0));
            m_loopDrift = s.drift;
        }
    }

    const std::uint16_t *fin = bf + std::size_t(nt - 1) * H;
    const bool hadPrev = (static_cast<int>(m_prevFinal.size()) == H);
    if (!hadPrev)
        m_prevFinal.assign(static_cast<std::size_t>(H), 0.f);

    std::vector<float> curFinal(static_cast<std::size_t>(H));
    std::vector<float> dvVec(static_cast<std::size_t>(H));
    double diff_ss = 0.0;
    double dx = 0.0, dy = 0.0, dz = 0.0;
    const int bin_w = std::max(1, H / 64);
    for (int b = 0; b < 64; ++b) {
        double bs = 0.0;
        const int c0 = b * bin_w;
        const int c1 = std::min(H, c0 + bin_w);
        for (int c = c0; c < c1; ++c) {
            const float v = bf16_to_f32(fin[c]);
            curFinal[static_cast<std::size_t>(c)] = v;
            bs += double(v) * double(v);
            const float dv = v - m_prevFinal[static_cast<std::size_t>(c)];
            dvVec[static_cast<std::size_t>(c)] = dv;
            diff_ss += double(dv) * double(dv);
            m_prevFinal[static_cast<std::size_t>(c)] = v;
            const int mod = c % 3;
            const float sgn = ((c / 3) & 1) ? -1.f : 1.f;
            if (mod == 0) dx += double(sgn * dv);
            else if (mod == 1) dy += double(sgn * dv);
            else dz += double(sgn * dv);
        }
        const float rms_b = static_cast<float>(std::sqrt(bs / std::max(1, c1 - c0)));
        m_spectrum[static_cast<std::size_t>(b)] = 0.45f * m_spectrum[static_cast<std::size_t>(b)] + 0.55f * rms_b;
    }

    // If fitted Causal Fisher Lens is loaded, upgrade 3D basis, Fisher KL surprisal, spectrum & 4-depth readout!
    const auto lens = m_lens;
    const bool useLens = (lens && nt >= 4 && H == lens->H);
    if (useLens) {
        // Top-3 causal Fisher filters for true 3D semantic direction
        double cx3 = 0.0, cy3 = 0.0, cz3 = 0.0;
        const float *mu = lens->mu3.data();
        const float *f0 = lens->filt32.data();
        const float *f1 = f0 + H;
        const float *f2 = f1 + H;
        for (int c = 0; c < H; ++c) {
            const float xc = curFinal[static_cast<std::size_t>(c)] - mu[c];
            cx3 += double(f0[c]) * double(xc);
            cy3 += double(f1[c]) * double(xc);
            cz3 += double(f2[c]) * double(xc);
        }
        dx = cx3;
        dy = cy3;
        dz = cz3;

        // Exact top-64 Fisher KL surprisal: 0.5 * ||U_F * (d3 - prev_d3)||^2
        if (hadPrev && !newReq) {
            double fkl = 0.0;
            for (int r = 0; r < lens->n_fisher; ++r) {
                const float *ur = lens->fisherU.data() + std::size_t(r) * H;
                double dot = 0.0;
                for (int c = 0; c < H; ++c)
                    dot += double(ur[c]) * double(dvVec[static_cast<std::size_t>(c)]);
                fkl += dot * dot;
            }
            m_fisherSurprisal = 0.5 * fkl;
        } else {
            m_fisherSurprisal = 0.0;
        }

        // Top-32 causal component activations weighted by sqrt(lambda_i)
        const int nc = std::min(32, lens->n_comp);
        float cmax = 0.15f;
        double eTop4 = 0.0, eAll = 1e-6;
        std::array<float, 32> rawC{};
        for (int i = 0; i < nc; ++i) {
            const float *fi = lens->filt32.data() + std::size_t(i) * H;
            double dot = 0.0;
            for (int c = 0; c < H; ++c)
                dot += double(fi[c]) * double(curFinal[static_cast<std::size_t>(c)] - mu[c]);
            const float val = static_cast<float>(std::abs(dot)) * lens->sqrtLam32[static_cast<std::size_t>(i)];
            rawC[static_cast<std::size_t>(i)] = val;
            const double sq = double(val) * double(val);
            eAll += sq;
            if (i < 4) eTop4 += sq;
            cmax = std::max(cmax, val);
        }
        m_latestCausalConc = static_cast<float>(eTop4 / eAll);
        for (int i = 0; i < nc; ++i) {
            const float normV = std::clamp(rawC[static_cast<std::size_t>(i)] / cmax, 0.f, 1.f);
            m_causalSpec[static_cast<std::size_t>(i)] = 0.35f * m_causalSpec[static_cast<std::size_t>(i)] + 0.65f * normV;
        }

        // Push live causal phase-portrait point (normalized C1, C2, C3)
        CausalPoint cp;
        const double cNorm = std::sqrt(cx3 * cx3 + cy3 * cy3 + cz3 * cz3) + 1e-6;
        const float rScale = static_cast<float>(std::clamp(std::tanh(cNorm * 0.18), 0.18, 0.92));
        cp.c1 = static_cast<float>(cx3 / cNorm) * rScale;
        cp.c2 = static_cast<float>(cy3 / cNorm) * rScale;
        cp.c3 = static_cast<float>(cz3 / cNorm) * rScale;
        cp.fisherKl = static_cast<float>(m_fisherSurprisal);
        cp.entropy = m_depthPreds[3].entropy;
        cp.drift = s.drift;
        cp.causalConc = m_latestCausalConc;
        m_causalHistory.push_back(cp);
        while (m_causalHistory.size() > kMaxCausalHistory)
            m_causalHistory.pop_front();

        // Throttled (~15 Hz) 4-depth KL Loop Lens token decode (~2-4 ms CPU)
        const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count();
        if (nowMs - m_lastLensDecodeMs >= 65 || m_depthPreds[3].topId < 0) {
            m_lastLensDecodeMs = nowMs;
            decodeLensDepths(bf, H);
        }
    }

    const double dnorm = std::sqrt(dx * dx + dy * dy + dz * dz) + 1e-6;
    const float ux = static_cast<float>(dx / dnorm);
    const float uy = static_cast<float>(dy / dnorm);
    const float uz = static_cast<float>(dz / dnorm);
    // Blend with momentum so trajectory forms flowing Ponderer-style 3D curves inside the sphere
    m_dirX = 0.55f * m_dirX + 0.45f * ux;
    m_dirY = 0.55f * m_dirY + 0.45f * uy;
    m_dirZ = 0.55f * m_dirZ + 0.45f * uz;
    const float dn = std::sqrt(m_dirX * m_dirX + m_dirY * m_dirY + m_dirZ * m_dirZ) + 1e-6f;
    m_dirX /= dn;
    m_dirY /= dn;
    m_dirZ /= dn;

    s.vel = static_cast<float>(std::sqrt(diff_ss / std::max(1, H)));
    m_latentVelocity = s.vel;
    const float step = std::clamp(0.08f + 0.055f * s.vel + 0.11f * s.drift, 0.07f, 0.28f);
    // Gentle inward pull keeps trajectory orbiting dynamically through ~75% of the 3D sphere
    m_curX = m_curX * 0.955f + m_dirX * step;
    m_curY = m_curY * 0.955f + m_dirY * step;
    m_curZ = m_curZ * 0.955f + m_dirZ * step;
    const float rad = std::sqrt(m_curX * m_curX + m_curY * m_curY + m_curZ * m_curZ);
    if (rad > 0.88f) {
        const float s_cl = 0.88f / rad;
        m_curX *= s_cl;
        m_curY *= s_cl;
        m_curZ *= s_cl;
    }
    s.x = m_curX;
    s.y = m_curY;
    s.z = m_curZ;

    if (hdr.phase == 1) {
        const double tokens_step = 1.0 + double(hdr.spec_accepted);
        if (m_lastDecodeUs > 0 && hdr.timestamp_us > m_lastDecodeUs) {
            const double dt = double(hdr.timestamp_us - m_lastDecodeUs) * 1e-6;
            if (dt > 1e-4 && dt < 2.0) {
                const double inst = tokens_step / dt;
                m_tokPerSec = (m_tokPerSec <= 0.1) ? inst : (0.78 * m_tokPerSec + 0.22 * inst);
            }
        }
        m_lastDecodeUs = hdr.timestamp_us;
        if (hdr.spec_width > 1) {
            const double r = tokens_step / double(hdr.spec_width);
            m_specRatio = (m_specRatio <= 0.01) ? r : (0.82 * m_specRatio + 0.18 * r);
        }
    }

    m_history.push_back(s);
    while (m_history.size() > kMaxHistory)
        m_history.pop_front();
    m_telemetryDirty = true;
}

void TapScopeItem::paint(QPainter *p) {
    const QRectF bounds(0, 0, width(), height());
    p->fillRect(bounds, QColor("#0c0f14"));

    const double pad = 10.0;
    const double leftW = (width() - 3 * pad) * 0.50;
    const double sphereH = (height() - 3 * pad) * 0.62;
    const bool showLens = m_lensActive && m_lens != nullptr;
    const double availLeftH = height() - (showLens ? 4 * pad : 3 * pad);
    const double waveH = showLens ? availLeftH * 0.41 : availLeftH * 0.56;
    const double lensH = showLens ? std::max(88.0, availLeftH * 0.32) : 0.0;
    const QRectF waveRect(pad, pad, leftW, waveH);
    const QRectF lensRect(pad, waveRect.bottom() + pad, leftW, lensH);
    const double specTop = showLens ? (lensRect.bottom() + pad) : (waveRect.bottom() + pad);
    const QRectF specRect(pad, specTop, leftW, std::max(56.0, height() - specTop - pad));
    const QRectF sphereRect(waveRect.right() + pad, pad, width() - waveRect.right() - 2 * pad, sphereH);
    m_sphereRect = sphereRect;

    auto drawPanel = [&](const QRectF &r, const QString &title) {
        p->setPen(QPen(QColor("#1e2631"), 1.0));
        p->setBrush(QColor("#10141b"));
        p->drawRect(r);
        QFont f("monospace", 8);
        f.setBold(true);
        p->setFont(f);
        p->setPen(QColor("#7d8b9e"));
        p->drawText(QRectF(r.left() + 8, r.top() + 4, r.width() - 16, 16), Qt::AlignLeft | Qt::AlignVCenter, title);
    };

    drawPanel(waveRect, "RESIDUAL TAP RMS");
    if (showLens) {
        drawPanel(lensRect, "4-DEPTH KL LOOP LENS");
        drawPanel(specRect, "CAUSAL FISHER SPECTRUM  [TOP-32 · ν-READABILITY]");
        drawPanel(sphereRect, "3D SURPRISAL & LATENT SPHERE  [CAUSAL FISHER BASIS]");
    } else {
        drawPanel(specRect, "ACTIVATION SPECTRUM  [64 BINS / 2304 CH]");
        drawPanel(sphereRect, "3D SURPRISAL & LATENT SPHERE  [DRAG TO ORBIT]");
    }

    // ── 1. Top-Left: 4-Depth Residual RMS Waveform ─────────────────────────────────────────────────
    {
        p->setPen(QPen(QColor(34, 43, 56, 130), 1.0, Qt::DotLine));
        for (int g = 1; g < 4; ++g) {
            const double gy = waveRect.top() + 20.0 + (waveRect.height() - 26.0) * (g / 4.0);
            p->drawLine(QPointF(waveRect.left() + 6, gy), QPointF(waveRect.right() - 6, gy));
        }

        if (m_history.size() >= 2) {
            float vmax = 1.5f;
            for (const Sample &s : m_history)
                for (float r : s.rms) vmax = std::max(vmax, r);
            vmax *= 1.15f;

            const std::array<QColor, 4> cols = {
                QColor("#60a5fa"),
                m_accent,
                QColor("#c084fc"),
                QColor("#34d399"),
            };
            const QRectF plot(waveRect.left() + 8, waveRect.top() + 22, waveRect.width() - 16, waveRect.height() - 30);
            const int N = static_cast<int>(m_history.size());
            for (int t = 0; t < 4; ++t) {
                QPainterPath path;
                for (int i = 0; i < N; ++i) {
                    const double x = plot.left() + (double(i) / double(kMaxHistory - 1)) * plot.width();
                    const double norm = std::clamp(double(m_history[static_cast<std::size_t>(i)].rms[t]) / double(vmax), 0.0, 1.0);
                    const double y = plot.bottom() - norm * plot.height();
                    if (i == 0) path.moveTo(x, y);
                    else path.lineTo(x, y);
                }
                p->setPen(QPen(cols[t], t == 3 ? 1.7 : 1.2));
                p->setBrush(Qt::NoBrush);
                p->drawPath(path);
            }
            QFont lf("monospace", 8);
            p->setFont(lf);
            const auto &last = m_history.back();
            p->setPen(QColor("#94a3b8"));
            p->drawText(QRectF(waveRect.left() + 8, waveRect.top() + 4, waveRect.width() - 16, 16),
                        Qt::AlignRight | Qt::AlignVCenter,
                        QString("T0:%1 T1:%2 T2:%3 T3:%4")
                            .arg(last.rms[0], 0, 'f', 2)
                            .arg(last.rms[1], 0, 'f', 2)
                            .arg(last.rms[2], 0, 'f', 2)
                            .arg(last.rms[3], 0, 'f', 2));
        } else {
            QFont f("monospace", 8);
            p->setFont(f);
            p->setPen(QColor("#526072"));
            p->drawText(waveRect, Qt::AlignCenter, QString("LISTENING ON %1").arg(m_socketPath));
        }
    }

    // ── 1b. Middle-Left: Live 4-Depth KL Loop Lens Strip ───────────────────────────────────────────
    if (showLens) {
        const std::array<QColor, 4> dCols = {
            QColor("#60a5fa"),
            m_accent,
            QColor("#c084fc"),
            QColor("#34d399"),
        };
        const std::array<const char *, 4> dLbls = {"D0 L5", "D1 L11", "D2 L17", "D3 OUT"};
        const std::array<QColor, 4> cCols = {
            QColor("#34d399"),
            QColor("#2de2e6"),
            QColor("#38bdf8"),
            QColor("#f59e0b"),
        };

        // Top-right convergence badge inside panel header
        QFont bf("monospace", 8);
        bf.setBold(true);
        p->setFont(bf);
        const int cd = std::clamp(m_convergeDepth, 0, 3);
        const bool hasPred = (m_depthPreds[3].topId >= 0);
        p->setPen(hasPred ? cCols[static_cast<std::size_t>(cd)] : QColor("#526072"));
        const QString convTxt = hasPred
                                    ? (cd < 3 ? QString("LOCKED @ D%1  ·  ΔKL %2")
                                                    .arg(cd)
                                                    .arg(m_fisherSurprisal, 0, 'f', 2)
                                              : QString("DECIDED @ D3  ·  ΔKL %1")
                                                    .arg(m_fisherSurprisal, 0, 'f', 2))
                                    : QString("READY · AWAITING TOKENS");
        p->drawText(QRectF(lensRect.left() + 8, lensRect.top() + 4, lensRect.width() - 16, 16),
                    Qt::AlignRight | Qt::AlignVCenter, convTxt);

        // 4 depth prediction cells
        const double innerTop = lensRect.top() + 22.0;
        const double sparkH = 14.0;
        const double cellH = std::max(36.0, lensRect.bottom() - innerTop - sparkH - 10.0);
        const double gap = 6.0;
        const double cellW = (lensRect.width() - 16.0 - 3.0 * gap) / 4.0;
        const int finalId = m_depthPreds[3].topId;

        for (int d = 0; d < 4; ++d) {
            const auto &dp = m_depthPreds[static_cast<std::size_t>(d)];
            const QRectF cr(lensRect.left() + 8.0 + d * (cellW + gap), innerTop, cellW, cellH);
            const bool matched = (finalId >= 0 && dp.topId == finalId);
            p->setPen(QPen(matched && d < 3 ? QColor("#1f6a43") : (d == 3 ? QColor("#1e4e5c") : QColor("#1d2633")), 1.0));
            p->setBrush(matched && d < 3 ? QColor("#0d1d17") : QColor("#0b1017"));
            p->drawRect(cr);

            // Header row: depth label + entropy
            QFont sf("monospace", 7);
            sf.setBold(true);
            p->setFont(sf);
            p->setPen(dCols[static_cast<std::size_t>(d)]);
            p->drawText(QRectF(cr.left() + 5, cr.top() + 3, cr.width() - 10, 12),
                        Qt::AlignLeft | Qt::AlignVCenter, dLbls[static_cast<std::size_t>(d)]);
            if (dp.topId >= 0) {
                sf.setBold(false);
                p->setFont(sf);
                p->setPen(QColor("#64748b"));
                p->drawText(QRectF(cr.left() + 5, cr.top() + 3, cr.width() - 10, 12),
                            Qt::AlignRight | Qt::AlignVCenter,
                            QString("H%1").arg(dp.entropy, 0, 'f', 1));

                // Top-1 token + probability
                QFont tf("monospace", 9);
                tf.setBold(true);
                p->setFont(tf);
                p->setPen(matched ? QColor("#6ee7b7") : QColor("#e2e8f0"));
                const QString tokElided = p->fontMetrics().elidedText(dp.topTok, Qt::ElideRight, int(cr.width() - 36));
                p->drawText(QRectF(cr.left() + 5, cr.top() + 16, cr.width() - 32, 14),
                            Qt::AlignLeft | Qt::AlignVCenter, tokElided);
                p->setFont(sf);
                p->setPen(QColor("#94a3b8"));
                p->drawText(QRectF(cr.left() + 5, cr.top() + 16, cr.width() - 10, 14),
                            Qt::AlignRight | Qt::AlignVCenter,
                            QString("%1%").arg(int(std::round(dp.topProb * 100.f))));

                // Probability bar
                const double barY = cr.top() + 32.0;
                const double barW = cr.width() - 10.0;
                p->setPen(Qt::NoPen);
                p->setBrush(QColor("#182130"));
                p->drawRect(QRectF(cr.left() + 5, barY, barW, 3.0));
                p->setBrush(dCols[static_cast<std::size_t>(d)]);
                p->drawRect(QRectF(cr.left() + 5, barY, std::max(2.0, barW * std::clamp(double(dp.topProb), 0.0, 1.0)), 3.0));

                // Alt #2 token if room
                if (cr.height() >= 48.0 && !dp.altTok.isEmpty()) {
                    p->setFont(sf);
                    p->setPen(QColor("#64748b"));
                    const QString altElided = p->fontMetrics().elidedText(
                        QString("%1 %2%").arg(dp.altTok).arg(int(std::round(dp.altProb * 100.f))),
                        Qt::ElideRight, int(cr.width() - 10));
                    p->drawText(QRectF(cr.left() + 5, barY + 5, cr.width() - 10, 12),
                                Qt::AlignLeft | Qt::AlignVCenter, altElided);
                }
            }
        }

        // Rolling convergence-depth sparkline along bottom of lens panel
        if (!m_convHistory.empty()) {
            const QRectF spRect(lensRect.left() + 8.0, lensRect.bottom() - sparkH - 4.0, lensRect.width() - 16.0, sparkH);
            const double bw = spRect.width() / double(kMaxConvHistory);
            const int nC = static_cast<int>(m_convHistory.size());
            p->setPen(Qt::NoPen);
            for (int i = 0; i < nC; ++i) {
                const int c = std::clamp(m_convHistory[static_cast<std::size_t>(i)], 0, 3);
                const double frac = (c == 0) ? 1.0 : (c == 1 ? 0.74 : (c == 2 ? 0.50 : 0.28));
                const double bh = spRect.height() * frac;
                QColor cc = cCols[static_cast<std::size_t>(c)];
                cc.setAlphaF(0.35 + 0.65 * (double(i + 1) / double(nC)));
                p->setBrush(cc);
                p->drawRect(QRectF(spRect.left() + i * bw + 0.4, spRect.bottom() - bh, std::max(1.2, bw - 1.0), bh));
            }
        }
    }

    // ── 2. Bottom-Left: Top-32 Causal Fisher Spectrum (or 64-Bin Activation Fallback) ───────────────
    {
        const QRectF plot(specRect.left() + 8, specRect.top() + 22, specRect.width() - 16, specRect.height() - 28);
        p->setPen(Qt::NoPen);
        if (showLens && m_lens) {
            const int nc = std::min(32, m_lens->n_comp);
            const double bw = plot.width() / double(nc);
            for (int b = 0; b < nc; ++b) {
                const double v = std::clamp(double(m_causalSpec[static_cast<std::size_t>(b)]), 0.03, 1.0);
                const double h = v * plot.height();
                QColor bc = nuBarColor(m_lens->meanNu[static_cast<std::size_t>(b)]);
                bc.setAlphaF(0.34 + 0.64 * v);
                p->setBrush(bc);
                p->drawRect(QRectF(plot.left() + b * bw + 1.0, plot.bottom() - h, std::max(2.0, bw - 2.2), h));
            }
        } else {
            float smax = 1.0f;
            for (float v : m_spectrum) smax = std::max(smax, v);
            const double bw = plot.width() / 64.0;
            for (int b = 0; b < 64; ++b) {
                const double h = std::clamp(double(m_spectrum[static_cast<std::size_t>(b)]) / double(smax), 0.02, 1.0) * plot.height();
                QColor bc = m_accent;
                bc.setAlphaF(0.32 + 0.62 * (h / std::max(1.0, plot.height())));
                p->setBrush(bc);
                p->drawRect(QRectF(plot.left() + b * bw + 0.5, plot.bottom() - h, std::max(1.0, bw - 1.4), h));
            }
        }
    }

    // ── 3. Right Full-Height: Real Interactive 3D Surprisal & Latent Sphere ────────────────────────
    {
        p->save();
        p->setClipRect(sphereRect.adjusted(1, 20, -1, -1));

        const double cx = sphereRect.center().x();
        const double cy = sphereRect.center().y() + 8.0;
        const double rad = 0.43 * std::min(sphereRect.width(), sphereRect.height() - 24.0);

        // Subtle volumetric interior sphere glow
        QRadialGradient halo(QPointF(cx - rad * 0.22, cy - rad * 0.22), rad * 1.15);
        QColor cIn = m_accent;
        cIn.setAlphaF(0.11);
        QColor cMid = m_accent;
        cMid.setAlphaF(0.03);
        halo.setColorAt(0.0, cIn);
        halo.setColorAt(0.65, cMid);
        halo.setColorAt(1.0, QColor(0, 0, 0, 0));
        p->setPen(Qt::NoPen);
        p->setBrush(halo);
        p->drawEllipse(QPointF(cx, cy), rad * 1.04, rad * 1.04);

        // Outer sphere silhouette rim
        QColor rimCol = m_accent;
        rimCol.setAlphaF(0.38);
        p->setPen(QPen(rimCol, 1.2));
        p->setBrush(Qt::NoBrush);
        p->drawEllipse(QPointF(cx, cy), rad * 0.96, rad * 0.90);

        // 3D Latitude & Longitude Wireframe Mesh (depth-shaded front vs back!)
        constexpr int kSegs = 56;
        constexpr int kLatBands = 6;
        constexpr int kLonBands = 7;

        auto draw3DCurve = [&](auto pointFn, bool isEquator) {
            QPointF prevPt;
            double prevDepth = 0.0;
            bool hasPrev = false;
            for (int i = 0; i <= kSegs; ++i) {
                const double t = (2.0 * kPi * double(i)) / double(kSegs);
                const Vec3 r3 = rotate3(pointFn(t), m_yaw, m_pitch);
                QPointF pt;
                double depth = 0.0;
                if (project3(cx, cy, rad, r3, pt, depth)) {
                    if (hasPrev) {
                        const double avgZ = 0.5 * ((prevDepth - 2.7) + (depth - 2.7));  // -1 (front) .. +1 (back)
                        const double frontness = std::clamp(0.5 - 0.5 * avgZ, 0.0, 1.0);
                        QColor wire = isEquator ? m_accent : QColor("#64748b");
                        wire.setAlphaF(isEquator ? (0.14 + 0.34 * frontness) : (0.06 + 0.22 * frontness));
                        p->setPen(QPen(wire, isEquator ? 1.15 : 0.85));
                        p->drawLine(prevPt, pt);
                    }
                    prevPt = pt;
                    prevDepth = depth;
                    hasPrev = true;
                } else {
                    hasPrev = false;
                }
            }
        };

        // Latitude rings
        for (int b = 1; b < kLatBands; ++b) {
            const double phi = -0.5 * kPi + (kPi * double(b)) / double(kLatBands);
            const double rr = std::cos(phi);
            const double yy = std::sin(phi);
            const bool eq = (b * 2 == kLatBands);
            draw3DCurve([rr, yy](double th) -> Vec3 { return {rr * std::cos(th), yy, rr * std::sin(th)}; }, eq);
        }
        // Longitude meridians
        for (int b = 0; b < kLonBands; ++b) {
            const double lon = (kPi * double(b)) / double(kLonBands);
            const double cl = std::cos(lon), sl = std::sin(lon);
            draw3DCurve([cl, sl](double th) -> Vec3 {
                const double rr = std::sin(th);
                return {rr * cl, std::cos(th), rr * sl};
            }, false);
        }

        // Subtle 3D internal origin axes (X, Y, Z)
        const std::array<Vec3, 3> axes = {{{0.95, 0, 0}, {0, 0.95, 0}, {0, 0, 0.95}}};
        for (const Vec3 &ax : axes) {
            QPointF p0, p1;
            double d0 = 0.0, d1 = 0.0;
            if (project3(cx, cy, rad, rotate3({-ax.x, -ax.y, -ax.z}, m_yaw, m_pitch), p0, d0) &&
                project3(cx, cy, rad, rotate3(ax, m_yaw, m_pitch), p1, d1)) {
                p->setPen(QPen(QColor(148, 163, 184, 34), 0.8, Qt::DashLine));
                p->drawLine(p0, p1);
            }
        }

        // Depth-sorted 3D Latent & Surprisal Trajectory Ribbon + Glowing Nodes
        const int N = static_cast<int>(m_history.size());
        if (N >= 2) {
            struct ProjNode {
                int idx;
                QPointF pt;
                double depth;
                float drift;
                float vel;
            };
            std::vector<ProjNode> pts;
            pts.reserve(static_cast<std::size_t>(N));
            for (int i = 0; i < N; ++i) {
                const Sample &s = m_history[static_cast<std::size_t>(i)];
                const Vec3 r3 = rotate3({double(s.x), double(s.y), double(s.z)}, m_yaw, m_pitch);
                QPointF pt;
                double depth = 0.0;
                if (project3(cx, cy, rad, r3, pt, depth)) {
                    pts.push_back({i, pt, depth, s.drift, s.vel});
                }
            }

            // Draw continuous 3D ribbon segments colored by loop drift / velocity + depth fade
            for (std::size_t i = 1; i < pts.size(); ++i) {
                const auto &a = pts[i - 1];
                const auto &b = pts[i];
                const double age = double(b.idx) / double(std::max(1, N - 1));
                const double front = std::clamp(1.30 - 0.28 * b.depth, 0.28, 1.0);
                const double heat = std::clamp(double(b.drift) * 1.25 + double(b.vel) * 0.09, 0.0, 1.0);
                QColor base = lerpColor(QColor("#38bdf8"), QColor("#c084fc"), age);
                QColor col = lerpColor(base, QColor("#f59e0b"), heat);
                col.setAlphaF(std::clamp((0.16 + 0.82 * age * age) * front, 0.10, 0.96));
                p->setPen(QPen(col, 1.15 + 1.85 * age * front, Qt::SolidLine, Qt::RoundCap));
                p->drawLine(a.pt, b.pt);
            }

            // Depth-sort nodes (back-to-front) and draw glowing surprisal beads
            std::vector<ProjNode> sorted = pts;
            std::sort(sorted.begin(), sorted.end(), [](const ProjNode &a, const ProjNode &b) {
                return a.depth > b.depth;
            });
            p->setPen(Qt::NoPen);
            for (const auto &nd : sorted) {
                const double age = double(nd.idx) / double(std::max(1, N - 1));
                if (age < 0.12 && (nd.idx % 3 != 0))
                    continue;
                const double front = std::clamp(1.30 - 0.28 * nd.depth, 0.30, 1.0);
                const double heat = std::clamp(double(nd.drift) * 1.25 + double(nd.vel) * 0.09, 0.0, 1.0);
                const double nr = (1.6 + 2.8 * std::clamp(double(nd.vel) / 5.5, 0.0, 1.0)) * (0.58 + 0.65 * front);
                QColor base = lerpColor(QColor("#38bdf8"), QColor("#c084fc"), age);
                QColor c = lerpColor(base, QColor("#fbbf24"), heat);
                if (nd.idx == N - 1) {
                    // Glowing active frontier beacon
                    QColor glow = c;
                    glow.setAlphaF(0.36);
                    p->setBrush(glow);
                    p->drawEllipse(nd.pt, nr * 3.4, nr * 3.4);
                    p->setBrush(QColor("#ffffff"));
                    p->drawEllipse(nd.pt, std::max(3.4, nr * 1.2), std::max(3.4, nr * 1.2));
                } else {
                    c.setAlphaF(std::clamp((0.20 + 0.74 * age) * front, 0.12, 0.94));
                    p->setBrush(c);
                    p->drawEllipse(nd.pt, nr, nr);
                }
            }
        } else {
            // Subtle center reticle when idle
            QPointF o;
            double od = 0.0;
            if (project3(cx, cy, rad, {0, 0, 0}, o, od)) {
                QColor oc = m_accent;
                oc.setAlphaF(0.55);
                p->setPen(Qt::NoPen);
                p->setBrush(oc);
                p->drawEllipse(o, 2.8, 2.8);
            }
        }

        // Bottom-right camera hint inside sphere panel
        QFont cf("monospace", 8);
        p->setFont(cf);
        p->setPen(QColor("#526072"));
        p->drawText(QRectF(sphereRect.left() + 8, sphereRect.bottom() - 18, sphereRect.width() - 16, 14),
                    Qt::AlignRight | Qt::AlignVCenter,
                    QString("DBL-CLICK RESET  ·  YAW %1°").arg(int(std::fmod(m_yaw * 180.0 / kPi + 360.0, 360.0))));

        p->restore();
    }
}
