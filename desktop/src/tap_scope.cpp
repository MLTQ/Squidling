#include "tap_scope.h"

#include <QPainter>
#include <QPainterPath>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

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

inline float bf16_to_f32(std::uint16_t b) {
    std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

}  // namespace

TapScopeItem::TapScopeItem(QQuickItem *parent) : QQuickPaintedItem(parent) {
    setAntialiasing(true);
    setOpaquePainting(true);
    m_repaintTimer.setInterval(33);  // ~30 FPS bounded repaint
    connect(&m_repaintTimer, &QTimer::timeout, this, [this] {
        if (m_dirty) {
            m_dirty = false;
            update();
            emit telemetryChanged();
        }
    });
    m_repaintTimer.start();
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
    m_prevFinal.clear();
    m_tokPerSec = 0.0;
    m_specRatio = 0.0;
    m_loopDrift = 0.0;
    m_latentVelocity = 0.0;
    update();
    emit telemetryChanged();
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
    for (int iter = 0; iter < 32; ++iter) {
        const ssize_t n = ::recv(m_fd, buf, sizeof(buf), MSG_DONTWAIT);
        if (n <= 0)
            break;
        handlePacket(buf, static_cast<std::size_t>(n));
    }
}

void TapScopeItem::handlePacket(const std::uint8_t *data, std::size_t len) {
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
        m_dirty = true;
        return;
    }
    m_phase = (hdr.phase == 0) ? "prefill" : "decode";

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

    // Cosine loop drift between Tap 1 and Tap 2 (mid-stack recurrence evolution)
    if (nt >= 3) {
        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        const std::uint16_t *r1 = bf + std::size_t(1) * H;
        const std::uint16_t *r2 = bf + std::size_t(2) * H;
        for (int c = 0; c < H; ++c) {
            const float a = bf16_to_f32(r1[c]);
            const float b = bf16_to_f32(r2[c]);
            dot += double(a) * double(b);
            n1 += double(a) * double(a);
            n2 += double(b) * double(b);
        }
        const double cos12 = dot / (std::sqrt(n1 * n2) + 1e-9);
        s.drift = static_cast<float>(std::clamp(1.0 - cos12, 0.0, 2.0));
        m_loopDrift = s.drift;
    }

    // Final tap spectrum (64 bins) + latent velocity + deterministic 3D projection
    const std::uint16_t *fin = bf + std::size_t(nt - 1) * H;
    if (static_cast<int>(m_prevFinal.size()) != H)
        m_prevFinal.assign(static_cast<std::size_t>(H), 0.f);

    double diff_ss = 0.0;
    double px = 0.0, py = 0.0, pz = 0.0;
    const int bin_w = std::max(1, H / 64);
    for (int b = 0; b < 64; ++b) {
        double bs = 0.0;
        const int c0 = b * bin_w;
        const int c1 = std::min(H, c0 + bin_w);
        for (int c = c0; c < c1; ++c) {
            const float v = bf16_to_f32(fin[c]);
            bs += double(v) * double(v);
            const float dv = v - m_prevFinal[static_cast<std::size_t>(c)];
            diff_ss += double(dv) * double(dv);
            m_prevFinal[static_cast<std::size_t>(c)] = v;
            // Fixed orthogonal projection into 3D phase space
            const int mod = c % 3;
            const float sgn = ((c / 3) & 1) ? -1.f : 1.f;
            if (mod == 0) px += double(sgn * v);
            else if (mod == 1) py += double(sgn * v);
            else pz += double(sgn * v);
        }
        const float rms_b = static_cast<float>(std::sqrt(bs / std::max(1, c1 - c0)));
        m_spectrum[static_cast<std::size_t>(b)] = 0.45f * m_spectrum[static_cast<std::size_t>(b)] + 0.55f * rms_b;
    }
    const double pnorm = std::sqrt(px * px + py * py + pz * pz) + 1e-6;
    s.px = static_cast<float>(px / pnorm);
    s.py = static_cast<float>(py / pnorm);
    s.pz = static_cast<float>(pz / pnorm);
    s.vel = static_cast<float>(std::sqrt(diff_ss / std::max(1, H)));
    m_latentVelocity = s.vel;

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
    m_dirty = true;
}

void TapScopeItem::paint(QPainter *p) {
    const QRectF bounds(0, 0, width(), height());
    p->fillRect(bounds, QColor("#0c0f14"));

    const double pad = 12.0;
    const double topH = (height() - 3 * pad) * 0.54;
    const QRectF waveRect(pad, pad, width() - 2 * pad, topH);
    const double botY = waveRect.bottom() + pad;
    const double botH = std::max(60.0, height() - botY - pad);
    const double specW = (width() - 3 * pad) * 0.58;
    const QRectF specRect(pad, botY, specW, botH);
    const QRectF phaseRect(specRect.right() + pad, botY, width() - specRect.right() - 2 * pad, botH);

    auto drawPanel = [&](const QRectF &r, const QString &title) {
        p->setPen(QPen(QColor("#1e2631"), 1.0));
        p->setBrush(QColor("#10141b"));
        p->drawRect(r);
        // Subtle technical graticule
        p->setPen(QPen(QColor(34, 43, 56, 130), 1.0, Qt::DotLine));
        for (int g = 1; g < 4; ++g) {
            const double gy = r.top() + 20.0 + (r.height() - 26.0) * (g / 4.0);
            p->drawLine(QPointF(r.left() + 6, gy), QPointF(r.right() - 6, gy));
        }
        QFont f("monospace", 8);
        f.setBold(true);
        p->setFont(f);
        p->setPen(QColor("#7d8b9e"));
        p->drawText(QRectF(r.left() + 8, r.top() + 4, r.width() - 16, 16), Qt::AlignLeft | Qt::AlignVCenter, title);
    };

    drawPanel(waveRect, "4-DEPTH RESIDUAL TAP RMS  [T0 ENTRY · T1 P1 · T2 P2 · T3 FINAL]");
    drawPanel(specRect, "FINAL TAP ACTIVATION SPECTRUM  [64 BINS / 2304 CH]");
    drawPanel(phaseRect, "LATENT PHASE ATTRACTOR  [ORTHOGONAL 3D PROJ]");

    // 1. Waveform traces
    if (m_history.size() >= 2) {
        float vmax = 1.5f;
        for (const Sample &s : m_history) {
            for (float r : s.rms) vmax = std::max(vmax, r);
        }
        vmax *= 1.15f;

        const std::array<QColor, 4> cols = {
            QColor("#60a5fa"),  // T0 entry
            m_accent,           // T1 pass 1 (Omarchy accent)
            QColor("#c084fc"),  // T2 pass 2
            QColor("#34d399"),  // T3 final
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
            p->setPen(QPen(cols[t], t == 3 ? 1.8 : 1.3));
            p->setBrush(Qt::NoBrush);
            p->drawPath(path);
        }
        // Legend on top-right of wave panel
        QFont lf("monospace", 8);
        p->setFont(lf);
        const auto &last = m_history.back();
        const QString leg = QString("T0:%1  T1:%2  T2:%3  T3:%4")
                                .arg(last.rms[0], 0, 'f', 2)
                                .arg(last.rms[1], 0, 'f', 2)
                                .arg(last.rms[2], 0, 'f', 2)
                                .arg(last.rms[3], 0, 'f', 2);
        p->setPen(QColor("#94a3b8"));
        p->drawText(QRectF(waveRect.left() + 8, waveRect.top() + 4, waveRect.width() - 16, 16),
                    Qt::AlignRight | Qt::AlignVCenter, leg);
    } else {
        QFont f("monospace", 9);
        p->setFont(f);
        p->setPen(QColor("#526072"));
        p->drawText(waveRect, Qt::AlignCenter,
                    QString("LISTENING ON %1 — WAITING FOR LIVE DECODE PACKETS").arg(m_socketPath));
    }

    // 2. 64-bin spectrum bars
    {
        const QRectF plot(specRect.left() + 8, specRect.top() + 22, specRect.width() - 16, specRect.height() - 30);
        float smax = 1.0f;
        for (float v : m_spectrum) smax = std::max(smax, v);
        const double bw = plot.width() / 64.0;
        p->setPen(Qt::NoPen);
        for (int b = 0; b < 64; ++b) {
            const double h = std::clamp(double(m_spectrum[static_cast<std::size_t>(b)]) / double(smax), 0.02, 1.0) * plot.height();
            QColor bc = m_accent;
            bc.setAlphaF(0.35 + 0.60 * (h / std::max(1.0, plot.height())));
            p->setBrush(bc);
            p->drawRect(QRectF(plot.left() + b * bw + 0.5, plot.bottom() - h, std::max(1.0, bw - 1.5), h));
        }
    }

    // 3. Latent 3D->2D Phase Attractor trail
    {
        const QRectF plot(phaseRect.left() + 10, phaseRect.top() + 24, phaseRect.width() - 20, phaseRect.height() - 34);
        const QPointF ctr = plot.center();
        const double rad = 0.44 * std::min(plot.width(), plot.height());
        p->setPen(QPen(QColor("#243041"), 1.0));
        p->setBrush(Qt::NoBrush);
        p->drawEllipse(ctr, rad, rad);
        p->drawLine(QPointF(ctr.x() - rad, ctr.y()), QPointF(ctr.x() + rad, ctr.y()));
        p->drawLine(QPointF(ctr.x(), ctr.y() - rad), QPointF(ctr.x(), ctr.y() + rad));

        const int N = static_cast<int>(m_history.size());
        if (N >= 2) {
            for (int i = 1; i < N; ++i) {
                const Sample &a = m_history[static_cast<std::size_t>(i - 1)];
                const Sample &b = m_history[static_cast<std::size_t>(i)];
                const double age = double(i) / double(N);
                QColor lc = m_accent;
                lc.setAlphaF(0.12 + 0.85 * age * age);
                p->setPen(QPen(lc, 1.0 + 1.2 * age));
                const QPointF pa(ctr.x() + (a.px + 0.35 * a.pz) * rad, ctr.y() - (a.py - 0.25 * a.pz) * rad);
                const QPointF pb(ctr.x() + (b.px + 0.35 * b.pz) * rad, ctr.y() - (b.py - 0.25 * b.pz) * rad);
                p->drawLine(pa, pb);
            }
            const Sample &last = m_history.back();
            const QPointF tip(ctr.x() + (last.px + 0.35 * last.pz) * rad, ctr.y() - (last.py - 0.25 * last.pz) * rad);
            p->setPen(Qt::NoPen);
            p->setBrush(QColor("#ffffff"));
            p->drawEllipse(tip, 3.2, 3.2);
        }
    }
}
