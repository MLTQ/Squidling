#include "tap_scope.h"
#include "token_decoder.h"

#include <QClipboard>
#include <QGuiApplication>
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
#include <cmath>
#include <cstring>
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

inline QColor lerpColor(const QColor &a, const QColor &b, double t) {
    t = std::clamp(t, 0.0, 1.0);
    return QColor::fromRgbF(a.redF() + (b.redF() - a.redF()) * t,
                            a.greenF() + (b.greenF() - a.greenF()) * t,
                            a.blueF() + (b.blueF() - a.blueF()) * t,
                            a.alphaF() + (b.alphaF() - a.alphaF()) * t);
}

}  // namespace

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
    m_prevFinal.clear();
    m_curX = m_curY = m_curZ = 0.f;
    m_dirX = m_dirY = 0.f;
    m_dirZ = 1.f;
    m_prevPos = -1;
    m_tokPerSec = 0.0;
    m_specRatio = 0.0;
    m_loopDrift = 0.0;
    m_latentVelocity = 0.0;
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

    const std::uint16_t *fin = bf + std::size_t(nt - 1) * H;
    if (static_cast<int>(m_prevFinal.size()) != H)
        m_prevFinal.assign(static_cast<std::size_t>(H), 0.f);

    double diff_ss = 0.0;
    double dx = 0.0, dy = 0.0, dz = 0.0;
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
            // Project step delta dv into 3D unit-sphere direction (smooth continuous trajectory!)
            const int mod = c % 3;
            const float sgn = ((c / 3) & 1) ? -1.f : 1.f;
            if (mod == 0) dx += double(sgn * dv);
            else if (mod == 1) dy += double(sgn * dv);
            else dz += double(sgn * dv);
        }
        const float rms_b = static_cast<float>(std::sqrt(bs / std::max(1, c1 - c0)));
        m_spectrum[static_cast<std::size_t>(b)] = 0.45f * m_spectrum[static_cast<std::size_t>(b)] + 0.55f * rms_b;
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
    const double waveH = (height() - 3 * pad) * 0.56;
    const double sphereH = (height() - 3 * pad) * 0.62;
    const QRectF waveRect(pad, pad, leftW, waveH);
    const QRectF specRect(pad, waveRect.bottom() + pad, leftW, std::max(60.0, height() - waveRect.bottom() - 2 * pad));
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
    drawPanel(specRect, "ACTIVATION SPECTRUM  [64 BINS / 2304 CH]");
    drawPanel(sphereRect, "3D SURPRISAL & LATENT SPHERE  [DRAG TO ORBIT]");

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

    // ── 2. Bottom-Left: 64-Bin Activation Spectrum ─────────────────────────────────────────────────
    {
        const QRectF plot(specRect.left() + 8, specRect.top() + 22, specRect.width() - 16, specRect.height() - 30);
        float smax = 1.0f;
        for (float v : m_spectrum) smax = std::max(smax, v);
        const double bw = plot.width() / 64.0;
        p->setPen(Qt::NoPen);
        for (int b = 0; b < 64; ++b) {
            const double h = std::clamp(double(m_spectrum[static_cast<std::size_t>(b)]) / double(smax), 0.02, 1.0) * plot.height();
            QColor bc = m_accent;
            bc.setAlphaF(0.32 + 0.62 * (h / std::max(1.0, plot.height())));
            p->setBrush(bc);
            p->drawRect(QRectF(plot.left() + b * bw + 0.5, plot.bottom() - h, std::max(1.0, bw - 1.4), h));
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
