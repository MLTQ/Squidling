#include "lens_widget.h"
#include "tap_scope.h"

#include <QHoverEvent>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QWheelEvent>

#include <algorithm>
#include <array>
#include <cmath>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
};

inline Vec3 rot3(const Vec3 &v, double yaw, double pitch) {
    const double sy = std::sin(yaw), cy = std::cos(yaw);
    const double yx = v.x * cy - v.z * sy;
    const double yy = v.y;
    const double yz = v.x * sy + v.z * cy;
    const double sx = std::sin(pitch), cx = std::cos(pitch);
    return {yx, yy * cx - yz * sx, yy * sx + yz * cx};
}

inline bool proj3(double cx, double cy, double rad, const Vec3 &p, QPointF &out, double &depthOut) {
    const double depth = p.z + 2.8;
    if (depth <= 0.2) return false;
    const double scale = (rad * 2.35) / depth;
    out = QPointF(cx + p.x * scale, cy + p.y * scale * 0.92);
    depthOut = depth;
    return true;
}

inline QColor lerpCol(const QColor &a, const QColor &b, double t) {
    t = std::clamp(t, 0.0, 1.0);
    return QColor::fromRgbF(a.redF() + (b.redF() - a.redF()) * t,
                            a.greenF() + (b.greenF() - a.greenF()) * t,
                            a.blueF() + (b.blueF() - a.blueF()) * t,
                            a.alphaF() + (b.alphaF() - a.alphaF()) * t);
}

inline QColor nuColor(float nu) {
    if (nu >= 0.55f) return QColor("#2de2e6");
    if (nu >= 0.30f) return QColor("#f59e0b");
    return QColor("#a855f7");
}

}  // namespace

LensWidgetItem::LensWidgetItem(QQuickItem *parent) : QQuickPaintedItem(parent) {
    setAntialiasing(true);
    setOpaquePainting(true);
    setAcceptHoverEvents(true);
    setAcceptedMouseButtons(Qt::LeftButton);

    m_timer.setInterval(40);  // 25 FPS smooth live redraw
    connect(&m_timer, &QTimer::timeout, this, [this] {
        if (!isVisible())
            return;
        if (is3DWidget() && !m_dragging) {
            const double rate = (m_widgetType == "flow_volume") ? 0.0025
                              : ((m_source && m_source->phase() == "decode") ? 0.009 : 0.0035);
            m_yaw += rate;
            if (m_yaw > 2.0 * kPi) m_yaw -= 2.0 * kPi;
        }
        update();
    });
    m_timer.start();
}

bool LensWidgetItem::is3DWidget() const {
    return m_widgetType == "phase_portrait" || m_widgetType == "word_space" || m_widgetType == "flow_volume";
}

void LensWidgetItem::setSource(TapScopeItem *src) {
    if (m_source.data() == src) return;
    m_source = src;
    update();
    emit sourceChanged();
}

void LensWidgetItem::setWidgetType(const QString &t) {
    if (m_widgetType == t) return;
    m_widgetType = t;
    m_hoverBar = -1;
    m_zoom = 1.0;
    if (t == "flow_volume") {
        m_yaw = -0.62;
        m_pitch = 0.52;
    } else {
        m_yaw = 0.62;
        m_pitch = 0.36;
    }
    update();
    emit widgetTypeChanged();
}

void LensWidgetItem::setAccentColor(const QColor &c) {
    if (m_accent == c) return;
    m_accent = c;
    update();
    emit accentColorChanged();
}

void LensWidgetItem::hoverMoveEvent(QHoverEvent *event) {
    if (m_widgetType == "causal_spectrum") {
        const double plotL = 10.0;
        const double plotW = std::max(1.0, width() - 20.0);
        const double rx = (event->position().x() - plotL) / plotW;
        const int idx = (rx >= 0.0 && rx < 1.0) ? std::clamp(int(rx * 32.0), 0, 31) : -1;
        if (idx != m_hoverBar) {
            m_hoverBar = idx;
            update();
        }
    }
    event->accept();
}

void LensWidgetItem::hoverLeaveEvent(QHoverEvent *event) {
    if (m_hoverBar != -1) {
        m_hoverBar = -1;
        update();
    }
    event->accept();
}

void LensWidgetItem::mousePressEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton) {
        if (is3DWidget()) {
            m_dragging = true;
            m_lastMouse = event->position();
            event->accept();
            return;
        }
        if (m_widgetType == "steering_dla" && m_source) {
            const auto &st = m_source->lensMeta().steering;
            if (!st.empty() && event->position().y() <= 30.0) {
                const double tabW = (width() - 16.0) / double(st.size());
                const int idx = std::clamp(int((event->position().x() - 8.0) / std::max(1.0, tabW)),
                                           0, int(st.size()) - 1);
                m_selectedSteer = idx;
                update();
                event->accept();
                return;
            }
        }
    }
    event->ignore();
}

void LensWidgetItem::mouseMoveEvent(QMouseEvent *event) {
    if (m_dragging && is3DWidget()) {
        const QPointF d = event->position() - m_lastMouse;
        m_lastMouse = event->position();
        m_yaw += d.x() * 0.011;
        m_pitch = std::clamp(m_pitch + d.y() * 0.009, -1.25, 1.25);
        update();
        event->accept();
        return;
    }
    event->ignore();
}

void LensWidgetItem::mouseReleaseEvent(QMouseEvent *event) {
    if (m_dragging) {
        m_dragging = false;
        event->accept();
        return;
    }
    event->ignore();
}

void LensWidgetItem::mouseDoubleClickEvent(QMouseEvent *event) {
    if (is3DWidget()) {
        m_yaw = (m_widgetType == "flow_volume") ? -0.62 : 0.62;
        m_pitch = (m_widgetType == "flow_volume") ? 0.52 : 0.36;
        m_zoom = 1.0;
        update();
        event->accept();
        return;
    }
    event->ignore();
}

void LensWidgetItem::wheelEvent(QWheelEvent *event) {
    if (is3DWidget()) {
        const double dy = event->angleDelta().y();
        m_zoom = std::clamp(m_zoom * (dy > 0 ? 1.10 : 0.91), 0.55, 2.4);
        update();
        event->accept();
        return;
    }
    event->ignore();
}

void LensWidgetItem::paint(QPainter *p) {
    p->fillRect(QRectF(0, 0, width(), height()), QColor("#0b0f16"));
    const TapScopeItem *src = m_source.data();
    if (!src) return;

    if (m_widgetType == "word_space") paintWordSpace(p, src);
    else if (m_widgetType == "flow_volume") paintFlowVolume(p, src);
    else if (m_widgetType == "logit_race") paintLogitRace(p, src);
    else if (m_widgetType == "poincare_disk") paintPoincareDisk(p, src);
    else if (m_widgetType == "depth_matrix") paintDepthMatrix(p, src);
    else if (m_widgetType == "causal_spectrum") paintCausalSpectrum(p, src);
    else if (m_widgetType == "attractor_monitor") paintAttractorMonitor(p, src);
    else if (m_widgetType == "loop_anatomy") paintLoopAnatomy(p, src);
    else if (m_widgetType == "phase_portrait") paintPhasePortrait(p, src);
    else if (m_widgetType == "steering_dla") paintSteeringDla(p, src);
    else if (m_widgetType == "residual_flow") paintResidualFlow(p, src);
}

// ── 0a. 3D Embedded Word Space Cloud + Live D0->D3 & Token Trajectory Path (Lens space.js) ────────
void LensWidgetItem::paintWordSpace(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const double cx = W * 0.5, cy = H * 0.5;
    const double rad = 0.43 * std::min(W, H) * m_zoom;

    // Deep-space radial glow
    QRadialGradient bg(QPointF(cx, cy), std::max(W, H) * 0.6);
    bg.setColorAt(0.0, QColor(14, 34, 54, 110));
    bg.setColorAt(1.0, QColor(6, 10, 16, 255));
    p->fillRect(QRectF(0, 0, W, H), bg);

    // Subtle 3D bounding meridian rings
    p->setPen(QPen(QColor(45, 226, 230, 34), 1.0));
    p->setBrush(Qt::NoBrush);
    p->drawEllipse(QPointF(cx, cy), rad * 0.96, rad * 0.90);

    // 1. Project & depth-sort embedded vocabulary word anchors from Inkling-2-Mini's W_top
    const auto &anchors = src->wordAnchors();
    struct ProjWord {
        const TapScopeItem::WordAnchor *a;
        QPointF pt;
        double depth;
    };
    std::vector<ProjWord> words;
    words.reserve(anchors.size());
    for (const auto &wa : anchors) {
        QPointF pt;
        double d = 0.0;
        if (proj3(cx, cy, rad, rot3({wa.x, wa.y, wa.z}, m_yaw, m_pitch), pt, d))
            words.push_back({&wa, pt, d});
    }
    std::sort(words.begin(), words.end(), [](const ProjWord &u, const ProjWord &v) { return u.depth > v.depth; });

    const std::array<QColor, 4> grpCols = {
        QColor("#a78bfa"),  // code/symbols
        QColor("#38bdf8"),  // words
        QColor("#fbbf24"),  // capitalized concepts
        QColor("#34d399"),  // numbers
    };
    QFont wf("monospace", 7);
    p->setFont(wf);
    const int nW = int(words.size());
    for (int i = 0; i < nW; ++i) {
        const auto &pw = words[static_cast<std::size_t>(i)];
        const double front = std::clamp(1.38 - 0.34 * pw.depth, 0.14, 1.0);
        QColor c = grpCols[static_cast<std::size_t>(std::clamp(pw.a->group, 0, 3))];
        c.setAlphaF(0.18 + 0.52 * front);
        p->setPen(Qt::NoPen);
        p->setBrush(c);
        const double rDot = 1.2 + 1.5 * front;
        p->drawEllipse(pw.pt, rDot, rDot);

        // Label foreground anchors cleanly without cluttering the back hemisphere
        if (front > 0.56 && (i % 2 == 0 || m_zoom > 1.25)) {
            QColor tc = c.lighter(120);
            tc.setAlphaF(0.24 + 0.56 * (front - 0.50));
            p->setPen(tc);
            p->drawText(QPointF(pw.pt.x() + 4.0, pw.pt.y() + 3.0), pw.a->tok);
        }
    }

    // 2. Live token-to-token path flying through embedded word space (D3 sequence)
    const auto &hist = src->depthHistory();
    if (!hist.empty()) {
        const int N = int(hist.size());
        QPointF prevPt;
        bool hasPrev = false;
        for (int i = 0; i < N; ++i) {
            const auto &ds = hist[static_cast<std::size_t>(i)];
            const auto &p3 = ds.depthPos[3];
            QPointF pt;
            double d = 0.0;
            if (proj3(cx, cy, rad, rot3({p3[0], p3[1], p3[2]}, m_yaw, m_pitch), pt, d)) {
                const double age = double(i + 1) / double(N);
                QColor col = lerpCol(QColor("#38bdf8"), QColor("#f59e0b"), std::clamp(double(ds.fisherKl) / 1.3, 0.0, 1.0));
                if (hasPrev) {
                    col.setAlphaF(0.18 + 0.78 * age * age);
                    p->setPen(QPen(col, 1.2 + 1.8 * age, Qt::SolidLine, Qt::RoundCap));
                    p->drawLine(prevPt, pt);
                }
                p->setPen(Qt::NoPen);
                col.setAlphaF(0.25 + 0.70 * age);
                p->setBrush(col);
                p->drawEllipse(pt, 1.8 + 1.8 * age, 1.8 + 1.8 * age);

                // Label the latest 5 visited tokens along the path
                if (i >= N - 5) {
                    QFont tf("monospace", 8);
                    tf.setBold(i == N - 1);
                    p->setFont(tf);
                    p->setPen(i == N - 1 ? QColor("#ffffff") : QColor(203, 213, 225, int(110 + 130 * age)));
                    p->drawText(QPointF(pt.x() + 5.0, pt.y() - 4.0), ds.preds[3].topTok);
                }
                prevPt = pt;
                hasPrev = true;
            } else {
                hasPrev = false;
            }
        }

        // 3. Current token's 4-Depth Loop Flight Arc (D0 -> D1 -> D2 -> D3 -> Target Word Anchor)
        const auto &cur = hist.back();
        const std::array<QColor, 4> dCols = {QColor("#60a5fa"), QColor("#2de2e6"), QColor("#c084fc"), QColor("#34d399")};
        const std::array<const char *, 4> dTag = {"D0", "D1", "D2", "D3"};
        QPointF prevD;
        bool hasD = false;
        QFont df("monospace", 7);
        df.setBold(true);
        p->setFont(df);
        for (int k = 0; k < 4; ++k) {
            const auto &dp = cur.depthPos[static_cast<std::size_t>(k)];
            QPointF pt;
            double d = 0.0;
            if (proj3(cx, cy, rad, rot3({dp[0], dp[1], dp[2]}, m_yaw, m_pitch), pt, d)) {
                if (hasD) {
                    p->setPen(QPen(dCols[static_cast<std::size_t>(k)], 2.2, Qt::SolidLine, Qt::RoundCap));
                    p->drawLine(prevD, pt);
                }
                p->setPen(Qt::NoPen);
                QColor glow = dCols[static_cast<std::size_t>(k)];
                glow.setAlphaF(0.32);
                p->setBrush(glow);
                p->drawEllipse(pt, k == 3 ? 9.0 : 5.5, k == 3 ? 9.0 : 5.5);
                p->setBrush(k == 3 ? QColor("#ffffff") : dCols[static_cast<std::size_t>(k)]);
                p->drawEllipse(pt, k == 3 ? 3.5 : 2.5, k == 3 ? 3.5 : 2.5);
                p->setPen(dCols[static_cast<std::size_t>(k)]);
                p->drawText(QPointF(pt.x() - 14.0, pt.y() + 12.0), dTag[static_cast<std::size_t>(k)]);
                prevD = pt;
                hasD = true;
            }
        }

        // Dashed vector from D3 to winning word's exact W_top anchor star
        QPointF tgtPt;
        double td = 0.0;
        if (hasD && proj3(cx, cy, rad, rot3({cur.targetPos[0], cur.targetPos[1], cur.targetPos[2]}, m_yaw, m_pitch), tgtPt, td)) {
            p->setPen(QPen(QColor(52, 211, 153, 180), 1.3, Qt::DashLine));
            p->drawLine(prevD, tgtPt);
            p->setPen(QPen(QColor("#34d399"), 1.2));
            p->setBrush(QColor(16, 185, 129, 70));
            p->drawEllipse(tgtPt, 5.0, 5.0);
            QFont sf("monospace", 8);
            sf.setBold(true);
            p->setFont(sf);
            p->setPen(QColor("#6ee7b7"));
            p->drawText(QPointF(tgtPt.x() + 7.0, tgtPt.y() + 3.0), "★ " + cur.preds[3].topTok);
        }
    } else if (anchors.empty()) {
        QFont mf("monospace", 9);
        p->setFont(mf);
        p->setPen(QColor("#526072"));
        p->drawText(QRectF(0, 0, W, H), Qt::AlignCenter, "BUILDING 3D EMBEDDED WORD CLOUD...");
    }

    QFont hf("monospace", 8);
    p->setFont(hf);
    p->setPen(QColor("#64748b"));
    p->drawText(QRectF(8, 5, W - 16, 14), Qt::AlignLeft | Qt::AlignVCenter,
                QString("%1 WORD ANCHORS · D0→D3 PATH").arg(anchors.size()));
    p->drawText(QRectF(8, H - 17, W - 16, 14), Qt::AlignRight | Qt::AlignVCenter,
                "DRAG ORBIT · SCROLL ZOOM · DBL-CLICK RESET");
}

// ── 0b. 3D Depth x Token Probability Flow Map / River (Lens volume.js) ─────────────────────────────
void LensWidgetItem::paintFlowVolume(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const double cx = W * 0.5, cy = H * 0.54;
    const double rad = 0.44 * std::min(W, H) * m_zoom;
    const auto &hist = src->depthHistory();

    QFont hf("monospace", 8);
    p->setFont(hf);
    p->setPen(QColor("#64748b"));
    p->drawText(QRectF(8, 5, W - 16, 14), Qt::AlignLeft | Qt::AlignVCenter,
                "3D DEPTH × TOKEN PROBABILITY TERRAIN  (HEIGHT = P_TOP1)");

    if (hist.size() < 2) {
        p->setPen(QColor("#526072"));
        p->drawText(QRectF(0, 0, W, H), Qt::AlignCenter, "AWAITING LIVE DECODE FLOW...");
        return;
    }

    const int maxT = std::min<int>(22, int(hist.size()));
    const int startT = int(hist.size()) - maxT;

    // Map grid (t in 0..maxT-1, d in 0..3) -> 3D world coords in [-0.85..0.85]
    auto gridPt = [&](int ti, int d, double prob) -> Vec3 {
        const double x = -0.78 + (double(d) / 3.0) * 1.56;
        const double z = -0.82 + (double(ti) / double(std::max(1, maxT - 1))) * 1.64;
        const double y = 0.36 - std::clamp(prob, 0.0, 1.0) * 0.86;  // Qt Y is down; higher prob rises UP
        return {x, y, z};
    };

    // Draw base floor grid at prob=0
    p->setPen(QPen(QColor(30, 44, 62, 120), 0.9));
    for (int d = 0; d < 4; ++d) {
        QPointF p0, p1;
        double d0, d1;
        if (proj3(cx, cy, rad, rot3(gridPt(0, d, 0.0), m_yaw, m_pitch), p0, d0) &&
            proj3(cx, cy, rad, rot3(gridPt(maxT - 1, d, 0.0), m_yaw, m_pitch), p1, d1)) {
            p->drawLine(p0, p1);
        }
    }

    // Build & depth-sort terrain quads (back-to-front painter's algorithm)
    struct Quad {
        QPolygonF poly;
        double depth;
        QColor fill;
        QColor stroke;
    };
    std::vector<Quad> quads;
    quads.reserve(std::size_t((maxT - 1) * 3));

    for (int ti = 0; ti < maxT - 1; ++ti) {
        const auto &s0 = hist[static_cast<std::size_t>(startT + ti)];
        const auto &s1 = hist[static_cast<std::size_t>(startT + ti + 1)];
        for (int d = 0; d < 3; ++d) {
            const double p00 = s0.preds[static_cast<std::size_t>(d)].topProb;
            const double p01 = s0.preds[static_cast<std::size_t>(d + 1)].topProb;
            const double p11 = s1.preds[static_cast<std::size_t>(d + 1)].topProb;
            const double p10 = s1.preds[static_cast<std::size_t>(d)].topProb;
            QPointF q00, q01, q11, q10;
            double z00, z01, z11, z10;
            if (!proj3(cx, cy, rad, rot3(gridPt(ti, d, p00), m_yaw, m_pitch), q00, z00)) continue;
            if (!proj3(cx, cy, rad, rot3(gridPt(ti, d + 1, p01), m_yaw, m_pitch), q01, z01)) continue;
            if (!proj3(cx, cy, rad, rot3(gridPt(ti + 1, d + 1, p11), m_yaw, m_pitch), q11, z11)) continue;
            if (!proj3(cx, cy, rad, rot3(gridPt(ti + 1, d, p10), m_yaw, m_pitch), q10, z10)) continue;

            const double avgP = 0.25 * (p00 + p01 + p11 + p10);
            const bool flipped = (s1.preds[static_cast<std::size_t>(d)].topId != s1.preds[static_cast<std::size_t>(d + 1)].topId);
            QColor base = flipped ? lerpCol(QColor("#3b1d5a"), QColor("#f59e0b"), avgP)
                                  : lerpCol(QColor("#0f2b46"), QColor("#2de2e6"), avgP);
            if (avgP > 0.78 && !flipped) base = lerpCol(base, QColor("#34d399"), (avgP - 0.78) / 0.22);
            QColor fill = base;
            fill.setAlphaF(0.28 + 0.44 * (double(ti + 1) / double(maxT)));
            QColor stroke = base.lighter(135);
            stroke.setAlphaF(0.45 + 0.45 * (double(ti + 1) / double(maxT)));

            QPolygonF poly;
            poly << q00 << q01 << q11 << q10;
            quads.push_back({poly, 0.25 * (z00 + z01 + z11 + z10), fill, stroke});
        }
    }

    std::sort(quads.begin(), quads.end(), [](const Quad &a, const Quad &b) { return a.depth > b.depth; });
    for (const auto &q : quads) {
        p->setPen(QPen(q.stroke, 0.9));
        p->setBrush(q.fill);
        p->drawPolygon(q.poly);
    }

    // Highlight front ridge (latest token D0..D3) with crisp token labels!
    const auto &latest = hist.back();
    const char *dLbls[4] = {"D0", "D1", "D2", "D3"};
    QPointF prevRidge;
    bool hasR = false;
    QFont lf("monospace", 8);
    lf.setBold(true);
    p->setFont(lf);
    for (int d = 0; d < 4; ++d) {
        const auto &dp = latest.preds[static_cast<std::size_t>(d)];
        QPointF pt;
        double zd = 0.0;
        if (proj3(cx, cy, rad, rot3(gridPt(maxT - 1, d, dp.topProb), m_yaw, m_pitch), pt, zd)) {
            if (hasR) {
                p->setPen(QPen(QColor("#ffffff"), 2.0));
                p->drawLine(prevRidge, pt);
            }
            p->setPen(Qt::NoPen);
            p->setBrush(QColor("#34d399"));
            p->drawEllipse(pt, 3.5, 3.5);
            p->setPen(QColor("#e2e8f0"));
            p->drawText(QPointF(pt.x() - 12.0, pt.y() - 8.0),
                        QString("%1:%2").arg(dLbls[d]).arg(dp.topTok));
            prevRidge = pt;
            hasR = true;
        }
    }

    p->setFont(hf);
    p->setPen(QColor("#64748b"));
    p->drawText(QRectF(8, H - 17, W - 16, 14), Qt::AlignLeft | Qt::AlignVCenter,
                "CYAN=LOCKED · AMBER=MIND-CHANGE FLIP · EMERALD=PEAK");
    p->drawText(QRectF(8, H - 17, W - 16, 14), Qt::AlignRight | Qt::AlignVCenter,
                "DRAG ORBIT · SCROLL ZOOM");
}

// ── 0c. 4-Depth Candidate Logit Race (Smooth Bezier Probability Streams D0 -> D3) ──────────────────
void LensWidgetItem::paintLogitRace(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const double padL = 34.0, padR = 92.0, padT = 26.0, padB = 24.0;
    const QRectF plot(padL, padT, std::max(80.0, W - padL - padR), std::max(50.0, H - padT - padB));

    const char *dLbls[4] = {"D0 · L5", "D1 · L11", "D2 · L17", "D3 · OUT"};
    const double xs[4] = {
        plot.left(),
        plot.left() + plot.width() / 3.0,
        plot.left() + (2.0 * plot.width()) / 3.0,
        plot.right(),
    };

    // Grid & depth columns
    QFont f("monospace", 8);
    p->setFont(f);
    for (int g = 0; g <= 4; ++g) {
        const double y = plot.bottom() - (g / 4.0) * plot.height();
        p->setPen(QPen(QColor(34, 44, 58, 120), 1.0, Qt::DotLine));
        p->drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y));
        p->setPen(QColor("#526072"));
        p->drawText(QRectF(2, y - 6, padL - 6, 12), Qt::AlignRight | Qt::AlignVCenter,
                    QString("%1%").arg(g * 25));
    }
    for (int d = 0; d < 4; ++d) {
        p->setPen(QPen(QColor(48, 62, 82, 130), 1.0));
        p->drawLine(QPointF(xs[d], plot.top()), QPointF(xs[d], plot.bottom()));
        p->setPen(d == 3 ? QColor("#34d399") : QColor("#94a3b8"));
        p->drawText(QRectF(xs[d] - 32, plot.bottom() + 4, 64, 14), Qt::AlignCenter, dLbls[d]);
    }

    const auto &hist = src->depthHistory();
    if (hist.empty() || hist.back().race.empty()) {
        p->setPen(QColor("#526072"));
        p->drawText(plot, Qt::AlignCenter, "AWAITING LIVE TOKEN RACE...");
        return;
    }

    const auto &cur = hist.back();
    p->setPen(QColor("#94a3b8"));
    p->drawText(QRectF(padL, 4, W - padL - 10, 16), Qt::AlignLeft | Qt::AlignVCenter,
                QString("POS %1  ·  TOP-%2 COMPETING TOKENS ACROSS LOOP PASSES")
                    .arg(cur.pos)
                    .arg(cur.race.size()));

    const std::array<QColor, 5> rCols = {
        QColor("#34d399"),
        QColor("#2de2e6"),
        QColor("#f59e0b"),
        QColor("#c084fc"),
        QColor("#fb7185"),
    };

    const int nC = std::min<int>(5, int(cur.race.size()));
    std::vector<double> labelYs;
    for (int ci = nC - 1; ci >= 0; --ci) {
        const auto &rc = cur.race[static_cast<std::size_t>(ci)];
        const QColor col = rCols[static_cast<std::size_t>(ci)];

        // Smooth cubic Bezier path across D0 -> D1 -> D2 -> D3
        QPainterPath path;
        QPointF pts[4];
        for (int d = 0; d < 4; ++d) {
            const double py = plot.bottom() - std::clamp(double(rc.probs[static_cast<std::size_t>(d)]), 0.0, 1.0) * plot.height();
            pts[d] = QPointF(xs[d], py);
        }
        path.moveTo(pts[0]);
        for (int d = 0; d < 3; ++d) {
            const double midX = 0.5 * (pts[d].x() + pts[d + 1].x());
            path.cubicTo(QPointF(midX, pts[d].y()), QPointF(midX, pts[d + 1].y()), pts[d + 1]);
        }

        // Glow + crisp ribbon
        QColor glow = col;
        glow.setAlphaF(ci == 0 ? 0.25 : 0.12);
        p->setPen(QPen(glow, ci == 0 ? 6.5 : 4.0, Qt::SolidLine, Qt::RoundCap));
        p->setBrush(Qt::NoBrush);
        p->drawPath(path);

        p->setPen(QPen(col, ci == 0 ? 2.4 : 1.5, Qt::SolidLine, Qt::RoundCap));
        p->drawPath(path);

        p->setPen(Qt::NoPen);
        p->setBrush(col);
        for (int d = 0; d < 4; ++d)
            p->drawEllipse(pts[d], ci == 0 ? 3.5 : 2.5, ci == 0 ? 3.5 : 2.5);

        // Right-side collision-avoided candidate label
        double ly = pts[3].y();
        for (double used : labelYs) {
            if (std::abs(ly - used) < 14.0) ly = used + (ly >= used ? 14.0 : -14.0);
        }
        ly = std::clamp(ly, plot.top() + 7.0, plot.bottom() - 7.0);
        labelYs.push_back(ly);

        QFont bf("monospace", 8);
        bf.setBold(ci == 0);
        p->setFont(bf);
        p->setPen(col);
        const QString lbl = p->fontMetrics().elidedText(
            QString("%1 %2%").arg(rc.tok).arg(int(std::round(rc.probs[3] * 100.f))),
            Qt::ElideRight, int(padR - 10));
        p->drawText(QRectF(plot.right() + 8.0, ly - 7.0, padR - 10.0, 14.0), Qt::AlignLeft | Qt::AlignVCenter, lbl);
    }
}

// ── 0d. Hyperbolic Poincare Context Disk (Semantic Similarity & Repetition Geodesics, Lens kv.js) ──
void LensWidgetItem::paintPoincareDisk(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const double cx = W * 0.5, cy = H * 0.52;
    const double R = 0.42 * std::min(W, H - 18.0);

    // Hyperbolic boundary & concentric horocycles
    QRadialGradient diskBg(QPointF(cx, cy), R);
    diskBg.setColorAt(0.0, QColor(14, 28, 46, 150));
    diskBg.setColorAt(0.85, QColor(8, 15, 26, 210));
    diskBg.setColorAt(1.0, QColor(45, 226, 230, 38));
    p->setPen(QPen(QColor(45, 226, 230, 110), 1.3));
    p->setBrush(diskBg);
    p->drawEllipse(QPointF(cx, cy), R, R);

    p->setBrush(Qt::NoBrush);
    for (double frac : {0.35, 0.65, 0.88}) {
        p->setPen(QPen(QColor(71, 85, 105, 70), 0.9, Qt::DotLine));
        p->drawEllipse(QPointF(cx, cy), R * frac, R * frac);
    }

    QFont hf("monospace", 8);
    p->setFont(hf);
    p->setPen(QColor("#64748b"));
    p->drawText(QRectF(8, 4, W - 16, 14), Qt::AlignLeft | Qt::AlignVCenter,
                "POINCARÉ DISK · RADIUS=LOCK DEPTH · ARCS=SEMANTIC ECHO");

    const auto &hist = src->depthHistory();
    if (hist.empty()) {
        p->setPen(QColor("#526072"));
        p->drawText(QRectF(0, 0, W, H), Qt::AlignCenter, "AWAITING TOKENS...");
        return;
    }

    const int nTok = std::min<int>(28, int(hist.size()));
    const int start = int(hist.size()) - nTok;
    std::vector<QPointF> pts(static_cast<std::size_t>(nTok));
    for (int i = 0; i < nTok; ++i) {
        const auto &ds = hist[static_cast<std::size_t>(start + i)];
        const double ang = -0.5 * kPi + (2.0 * kPi * double(i)) / double(std::max(1, nTok));
        // Early-locked tokens (D0) sit closer to the hyperbolic center; late-decided (D3) near the rim
        const double radFrac = 0.44 + 0.145 * double(std::clamp(ds.convergeDepth, 0, 3));
        pts[static_cast<std::size_t>(i)] = QPointF(cx + R * radFrac * std::cos(ang),
                                                   cy + R * radFrac * std::sin(ang));
    }

    // Draw hyperbolic geodesic chords between tokens with high 16D causal similarity
    for (int i = 0; i < nTok; ++i) {
        const auto &a = hist[static_cast<std::size_t>(start + i)];
        for (int j = i + 1; j < nTok; ++j) {
            const auto &b = hist[static_cast<std::size_t>(start + j)];
            double cosSim = 0.0;
            for (int k = 0; k < 16; ++k) cosSim += double(a.sig16[k]) * double(b.sig16[k]);
            const bool exactSame = (a.preds[3].topId >= 0 && a.preds[3].topId == b.preds[3].topId);
            if (cosSim < 0.60 && !exactSame) continue;

            // Poincare geodesic bows cleanly toward the disk center
            const QPointF p0 = pts[static_cast<std::size_t>(i)];
            const QPointF p1 = pts[static_cast<std::size_t>(j)];
            const QPointF mid(0.5 * (p0.x() + p1.x()), 0.5 * (p0.y() + p1.y()));
            const double pull = 0.52;
            const QPointF ctrl(cx + (mid.x() - cx) * pull, cy + (mid.y() - cy) * pull);

            QPainterPath arc;
            arc.moveTo(p0);
            arc.quadTo(ctrl, p1);
            QColor ac = exactSame ? QColor("#f43f5e")
                                  : lerpCol(QColor("#2de2e6"), QColor("#f59e0b"), std::clamp((cosSim - 0.60) / 0.35, 0.0, 1.0));
            ac.setAlphaF(exactSame ? 0.65 : std::clamp((cosSim - 0.55) * 1.1, 0.12, 0.55));
            p->setPen(QPen(ac, exactSame ? 1.5 : 1.0));
            p->setBrush(Qt::NoBrush);
            p->drawPath(arc);
        }
    }

    // Sequential rim path + token nodes & labels
    const std::array<QColor, 4> cCols = {QColor("#34d399"), QColor("#2de2e6"), QColor("#38bdf8"), QColor("#f59e0b")};
    QFont tf("monospace", 7);
    p->setFont(tf);
    for (int i = 0; i < nTok; ++i) {
        const auto &ds = hist[static_cast<std::size_t>(start + i)];
        const QPointF pt = pts[static_cast<std::size_t>(i)];
        const QColor nc = cCols[static_cast<std::size_t>(std::clamp(ds.convergeDepth, 0, 3))];
        p->setPen(Qt::NoPen);
        p->setBrush(i == nTok - 1 ? QColor("#ffffff") : nc);
        p->drawEllipse(pt, i == nTok - 1 ? 4.0 : 2.8, i == nTok - 1 ? 4.0 : 2.8);

        if (nTok <= 16 || i % 2 == 0 || i == nTok - 1) {
            const double ang = -0.5 * kPi + (2.0 * kPi * double(i)) / double(std::max(1, nTok));
            const QPointF lp(cx + (R * 0.98) * std::cos(ang) - 14.0,
                             cy + (R * 0.98) * std::sin(ang) + 3.0);
            p->setPen(i == nTok - 1 ? QColor("#ffffff") : QColor("#94a3b8"));
            p->drawText(lp, ds.preds[3].topTok.left(6));
        }
    }
}

// ── 1. Token x 4-Depth KL Loop Lens Heatmap ────────────────────────────────────────────────────────
void LensWidgetItem::paintDepthMatrix(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const auto &hist = src->depthHistory();
    const std::array<QColor, 4> dCols = {QColor("#60a5fa"), m_accent, QColor("#c084fc"), QColor("#34d399")};
    const std::array<const char *, 4> dHdr = {"D0 · L5", "D1 · L11", "D2 · L17", "D3 · OUT"};

    const double pad = 8.0;
    const double posW = 40.0;
    const double hdrH = 18.0;
    const double sparkH = 16.0;
    const double colW = (W - 2 * pad - posW) / 4.0;

    QFont hf("monospace", 8);
    hf.setBold(true);
    p->setFont(hf);
    p->setPen(QColor("#64748b"));
    p->drawText(QRectF(pad, pad, posW, hdrH), Qt::AlignLeft | Qt::AlignVCenter, "POS");
    for (int d = 0; d < 4; ++d) {
        p->setPen(dCols[static_cast<std::size_t>(d)]);
        p->drawText(QRectF(pad + posW + d * colW + 4, pad, colW - 8, hdrH),
                    Qt::AlignLeft | Qt::AlignVCenter, dHdr[static_cast<std::size_t>(d)]);
    }

    const double bodyTop = pad + hdrH + 2.0;
    const double bodyH = std::max(24.0, H - bodyTop - sparkH - 12.0);
    const double rowH = 19.0;
    const int maxRows = std::max(1, int(bodyH / rowH));

    if (hist.empty()) {
        QFont mf("monospace", 9);
        p->setFont(mf);
        p->setPen(QColor("#526072"));
        p->drawText(QRectF(pad, bodyTop, W - 2 * pad, bodyH), Qt::AlignCenter,
                    src->lensActive() ? "WAITING FOR LIVE DECODE TOKENS..." : "LOADING LENS BUNDLE...");
    } else {
        const int total = int(hist.size());
        const int start = std::max(0, total - maxRows);
        QFont cf("monospace", 8);
        for (int i = start; i < total; ++i) {
            const int row = i - start;
            const double y = bodyTop + row * rowH;
            const auto &snap = hist[static_cast<std::size_t>(i)];
            const int tgtId = snap.preds[3].topId;

            p->setFont(cf);
            p->setPen(QColor("#64748b"));
            p->drawText(QRectF(pad, y, posW - 4, rowH - 2), Qt::AlignLeft | Qt::AlignVCenter,
                        QString("%1").arg(snap.pos));

            for (int d = 0; d < 4; ++d) {
                const auto &dp = snap.preds[static_cast<std::size_t>(d)];
                const QRectF cell(pad + posW + d * colW + 1.5, y + 1.0, colW - 3.0, rowH - 2.5);
                const bool matched = (tgtId >= 0 && dp.topId == tgtId);
                QColor fill = (matched && d < 3) ? QColor("#10b981") : dCols[static_cast<std::size_t>(d)];
                fill.setAlphaF(0.08 + 0.34 * std::clamp(double(dp.topProb), 0.0, 1.0));
                p->setPen(QPen(matched && d < 3 ? QColor(52, 211, 153, 145) : QColor(32, 42, 56, 180), 1.0));
                p->setBrush(fill);
                p->drawRect(cell);

                p->setPen(matched ? QColor("#d1fae5") : QColor("#cbd5e1"));
                const QString lbl = p->fontMetrics().elidedText(dp.topTok, Qt::ElideRight, int(cell.width() - 32));
                p->drawText(QRectF(cell.left() + 4, cell.top(), cell.width() - 30, cell.height()),
                            Qt::AlignLeft | Qt::AlignVCenter, lbl);
                p->setPen(QColor("#94a3b8"));
                p->drawText(QRectF(cell.left() + 4, cell.top(), cell.width() - 8, cell.height()),
                            Qt::AlignRight | Qt::AlignVCenter,
                            QString("%1%").arg(int(std::round(dp.topProb * 100.f))));
            }
        }
    }

    // Bottom convergence sparkline
    const auto &ch = src->convHistory();
    const QRectF sp(pad, H - sparkH - 6.0, W - 2 * pad, sparkH);
    p->setPen(QPen(QColor("#1a2230"), 1.0));
    p->setBrush(QColor("#080c12"));
    p->drawRect(sp);
    if (!ch.empty()) {
        const std::array<QColor, 4> cCols = {QColor("#34d399"), QColor("#2de2e6"), QColor("#38bdf8"), QColor("#f59e0b")};
        const double bw = (sp.width() - 4.0) / 60.0;
        p->setPen(Qt::NoPen);
        for (std::size_t i = 0; i < ch.size(); ++i) {
            const int c = std::clamp(ch[i], 0, 3);
            const double frac = (c == 0) ? 1.0 : (c == 1 ? 0.72 : (c == 2 ? 0.48 : 0.26));
            const double bh = (sp.height() - 4.0) * frac;
            QColor col = cCols[static_cast<std::size_t>(c)];
            col.setAlphaF(0.35 + 0.65 * double(i + 1) / double(ch.size()));
            p->setBrush(col);
            p->drawRect(QRectF(sp.left() + 2.0 + double(i) * bw, sp.bottom() - 2.0 - bh, std::max(1.5, bw - 1.0), bh));
        }
    }
}

// ── 2. Top-32 Causal Fisher Spectrum & Hover DLA Inspector ─────────────────────────────────────────
void LensWidgetItem::paintCausalSpectrum(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const double pad = 10.0;
    const double infoH = 44.0;
    const QRectF plot(pad, pad + 14.0, W - 2 * pad, std::max(40.0, H - 2 * pad - infoH - 18.0));

    // Top legend
    QFont lf("monospace", 8);
    p->setFont(lf);
    p->setPen(QColor("#2de2e6"));
    p->drawText(QRectF(pad, 4, W - 2 * pad, 14), Qt::AlignLeft | Qt::AlignVCenter, "■ ν≥0.55 EARLY   ");
    p->setPen(QColor("#f59e0b"));
    p->drawText(QRectF(pad + 112, 4, 100, 14), Qt::AlignLeft | Qt::AlignVCenter, "■ MID-LOOP");
    p->setPen(QColor("#a855f7"));
    p->drawText(QRectF(pad + 196, 4, 120, 14), Qt::AlignLeft | Qt::AlignVCenter, "■ LATE/DARK");

    // Subtle gridlines
    p->setPen(QPen(QColor(34, 44, 58, 120), 1.0, Qt::DotLine));
    for (int g = 1; g < 4; ++g) {
        const double y = plot.top() + plot.height() * (g / 4.0);
        p->drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y));
    }

    const auto &spec = src->causalSpectrum();
    const auto &nu = src->causalMeanNu();
    const double bw = plot.width() / 32.0;
    for (int i = 0; i < 32; ++i) {
        const double v = std::clamp(double(spec[static_cast<std::size_t>(i)]), 0.03, 1.0);
        const double bh = v * plot.height();
        QColor bc = nuColor(nu[static_cast<std::size_t>(i)]);
        bc.setAlphaF(i == m_hoverBar ? 1.0 : (0.34 + 0.64 * v));
        p->setPen(i == m_hoverBar ? QPen(QColor("#ffffff"), 1.0) : Qt::NoPen);
        p->setBrush(bc);
        p->drawRect(QRectF(plot.left() + i * bw + 1.0, plot.bottom() - bh, std::max(2.0, bw - 2.2), bh));
    }

    // Bottom DLA Inspector Box
    const QRectF box(pad, plot.bottom() + 6.0, W - 2 * pad, infoH);
    p->setPen(QPen(QColor("#1e2736"), 1.0));
    p->setBrush(QColor("#080c12"));
    p->drawRect(box);

    const auto &comps = src->lensMeta().components;
    int showIdx = m_hoverBar;
    if (showIdx < 0) {
        // Default to currently loudest causal component
        float best = -1.f;
        for (int i = 0; i < 32; ++i) {
            if (spec[static_cast<std::size_t>(i)] > best) {
                best = spec[static_cast<std::size_t>(i)];
                showIdx = i;
            }
        }
    }

    QFont df("monospace", 8);
    p->setFont(df);
    if (showIdx >= 0 && showIdx < int(comps.size())) {
        const auto &cm = comps[static_cast<std::size_t>(showIdx)];
        p->setPen(QColor("#e2e8f0"));
        p->drawText(QRectF(box.left() + 8, box.top() + 4, box.width() - 16, 14), Qt::AlignLeft | Qt::AlignVCenter,
                    QString("%1 C%2  ·  Fisher share %3%  ·  readability ν=%4  ·  act %5%")
                        .arg(m_hoverBar >= 0 ? "HOVER" : "PEAK ")
                        .arg(cm.rank)
                        .arg(cm.share * 100.f, 0, 'f', 1)
                        .arg(nu[static_cast<std::size_t>(showIdx)], 0, 'f', 2)
                        .arg(int(std::round(spec[static_cast<std::size_t>(showIdx)] * 100.f))));
        p->setPen(QColor("#34d399"));
        const QString up = "+" + cm.promotes.mid(0, 4).join("  ");
        const QString dn = "−" + cm.suppresses.mid(0, 3).join("  ");
        const QString line2 = p->fontMetrics().elidedText(up + "    " + dn, Qt::ElideRight, int(box.width() - 16));
        p->drawText(QRectF(box.left() + 8, box.top() + 22, box.width() - 16, 16), Qt::AlignLeft | Qt::AlignVCenter, line2);
    } else {
        p->setPen(QColor("#64748b"));
        p->drawText(box, Qt::AlignCenter, "HOVER ANY BAR TO INSPECT CAUSAL DLA (+PROMOTES / −SUPPRESSES)");
    }
}

// ── 3. Fisher ΔKL, Output Entropy & Attractor Collapse Monitor ─────────────────────────────────────
void LensWidgetItem::paintAttractorMonitor(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const double pad = 10.0;
    const auto &ch = src->causalHistory();

    // Attractor / Collapse state classification
    const float rep = src->repeatRate();
    const float mH = src->meanEntropy();
    const float mKl = src->meanFisherKl();
    QString stateTxt = "HEALTHY FLOW";
    QColor stateCol("#34d399");
    if (src->depthHistory().size() < 4) {
        stateTxt = "AWAITING STREAM";
        stateCol = QColor("#64748b");
    } else if (rep >= 0.55f) {
        stateTxt = "ATTRACTOR / REPETITION LOCK";
        stateCol = QColor("#f43f5e");
    } else if (rep >= 0.35f || (mH < 0.25f && mKl < 0.12f)) {
        stateTxt = "NARROW BASIN / LOW ENTROPY";
        stateCol = QColor("#f59e0b");
    } else if (mKl > 1.2f) {
        stateTxt = "HIGH SURPRISAL BRANCHING";
        stateCol = QColor("#38bdf8");
    }

    // Status Banner
    const QRectF banner(pad, pad, W - 2 * pad, 24.0);
    QColor bg = stateCol;
    bg.setAlphaF(0.14);
    p->setPen(QPen(stateCol, 1.0));
    p->setBrush(bg);
    p->drawRect(banner);
    QFont bf("monospace", 8);
    bf.setBold(true);
    p->setFont(bf);
    p->setPen(stateCol);
    p->drawText(banner.adjusted(8, 0, -8, 0), Qt::AlignLeft | Qt::AlignVCenter, "● " + stateTxt);
    bf.setBold(false);
    p->setFont(bf);
    p->setPen(QColor("#cbd5e1"));
    p->drawText(banner.adjusted(8, 0, -8, 0), Qt::AlignRight | Qt::AlignVCenter,
                QString("REP %1%  ·  H %2  ·  ΔKL %3")
                    .arg(int(std::round(rep * 100.f)))
                    .arg(mH, 0, 'f', 2)
                    .arg(mKl, 0, 'f', 2));

    // Multi-trace chart
    const QRectF plot(pad, banner.bottom() + 8.0, W - 2 * pad, std::max(40.0, H - banner.bottom() - 32.0));
    p->setPen(QPen(QColor("#1a2230"), 1.0));
    p->setBrush(QColor("#080c12"));
    p->drawRect(plot);

    p->setPen(QPen(QColor(34, 44, 58, 110), 1.0, Qt::DotLine));
    for (int g = 1; g < 4; ++g) {
        const double y = plot.top() + plot.height() * (g / 4.0);
        p->drawLine(QPointF(plot.left() + 2, y), QPointF(plot.right() - 2, y));
    }

    if (ch.size() >= 2) {
        const int N = int(ch.size());
        float maxKl = 1.2f, maxH = 3.5f;
        for (const auto &pt : ch) {
            maxKl = std::max(maxKl, pt.fisherKl);
            maxH = std::max(maxH, pt.entropy);
        }

        auto drawSeries = [&](auto fn, double maxV, const QColor &col, double lw) {
            QPainterPath path;
            for (int i = 0; i < N; ++i) {
                const double x = plot.left() + 4.0 + (double(i) / double(std::max(1, N - 1))) * (plot.width() - 8.0);
                const double norm = std::clamp(double(fn(ch[static_cast<std::size_t>(i)])) / maxV, 0.0, 1.0);
                const double y = plot.bottom() - 4.0 - norm * (plot.height() - 8.0);
                if (i == 0) path.moveTo(x, y);
                else path.lineTo(x, y);
            }
            p->setPen(QPen(col, lw));
            p->setBrush(Qt::NoBrush);
            p->drawPath(path);
        };

        drawSeries([](const TapScopeItem::CausalPoint &c) { return c.causalConc; }, 1.0, QColor("#a855f7"), 1.3);
        drawSeries([](const TapScopeItem::CausalPoint &c) { return c.entropy; }, double(maxH), QColor("#2de2e6"), 1.4);
        drawSeries([](const TapScopeItem::CausalPoint &c) { return c.fisherKl; }, double(maxKl), QColor("#f59e0b"), 1.7);
    }

    // Bottom legend
    QFont lf("monospace", 8);
    p->setFont(lf);
    const double ly = H - 18.0;
    p->setPen(QColor("#f59e0b"));
    p->drawText(QRectF(pad, ly, 110, 14), Qt::AlignLeft | Qt::AlignVCenter, "━ FISHER ΔKL");
    p->setPen(QColor("#2de2e6"));
    p->drawText(QRectF(pad + 104, ly, 110, 14), Qt::AlignLeft | Qt::AlignVCenter, "━ ENTROPY H(D3)");
    p->setPen(QColor("#a855f7"));
    p->drawText(QRectF(pad + 226, ly, 130, 14), Qt::AlignLeft | Qt::AlignVCenter, "━ TOP-4 MODE CONC");
}

// ── 4. Looped Transformer Anatomy (KL Curves, PR_causal/PR_var & Live Cosines) ─────────────────────
void LensWidgetItem::paintLoopAnatomy(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const double pad = 10.0;
    const auto &meta = src->lensMeta();

    QFont hf("monospace", 8);
    if (!meta.loaded) {
        p->setFont(hf);
        p->setPen(QColor("#526072"));
        p->drawText(QRectF(0, 0, W, H), Qt::AlignCenter, "LOADING INKLING-2-MINI ANATOMY...");
        return;
    }

    // Top summary chips: PR_causal / PR_var, resample KL, D3 alignment
    p->setFont(hf);
    p->setPen(QColor("#2de2e6"));
    p->drawText(QRectF(pad, pad, W - 2 * pad, 14), Qt::AlignLeft | Qt::AlignVCenter,
                QString("PR_causal %1  vs  PR_var %2  (%3× sharper)  ·  D3 align %4%")
                    .arg(meta.prCausal, 0, 'f', 1)
                    .arg(meta.prVar, 0, 'f', 1)
                    .arg(meta.prVar / std::max(meta.prCausal, 0.1f), 0, 'f', 1)
                    .arg(meta.d3Align * 100.f, 0, 'f', 1));

    // Grouped KL bars for D0, D1, D2: Raw vs Ridge vs KL-Lens
    const double chartTop = pad + 20.0;
    const double cosH = 56.0;
    const double chartH = std::max(54.0, H - chartTop - cosH - 18.0);
    const QRectF chart(pad, chartTop, W - 2 * pad, chartH);
    p->setPen(QPen(QColor("#1a2230"), 1.0));
    p->setBrush(QColor("#080c12"));
    p->drawRect(chart);

    const double grpW = (chart.width() - 16.0) / 3.0;
    const float maxKl = 16.5f;
    for (int d = 0; d < 3; ++d) {
        const auto &db = meta.depths[static_cast<std::size_t>(d)];
        const double gx = chart.left() + 8.0 + d * grpW;
        const double bw = std::max(8.0, (grpW - 22.0) / 3.0);
        const double plotBottom = chart.bottom() - 26.0;
        const double maxBarH = std::max(16.0, chart.height() - 40.0);

        const std::array<float, 3> vals = {db.rawKl, db.ridgeKl, db.klKl};
        const std::array<QColor, 3> cols = {QColor("#475569"), QColor("#38bdf8"), QColor("#34d399")};
        for (int k = 0; k < 3; ++k) {
            const double bh = std::clamp(double(vals[static_cast<std::size_t>(k)]) / double(maxKl), 0.04, 1.0) * maxBarH;
            const double bx = gx + k * (bw + 3.0);
            p->setPen(Qt::NoPen);
            p->setBrush(cols[static_cast<std::size_t>(k)]);
            p->drawRect(QRectF(bx, plotBottom - bh, bw, bh));
            p->setPen(QColor("#cbd5e1"));
            p->drawText(QRectF(bx - 4, plotBottom - bh - 12, bw + 8, 12), Qt::AlignCenter,
                        QString("%1").arg(vals[static_cast<std::size_t>(k)], 0, 'f', 1));
        }
        p->setPen(QColor("#e2e8f0"));
        p->drawText(QRectF(gx, plotBottom + 2, grpW - 6, 12), Qt::AlignLeft | Qt::AlignVCenter,
                    QString("D%1  ν=%2  top5 %3%").arg(d).arg(db.nuMean, 0, 'f', 2).arg(int(std::round(db.klTop5 * 100.f))));
        p->setPen(QColor("#64748b"));
        p->drawText(QRectF(gx, plotBottom + 13, grpW - 6, 11), Qt::AlignLeft | Qt::AlignVCenter,
                    d == 1 ? "Pass-1 scratchpad dip" : (d == 0 ? "L5 pre-loop" : "L17 end-loop"));
    }

    // Bottom live Cross-Depth Cosine Convergence bars
    const auto &cos = src->depthCos();
    const char *cLbls[3] = {"D0→D1", "D1→D2", "D2→D3"};
    const double cy0 = chart.bottom() + 8.0;
    for (int k = 0; k < 3; ++k) {
        const double y = cy0 + k * 17.0;
        p->setPen(QColor("#94a3b8"));
        p->drawText(QRectF(pad, y, 48, 14), Qt::AlignLeft | Qt::AlignVCenter, cLbls[k]);
        const QRectF bar(pad + 50.0, y + 4.0, std::max(40.0, W - 2 * pad - 104.0), 6.0);
        p->setPen(Qt::NoPen);
        p->setBrush(QColor("#182130"));
        p->drawRect(bar);
        p->setBrush(k == 2 ? QColor("#34d399") : m_accent);
        p->drawRect(QRectF(bar.left(), bar.top(), bar.width() * std::clamp(double(std::abs(cos[static_cast<std::size_t>(k)])), 0.02, 1.0), bar.height()));
        p->setPen(QColor("#cbd5e1"));
        p->drawText(QRectF(bar.right() + 6, y, 46, 14), Qt::AlignRight | Qt::AlignVCenter,
                    QString("%1").arg(cos[static_cast<std::size_t>(k)], 0, 'f', 3));
    }
}

// ── 5. Interactive 3D Causal Fisher Phase Portrait (C1, C2, C3) ────────────────────────────────────
void LensWidgetItem::paintPhasePortrait(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const double cx = W * 0.5, cy = H * 0.5;
    const double rad = 0.42 * std::min(W, H);

    // Subtle spherical boundary + 3 orthogonal causal axes (C1, C2, C3)
    QColor rim = m_accent;
    rim.setAlphaF(0.28);
    p->setPen(QPen(rim, 1.0));
    p->setBrush(Qt::NoBrush);
    p->drawEllipse(QPointF(cx, cy), rad * 0.94, rad * 0.90);

    const std::array<Vec3, 3> ax = {{{0.92, 0, 0}, {0, 0.92, 0}, {0, 0, 0.92}}};
    const std::array<QColor, 3> axCol = {QColor("#2de2e6"), QColor("#f59e0b"), QColor("#c084fc")};
    const auto &comps = src->lensMeta().components;

    QFont af("monospace", 8);
    p->setFont(af);
    for (int i = 0; i < 3; ++i) {
        QPointF p0, p1;
        double d0, d1;
        if (proj3(cx, cy, rad, rot3({-ax[i].x, -ax[i].y, -ax[i].z}, m_yaw, m_pitch), p0, d0) &&
            proj3(cx, cy, rad, rot3(ax[i], m_yaw, m_pitch), p1, d1)) {
            QColor lc = axCol[static_cast<std::size_t>(i)];
            lc.setAlphaF(0.45);
            p->setPen(QPen(lc, 1.0, Qt::DashLine));
            p->drawLine(p0, p1);
            QString lbl = QString("C%1").arg(i + 1);
            if (i < int(comps.size()) && !comps[static_cast<std::size_t>(i)].promotes.isEmpty())
                lbl += " " + comps[static_cast<std::size_t>(i)].promotes.first();
            p->setPen(axCol[static_cast<std::size_t>(i)]);
            p->drawText(QPointF(p1.x() + 4, p1.y()), lbl);
        }
    }

    const auto &pts = src->causalHistory();
    if (pts.size() >= 2) {
        const int N = int(pts.size());
        QPointF prev;
        bool hasPrev = false;
        for (int i = 0; i < N; ++i) {
            const auto &cp = pts[static_cast<std::size_t>(i)];
            QPointF pt;
            double depth = 0.0;
            if (proj3(cx, cy, rad, rot3({cp.c1, cp.c2, cp.c3}, m_yaw, m_pitch), pt, depth)) {
                const double age = double(i) / double(std::max(1, N - 1));
                const double heat = std::clamp(double(cp.fisherKl) / 1.4, 0.0, 1.0);
                QColor col = lerpCol(QColor("#2de2e6"), QColor("#f59e0b"), heat);
                if (hasPrev) {
                    col.setAlphaF(0.14 + 0.80 * age * age);
                    p->setPen(QPen(col, 1.1 + 1.5 * age, Qt::SolidLine, Qt::RoundCap));
                    p->drawLine(prev, pt);
                }
                if (i == N - 1) {
                    QColor glow = col;
                    glow.setAlphaF(0.35);
                    p->setPen(Qt::NoPen);
                    p->setBrush(glow);
                    p->drawEllipse(pt, 9.0, 9.0);
                    p->setBrush(QColor("#ffffff"));
                    p->drawEllipse(pt, 3.2, 3.2);
                }
                prev = pt;
                hasPrev = true;
            } else {
                hasPrev = false;
            }
        }
    } else {
        p->setPen(QColor("#526072"));
        p->drawText(QRectF(0, 0, W, H), Qt::AlignCenter, "DRAG TO ORBIT · AWAITING CAUSAL STREAM");
    }

    p->setPen(QColor("#526072"));
    p->drawText(QRectF(8, H - 18, W - 16, 14), Qt::AlignRight | Qt::AlignVCenter,
                "DRAG ORBIT · DBL-CLICK RESET");
}

// ── 6. Steering Vector Fisher & Direct Logit Attribution Inspector ─────────────────────────────────
void LensWidgetItem::paintSteeringDla(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const double pad = 8.0;
    const auto &st = src->lensMeta().steering;
    QFont f("monospace", 8);
    p->setFont(f);

    if (st.empty()) {
        p->setPen(QColor("#526072"));
        p->drawText(QRectF(0, 0, W, H), Qt::AlignCenter, "NO STEERING AUDITS LOADED");
        return;
    }

    const int sel = std::clamp(m_selectedSteer, 0, int(st.size()) - 1);
    const double tabW = (W - 2 * pad) / double(st.size());
    for (int i = 0; i < int(st.size()); ++i) {
        const QRectF tr(pad + i * tabW + 1.5, pad, tabW - 3.0, 20.0);
        const bool active = (i == sel);
        QColor bg = active ? m_accent : QColor("#121824");
        if (active) bg.setAlphaF(0.22);
        p->setPen(QPen(active ? m_accent : QColor("#1f2937"), 1.0));
        p->setBrush(bg);
        p->drawRect(tr);
        p->setPen(active ? QColor("#ffffff") : QColor("#94a3b8"));
        p->drawText(tr, Qt::AlignCenter, st[static_cast<std::size_t>(i)].slug.toUpper());
    }

    const auto &a = st[static_cast<std::size_t>(sel)];
    const double mTop = pad + 26.0;
    const double cardW = (W - 2 * pad - 12.0) / 4.0;
    struct Metric { QString k; QString v; QColor c; };
    const std::array<Metric, 4> ms = {{
        {"FISHER ALIGN", QString("%1×").arg(a.fisherAlign, 0, 'f', 2), QColor("#2de2e6")},
        {"KL @ 1×", QString("%1").arg(a.klAt1x, 0, 'f', 4), QColor("#f59e0b")},
        {"TOP-32 CAUSAL", QString("%1%").arg(a.causalTop32 * 100.f, 0, 'f', 1), QColor("#34d399")},
        {"DLA KURTOSIS", QString("%1").arg(a.dlaKurt, 0, 'f', 1), QColor("#c084fc")},
    }};
    for (int i = 0; i < 4; ++i) {
        const QRectF cr(pad + i * (cardW + 4.0), mTop, cardW, 38.0);
        p->setPen(QPen(QColor("#1c2533"), 1.0));
        p->setBrush(QColor("#080c12"));
        p->drawRect(cr);
        QFont kf("monospace", 7);
        p->setFont(kf);
        p->setPen(QColor("#64748b"));
        p->drawText(QRectF(cr.left() + 6, cr.top() + 3, cr.width() - 12, 12), Qt::AlignLeft | Qt::AlignVCenter, ms[i].k);
        QFont vf("monospace", 10);
        vf.setBold(true);
        p->setFont(vf);
        p->setPen(ms[i].c);
        p->drawText(QRectF(cr.left() + 6, cr.top() + 16, cr.width() - 12, 18), Qt::AlignLeft | Qt::AlignVCenter, ms[i].v);
    }

    auto drawPills = [&](double y, const QString &hdr, const QStringList &toks, const QColor &col) {
        QFont pf("monospace", 8);
        p->setFont(pf);
        p->setPen(col);
        p->drawText(QRectF(pad, y, W - 2 * pad, 14), Qt::AlignLeft | Qt::AlignVCenter, hdr);
        double px = pad, py = y + 16.0;
        const QFontMetrics fm(pf);
        for (const QString &tok : toks.mid(0, 8)) {
            const double pw = std::min(120.0, double(fm.horizontalAdvance(tok) + 12));
            if (px + pw > W - pad) {
                px = pad;
                py += 19.0;
                if (py + 16.0 > H - 4.0) break;
            }
            QColor bg = col;
            bg.setAlphaF(0.12);
            QColor bd = col;
            bd.setAlphaF(0.45);
            p->setPen(QPen(bd, 1.0));
            p->setBrush(bg);
            p->drawRoundedRect(QRectF(px, py, pw, 16.0), 3.0, 3.0);
            p->setPen(col.lighter(130));
            p->drawText(QRectF(px, py, pw, 16.0), Qt::AlignCenter, fm.elidedText(tok, Qt::ElideRight, int(pw - 6)));
            px += pw + 4.0;
        }
    };

    const double p1Y = mTop + 46.0;
    const double halfRem = std::max(38.0, (H - p1Y - 6.0) * 0.5);
    drawPills(p1Y, "DIRECT LOGIT PROMOTES (+)", a.dlaUp, QColor("#34d399"));
    drawPills(p1Y + halfRem, "DIRECT LOGIT SUPPRESSES (−)", a.dlaDn, QColor("#f59e0b"));
}

// ── 7. 4-Depth Residual RMS & Loop-Drift Scrolling Heatmap ─────────────────────────────────────────
void LensWidgetItem::paintResidualFlow(QPainter *p, const TapScopeItem *src) {
    const double W = width(), H = height();
    const double pad = 10.0;
    const double lblW = 54.0;
    const auto &hist = src->history();
    const char *rows[5] = {"D0 L5", "D1 L11", "D2 L17", "D3 OUT", "DRIFT"};
    const double rowH = std::max(14.0, (H - 2 * pad - 12.0) / 5.0);

    QFont f("monospace", 8);
    p->setFont(f);
    for (int r = 0; r < 5; ++r) {
        p->setPen(r == 4 ? QColor("#f59e0b") : QColor("#94a3b8"));
        p->drawText(QRectF(pad, pad + r * rowH, lblW, rowH - 2.0), Qt::AlignLeft | Qt::AlignVCenter, rows[r]);
    }

    const QRectF grid(pad + lblW, pad, std::max(40.0, W - 2 * pad - lblW), 5.0 * rowH);
    p->setPen(QPen(QColor("#1a2230"), 1.0));
    p->setBrush(QColor("#080c12"));
    p->drawRect(grid);

    if (hist.empty()) {
        p->setPen(QColor("#526072"));
        p->drawText(grid, Qt::AlignCenter, "AWAITING TAP FLOW...");
        return;
    }

    const int nShow = std::min<int>(80, int(hist.size()));
    const int start = int(hist.size()) - nShow;
    float maxRms = 1.5f;
    for (int i = start; i < int(hist.size()); ++i)
        for (float v : hist[static_cast<std::size_t>(i)].rms) maxRms = std::max(maxRms, v);

    const double cw = grid.width() / 80.0;
    p->setPen(Qt::NoPen);
    for (int i = 0; i < nShow; ++i) {
        const auto &s = hist[static_cast<std::size_t>(start + i)];
        const double x = grid.left() + i * cw;
        for (int d = 0; d < 4; ++d) {
            const double t = std::clamp(double(s.rms[static_cast<std::size_t>(d)]) / double(maxRms), 0.0, 1.0);
            QColor c = lerpCol(QColor("#0c1c2e"), QColor("#2de2e6"), t);
            p->setBrush(c);
            p->drawRect(QRectF(x, grid.top() + d * rowH + 1.0, std::max(1.2, cw - 0.6), rowH - 2.0));
        }
        const double dt = std::clamp(double(s.drift) * 2.0, 0.0, 1.0);
        p->setBrush(lerpCol(QColor("#18140d"), QColor("#f59e0b"), dt));
        p->drawRect(QRectF(x, grid.top() + 4 * rowH + 1.0, std::max(1.2, cw - 0.6), rowH - 2.0));
    }
}
