#pragma once

#include <QColor>
#include <QPointF>
#include <QPointer>
#include <QQuickPaintedItem>
#include <QTimer>

#include "tap_scope.h"

// Modular, resizable, interactive QPainter widget rendering any live Lens view directly from TapScopeItem.
// Supported widgetType values:
//   "word_space"        - 3D Embedded Word Space Cloud + live D0..D3 & token trajectory path (orbit + zoom)
//   "flow_volume"       - 3D Depth x Token Probability Flow Terrain / River (orbit + zoom)
//   "logit_race"        - 4-Depth Candidate Logit Race (smooth Bezier probability curves D0->D3)
//   "poincare_disk"     - Hyperbolic Poincare Context Disk with semantic similarity geodesics
//   "depth_matrix"      - Live Token x 4-Depth KL Loop Lens heatmap + convergence sparkline
//   "causal_spectrum"   - Top-32 Causal Fisher Spectrum colored by readability nu + hover DLA inspector
//   "attractor_monitor" - Live Fisher dKL, Entropy H(D3), Mode Concentration & Repetition/Attractor detector
//   "loop_anatomy"      - Inkling-2-Mini Raw vs Ridge vs KL-Lens anatomy, PR_causal/PR_var & live cosines
//   "phase_portrait"    - Interactive 3D (C1, C2, C3) Causal Fisher Phase Portrait (drag to orbit)
//   "steering_dla"      - Steering profile Fisher KL & Direct Logit Attribution inspector (clickable tabs)
//   "residual_flow"     - 4-Depth Residual RMS & Loop-Drift scrolling heatmap ribbon
class LensWidgetItem : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(TapScopeItem *source READ source WRITE setSource NOTIFY sourceChanged)
    Q_PROPERTY(QString widgetType READ widgetType WRITE setWidgetType NOTIFY widgetTypeChanged)
    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY accentColorChanged)

public:
    explicit LensWidgetItem(QQuickItem *parent = nullptr);
    void paint(QPainter *painter) override;

    TapScopeItem *source() const { return m_source.data(); }
    void setSource(TapScopeItem *src);

    QString widgetType() const { return m_widgetType; }
    void setWidgetType(const QString &t);

    QColor accentColor() const { return m_accent; }
    void setAccentColor(const QColor &c);

signals:
    void sourceChanged();
    void widgetTypeChanged();
    void accentColorChanged();

protected:
    void hoverMoveEvent(QHoverEvent *event) override;
    void hoverLeaveEvent(QHoverEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;

private:
    bool is3DWidget() const;
    void paintWordSpace(QPainter *p, const TapScopeItem *src);
    void paintFlowVolume(QPainter *p, const TapScopeItem *src);
    void paintLogitRace(QPainter *p, const TapScopeItem *src);
    void paintPoincareDisk(QPainter *p, const TapScopeItem *src);
    void paintDepthMatrix(QPainter *p, const TapScopeItem *src);
    void paintCausalSpectrum(QPainter *p, const TapScopeItem *src);
    void paintAttractorMonitor(QPainter *p, const TapScopeItem *src);
    void paintLoopAnatomy(QPainter *p, const TapScopeItem *src);
    void paintPhasePortrait(QPainter *p, const TapScopeItem *src);
    void paintSteeringDla(QPainter *p, const TapScopeItem *src);
    void paintResidualFlow(QPainter *p, const TapScopeItem *src);

    QPointer<TapScopeItem> m_source;
    QString m_widgetType = "word_space";
    QColor m_accent = QColor("#2de2e6");
    QTimer m_timer;

    // Interactive state
    int m_hoverBar = -1;
    int m_selectedSteer = 0;
    double m_yaw = 0.62;
    double m_pitch = 0.36;
    double m_zoom = 1.0;
    bool m_dragging = false;
    QPointF m_lastMouse;
};
