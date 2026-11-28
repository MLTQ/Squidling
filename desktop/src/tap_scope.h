#pragma once

#include <QColor>
#include <QPointF>
#include <QQuickPaintedItem>
#include <QSocketNotifier>
#include <QTimer>

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

class TokenDecoder;

// Native GPU/QPainter 4-depth residual tap oscilloscope, 64-bin spectrum, and
// interactive Ponderer-style 3D Latent & Surprisal Sphere.
// Binds directly to ingine-serve's AF_UNIX SOCK_DGRAM ITAP socket (/tmp/squidling-taps.sock).
class TapScopeItem : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(QString socketPath READ socketPath WRITE setSocketPath NOTIFY socketPathChanged)
    Q_PROPERTY(QString tokenizerPath READ tokenizerPath WRITE setTokenizerPath NOTIFY tokenizerPathChanged)
    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY accentColorChanged)
    Q_PROPERTY(QString phase READ phase NOTIFY telemetryChanged)
    Q_PROPERTY(double tokPerSec READ tokPerSec NOTIFY telemetryChanged)
    Q_PROPERTY(double specRatio READ specRatio NOTIFY telemetryChanged)
    Q_PROPERTY(double loopDrift READ loopDrift NOTIFY telemetryChanged)
    Q_PROPERTY(double latentVelocity READ latentVelocity NOTIFY telemetryChanged)
    Q_PROPERTY(int position READ position NOTIFY telemetryChanged)
    Q_PROPERTY(int specAccepted READ specAccepted NOTIFY telemetryChanged)
    Q_PROPERTY(int specWidth READ specWidth NOTIFY telemetryChanged)
    Q_PROPERTY(quint64 packetsTotal READ packetsTotal NOTIFY telemetryChanged)
    Q_PROPERTY(QString liveOutput READ liveOutput NOTIFY outputChanged)
    Q_PROPERTY(int liveTokens READ liveTokens NOTIFY outputChanged)
    Q_PROPERTY(bool exactStream READ exactStream NOTIFY outputChanged)

public:
    explicit TapScopeItem(QQuickItem *parent = nullptr);
    ~TapScopeItem() override;

    void paint(QPainter *painter) override;

    QString socketPath() const { return m_socketPath; }
    void setSocketPath(const QString &path);

    QString tokenizerPath() const { return m_tokenizerPath; }
    void setTokenizerPath(const QString &path);

    QColor accentColor() const { return m_accent; }
    void setAccentColor(const QColor &c);

    QString phase() const { return m_phase; }
    double tokPerSec() const { return m_tokPerSec; }
    double specRatio() const { return m_specRatio; }
    double loopDrift() const { return m_loopDrift; }
    double latentVelocity() const { return m_latentVelocity; }
    int position() const { return m_pos; }
    int specAccepted() const { return m_specAcc; }
    int specWidth() const { return m_specWidth; }
    quint64 packetsTotal() const { return m_packetsTotal; }
    QString liveOutput() const { return m_liveOutput; }
    int liveTokens() const { return m_liveTokens; }
    bool exactStream() const { return m_exactStream; }

    Q_INVOKABLE void clearTrace();
    Q_INVOKABLE void clearOutput();
    Q_INVOKABLE void copyOutput();
    Q_INVOKABLE void resetCamera();

signals:
    void socketPathChanged();
    void tokenizerPathChanged();
    void accentColorChanged();
    void telemetryChanged();
    void outputChanged();

protected:
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;

private:
    struct Sample {
        std::array<float, 4> rms{};
        float drift = 0.f;
        float vel = 0.f;
        float x = 0.f;  // 3D position inside unit sphere
        float y = 0.f;
        float z = 0.f;
    };

    void openSocket();
    void closeSocket();
    void onSocketReadable();
    void handlePacket(const std::uint8_t *data, std::size_t len);
    void handleTokenPacket(const std::uint8_t *data, std::size_t len);
    void appendDecodedText(const QString &text);

    QString m_socketPath = "/tmp/squidling-taps.sock";
    QString m_tokenizerPath;
    QColor m_accent = QColor("#2de2e6");
    int m_fd = -1;
    QSocketNotifier *m_notifier = nullptr;
    QTimer m_animTimer;
    bool m_telemetryDirty = false;
    bool m_outputDirty = false;

    std::shared_ptr<const TokenDecoder> m_decoder;
    std::string m_utf8Pending;
    QString m_liveOutput;
    int m_liveTokens = 0;
    bool m_exactStream = false;
    int m_lastOutputPhase = -1;

    // 3D Sphere camera & drag state
    double m_yaw = 0.52;
    double m_pitch = 0.34;
    bool m_dragging = false;
    QPointF m_lastMouse;
    QRectF m_sphereRect;

    // Live 3D latent walk cursor
    float m_curX = 0.f, m_curY = 0.f, m_curZ = 0.f;
    float m_dirX = 0.f, m_dirY = 0.f, m_dirZ = 1.f;
    int m_prevPos = -1;

    QString m_phase = "idle";
    double m_tokPerSec = 0.0;
    double m_specRatio = 0.0;
    double m_loopDrift = 0.0;
    double m_latentVelocity = 0.0;
    int m_pos = 0;
    int m_specAcc = 0;
    int m_specWidth = 0;
    quint64 m_packetsTotal = 0;
    std::uint64_t m_lastDecodeUs = 0;

    std::vector<float> m_prevFinal;
    std::array<float, 64> m_spectrum{};
    std::deque<Sample> m_history;
    static constexpr std::size_t kMaxHistory = 220;
};
