#pragma once

#include <QColor>
#include <QQuickPaintedItem>
#include <QSocketNotifier>
#include <QTimer>

#include <array>
#include <cstdint>
#include <deque>
#include <vector>

// Native 60 FPS GPU/QPainter 4-depth residual tap oscilloscope & latent phase attractor.
// Binds directly to ingine-serve's AF_UNIX SOCK_DGRAM ITAP socket (/tmp/squidling-taps.sock).
class TapScopeItem : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(QString socketPath READ socketPath WRITE setSocketPath NOTIFY socketPathChanged)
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

public:
    explicit TapScopeItem(QQuickItem *parent = nullptr);
    ~TapScopeItem() override;

    void paint(QPainter *painter) override;

    QString socketPath() const { return m_socketPath; }
    void setSocketPath(const QString &path);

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

    Q_INVOKABLE void clearTrace();

signals:
    void socketPathChanged();
    void accentColorChanged();
    void telemetryChanged();

private:
    struct Sample {
        std::array<float, 4> rms{};
        float drift = 0.f;
        float vel = 0.f;
        float px = 0.f;
        float py = 0.f;
        float pz = 0.f;
    };

    void openSocket();
    void closeSocket();
    void onSocketReadable();
    void handlePacket(const std::uint8_t *data, std::size_t len);

    QString m_socketPath = "/tmp/squidling-taps.sock";
    QColor m_accent = QColor("#2de2e6");
    int m_fd = -1;
    QSocketNotifier *m_notifier = nullptr;
    QTimer m_repaintTimer;
    bool m_dirty = false;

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
    static constexpr std::size_t kMaxHistory = 160;
};
