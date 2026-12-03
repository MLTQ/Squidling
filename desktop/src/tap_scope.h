#pragma once

#include <QColor>
#include <QPointF>
#include <QQuickPaintedItem>
#include <QSocketNotifier>
#include <QTimer>

#include <array>
#include <atomic>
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
    Q_PROPERTY(QString lensPath READ lensPath WRITE setLensPath NOTIFY lensPathChanged)
    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY accentColorChanged)
    Q_PROPERTY(QString phase READ phase NOTIFY telemetryChanged)
    Q_PROPERTY(double tokPerSec READ tokPerSec NOTIFY telemetryChanged)
    Q_PROPERTY(double specRatio READ specRatio NOTIFY telemetryChanged)
    Q_PROPERTY(double loopDrift READ loopDrift NOTIFY telemetryChanged)
    Q_PROPERTY(double latentVelocity READ latentVelocity NOTIFY telemetryChanged)
    Q_PROPERTY(bool lensActive READ lensActive NOTIFY telemetryChanged)
    Q_PROPERTY(double fisherSurprisal READ fisherSurprisal NOTIFY telemetryChanged)
    Q_PROPERTY(int convergeDepth READ convergeDepth NOTIFY telemetryChanged)
    Q_PROPERTY(int position READ position NOTIFY telemetryChanged)
    Q_PROPERTY(int specAccepted READ specAccepted NOTIFY telemetryChanged)
    Q_PROPERTY(int specWidth READ specWidth NOTIFY telemetryChanged)
    Q_PROPERTY(quint64 packetsTotal READ packetsTotal NOTIFY telemetryChanged)
    Q_PROPERTY(QString liveOutput READ liveOutput NOTIFY outputChanged)
    Q_PROPERTY(int liveTokens READ liveTokens NOTIFY outputChanged)
    Q_PROPERTY(bool exactStream READ exactStream NOTIFY outputChanged)

public:
    struct DepthPred {
        int topId = -1;
        QString topTok;
        float topProb = 0.f;
        QString altTok;
        float altProb = 0.f;
        float entropy = 0.f;
    };

    struct RaceCandidate {
        int id = -1;
        QString tok;
        std::array<float, 4> probs{};
    };

    struct WordAnchor {
        int id = -1;
        QString tok;
        float x = 0.f, y = 0.f, z = 0.f;
        int group = 0;  // 0=code/sym, 1=word, 2=cap/concept, 3=num
    };

    struct DepthSnapshot {
        std::array<DepthPred, 4> preds{};
        std::array<std::array<float, 3>, 4> depthPos{};  // D0..D3 path inside 3D word space
        std::array<float, 3> targetPos{};                // 3D pos of D3 winning word in W_top
        std::array<float, 16> sig16{};                   // unit causal signature for Poincaré chords
        std::vector<RaceCandidate> race;                 // top-5 competing tokens across D0..D3
        int convergeDepth = 3;
        float fisherKl = 0.f;
        float entropyD3 = 0.f;
        float causalConc = 0.f;  // top-4 causal component energy fraction
        int pos = 0;
    };

    struct CausalPoint {
        float c1 = 0.f, c2 = 0.f, c3 = 0.f;  // top-3 causal Fisher coords (normalized)
        float fisherKl = 0.f;
        float entropy = 0.f;
        float drift = 0.f;
        float causalConc = 0.f;
    };

    struct Sample {
        std::array<float, 4> rms{};
        float drift = 0.f;
        float vel = 0.f;
        float x = 0.f;  // 3D position inside unit sphere
        float y = 0.f;
        float z = 0.f;
    };

    struct DepthBench {
        QString label;
        float rawKl = 0.f, rawTop1 = 0.f;
        float ridgeKl = 0.f, ridgeTop1 = 0.f;
        float klKl = 0.f, klTop1 = 0.f, klTop5 = 0.f;
        float nuMean = 0.f;
    };

    struct CausalCompMeta {
        int rank = 0;
        float share = 0.f;
        QStringList promotes;
        QStringList suppresses;
    };

    struct SteerAuditMeta {
        QString slug;
        float fisherAlign = 0.f;
        float klAt1x = 0.f;
        float klMatchedScale = 1.f;
        float causalTop32 = 0.f;
        float dlaKurt = 0.f;
        QStringList dlaUp;
        QStringList dlaDn;
    };

    struct LensMeta {
        bool loaded = false;
        QString model;
        float d3Align = 0.f;
        float resampleKl = 0.f;
        float prCausal = 0.f;
        float prVar = 0.f;
        float top64Cov = 0.f;
        std::array<DepthBench, 3> depths{};
        std::vector<CausalCompMeta> components;
        std::vector<SteerAuditMeta> steering;
    };

    explicit TapScopeItem(QQuickItem *parent = nullptr);
    ~TapScopeItem() override;

    void paint(QPainter *painter) override;

    QString socketPath() const { return m_socketPath; }
    void setSocketPath(const QString &path);

    QString tokenizerPath() const { return m_tokenizerPath; }
    void setTokenizerPath(const QString &path);

    QString lensPath() const { return m_lensPath; }
    void setLensPath(const QString &path);

    QColor accentColor() const { return m_accent; }
    void setAccentColor(const QColor &c);

    QString phase() const { return m_phase; }
    double tokPerSec() const { return m_tokPerSec; }
    double specRatio() const { return m_specRatio; }
    double loopDrift() const { return m_loopDrift; }
    double latentVelocity() const { return m_latentVelocity; }
    bool lensActive() const { return m_lensActive; }
    double fisherSurprisal() const { return m_fisherSurprisal; }
    int convergeDepth() const { return m_convergeDepth; }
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

    // Direct zero-copy telemetry accessors for modular LensWidgetItem views (GUI thread)
    const std::deque<Sample> &history() const { return m_history; }
    const std::deque<DepthSnapshot> &depthHistory() const { return m_depthHistory; }
    const std::deque<CausalPoint> &causalHistory() const { return m_causalHistory; }
    const std::array<DepthPred, 4> &latestDepthPreds() const { return m_depthPreds; }
    const std::array<float, 32> &causalSpectrum() const { return m_causalSpec; }
    const std::array<float, 32> &causalMeanNu() const { return m_causalMeanNu; }
    const std::array<float, 3> &depthCos() const { return m_depthCos; }
    const std::deque<int> &convHistory() const { return m_convHistory; }
    const std::vector<WordAnchor> &wordAnchors() const { return m_wordAnchors; }
    const LensMeta &lensMeta() const { return m_lensMeta; }
    float repeatRate() const { return m_repeatRate; }
    float meanEntropy() const { return m_meanEntropy; }
    float meanFisherKl() const { return m_meanFisherKl; }

signals:
    void socketPathChanged();
    void tokenizerPathChanged();
    void lensPathChanged();
    void accentColorChanged();
    void telemetryChanged();
    void outputChanged();

protected:
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;

private:
    struct LensBundle;

    void openSocket();
    void closeSocket();
    void onSocketReadable();
    void handlePacket(const std::uint8_t *data, std::size_t len);
    void handleTokenPacket(const std::uint8_t *data, std::size_t len);
    void appendDecodedText(const QString &text);
    void decodeLensDepths(const std::uint16_t *bf, int H);
    void rebuildWordAnchors();

    QString m_socketPath = "/tmp/squidling-taps.sock";
    QString m_tokenizerPath;
    QString m_lensPath;
    QColor m_accent = QColor("#2de2e6");
    int m_fd = -1;
    QSocketNotifier *m_notifier = nullptr;
    QTimer m_animTimer;
    bool m_telemetryDirty = false;
    bool m_outputDirty = false;

    std::shared_ptr<const TokenDecoder> m_decoder;
    std::shared_ptr<const LensBundle> m_lens;
    std::shared_ptr<std::atomic<bool>> m_lensBusy = std::make_shared<std::atomic<bool>>(false);
    bool m_lensActive = false;
    double m_fisherSurprisal = 0.0;
    int m_convergeDepth = 3;
    std::int64_t m_lastLensDecodeMs = 0;
    std::array<DepthPred, 4> m_depthPreds{};
    std::array<float, 32> m_causalSpec{};
    std::array<float, 32> m_causalMeanNu{};
    std::array<float, 3> m_depthCos{1.f, 1.f, 1.f};
    std::deque<int> m_convHistory;
    std::deque<DepthSnapshot> m_depthHistory;
    std::deque<CausalPoint> m_causalHistory;
    std::vector<WordAnchor> m_wordAnchors;
    LensMeta m_lensMeta;
    float m_latestCausalConc = 0.f;
    float m_repeatRate = 0.f;
    float m_meanEntropy = 0.f;
    float m_meanFisherKl = 0.f;
    static constexpr std::size_t kMaxConvHistory = 60;
    static constexpr std::size_t kMaxDepthHistory = 36;
    static constexpr std::size_t kMaxCausalHistory = 180;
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
