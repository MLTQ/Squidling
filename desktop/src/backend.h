#pragma once

#include <QElapsedTimer>
#include <QMap>
#include <QNetworkAccessManager>
#include <QObject>
#include <QProcess>
#include <QStringList>
#include <QTimer>
#include <QVariantList>

class Backend : public QObject {
    Q_OBJECT

    // Engine runtime state
    Q_PROPERTY(QString repoDir READ repoDir CONSTANT)
    Q_PROPERTY(bool running READ running NOTIFY processChanged)
    Q_PROPERTY(bool healthy READ healthy NOTIFY healthChanged)
    Q_PROPERTY(qint64 pid READ pid NOTIFY processChanged)
    Q_PROPERTY(QString activeModel READ activeModel NOTIFY healthChanged)
    Q_PROPERTY(QString statusText READ statusText NOTIFY statusChanged)
    Q_PROPERTY(QString cliPreview READ cliPreview NOTIFY configChanged)
    Q_PROPERTY(QString logsText READ logsText NOTIFY logsChanged)

    // Hardware telemetry
    Q_PROPERTY(QVariantList gpus READ gpus NOTIFY gpusChanged)
    Q_PROPERTY(double vramPrimaryGb READ vramPrimaryGb NOTIFY configChanged)
    Q_PROPERTY(double vramSidecarGb READ vramSidecarGb NOTIFY configChanged)
    Q_PROPERTY(double kvKibPerTok READ kvKibPerTok NOTIFY configChanged)

    // Loader configuration
    Q_PROPERTY(int loopPasses READ loopPasses WRITE setLoopPasses NOTIFY configChanged)
    Q_PROPERTY(QString specMode READ specMode WRITE setSpecMode NOTIFY configChanged)
    Q_PROPERTY(double specThreshold READ specThreshold WRITE setSpecThreshold NOTIFY configChanged)
    Q_PROPERTY(QString kvMode READ kvMode WRITE setKvMode NOTIFY configChanged)
    Q_PROPERTY(bool kvSidecar READ kvSidecar WRITE setKvSidecar NOTIFY configChanged)
    Q_PROPERTY(int maxCtx READ maxCtx WRITE setMaxCtx NOTIFY configChanged)
    Q_PROPERTY(bool denseFp8 READ denseFp8 WRITE setDenseFp8 NOTIFY configChanged)
    Q_PROPERTY(bool embedCpu READ embedCpu WRITE setEmbedCpu NOTIFY configChanged)
    Q_PROPERTY(bool noVision READ noVision WRITE setNoVision NOTIFY configChanged)
    Q_PROPERTY(int expertsFp4 READ expertsFp4 WRITE setExpertsFp4 NOTIFY configChanged)
    Q_PROPERTY(QString esWeights READ esWeights WRITE setEsWeights NOTIFY configChanged)
    Q_PROPERTY(QString host READ host WRITE setHost NOTIFY configChanged)
    Q_PROPERTY(int port READ port WRITE setPort NOTIFY configChanged)
    Q_PROPERTY(QString cudaDevices READ cudaDevices WRITE setCudaDevices NOTIFY configChanged)
    Q_PROPERTY(QString tapSocket READ tapSocket WRITE setTapSocket NOTIFY configChanged)
    Q_PROPERTY(QVariantList overlays READ overlays NOTIFY assetsChanged)

    // Live zero-restart affect steering
    Q_PROPERTY(QVariantList affects READ affects NOTIFY affectsChanged)
    Q_PROPERTY(QString steerMode READ steerMode WRITE setSteerMode NOTIFY steeringChanged)
    Q_PROPERTY(int steerTopK READ steerTopK WRITE setSteerTopK NOTIFY steeringChanged)
    Q_PROPERTY(double lastApplyMs READ lastApplyMs NOTIFY steeringChanged)
    Q_PROPERTY(int activeSteerCount READ activeSteerCount NOTIFY steeringChanged)
    Q_PROPERTY(QString steerError READ steerError NOTIFY steeringChanged)

    // Live 3-way probe
    Q_PROPERTY(bool probing READ probing NOTIFY probeChanged)
    Q_PROPERTY(QString probeLess READ probeLess NOTIFY probeChanged)
    Q_PROPERTY(QString probeNeutral READ probeNeutral NOTIFY probeChanged)
    Q_PROPERTY(QString probeMore READ probeMore NOTIFY probeChanged)

    // Custom affect neuron discovery
    Q_PROPERTY(bool discovering READ discovering NOTIFY discoverChanged)
    Q_PROPERTY(bool discoverError READ discoverError NOTIFY discoverChanged)
    Q_PROPERTY(QString discoverStatus READ discoverStatus NOTIFY discoverChanged)

public:
    explicit Backend(QObject *parent = nullptr);
    ~Backend() override;

    QString repoDir() const { return m_repoDir; }
    bool running() const { return m_proc.state() != QProcess::NotRunning; }
    bool healthy() const { return m_healthy; }
    qint64 pid() const { return running() ? m_proc.processId() : 0; }
    QString activeModel() const { return m_activeModel; }
    QString statusText() const;
    QString cliPreview() const;
    QString logsText() const { return m_logs.join('\n'); }

    QVariantList gpus() const { return m_gpus; }
    double vramPrimaryGb() const;
    double vramSidecarGb() const;
    double kvKibPerTok() const;

    int loopPasses() const { return m_loopPasses; }
    void setLoopPasses(int v);
    QString specMode() const { return m_specMode; }
    void setSpecMode(const QString &v);
    double specThreshold() const { return m_specThreshold; }
    void setSpecThreshold(double v);
    QString kvMode() const { return m_kvMode; }
    void setKvMode(const QString &v);
    bool kvSidecar() const { return m_kvSidecar; }
    void setKvSidecar(bool v);
    int maxCtx() const { return m_maxCtx; }
    void setMaxCtx(int v);
    bool denseFp8() const { return m_denseFp8; }
    void setDenseFp8(bool v);
    bool embedCpu() const { return m_embedCpu; }
    void setEmbedCpu(bool v);
    bool noVision() const { return m_noVision; }
    void setNoVision(bool v);
    int expertsFp4() const { return m_expertsFp4; }
    void setExpertsFp4(int v);
    QString esWeights() const { return m_esWeights; }
    void setEsWeights(const QString &v);
    QString host() const { return m_host; }
    void setHost(const QString &v);
    int port() const { return m_port; }
    void setPort(int v);
    QString cudaDevices() const { return m_cudaDevices; }
    void setCudaDevices(const QString &v);
    QString tapSocket() const { return m_tapSocket; }
    void setTapSocket(const QString &v);
    QVariantList overlays() const { return m_overlays; }

    QVariantList affects() const { return m_affects; }
    QString steerMode() const { return m_steerMode; }
    void setSteerMode(const QString &v);
    int steerTopK() const { return m_steerTopK; }
    void setSteerTopK(int v);
    double lastApplyMs() const { return m_lastApplyMs; }
    int activeSteerCount() const;
    QString steerError() const { return m_steerError; }

    bool probing() const { return m_probing; }
    QString probeLess() const { return m_probeLess; }
    QString probeNeutral() const { return m_probeNeutral; }
    QString probeMore() const { return m_probeMore; }

    bool discovering() const { return m_discovering; }
    bool discoverError() const { return m_discoverError; }
    QString discoverStatus() const { return m_discoverStatus; }

    Q_INVOKABLE void applyPreset(const QString &id);
    Q_INVOKABLE void toggleEngine();
    Q_INVOKABLE void startEngine();
    Q_INVOKABLE void stopEngine();
    Q_INVOKABLE void restartEngine();
    Q_INVOKABLE void refreshAssets();
    Q_INVOKABLE void clearLogs();
    Q_INVOKABLE void copyCli();

    Q_INVOKABLE void setAffectStrength(const QString &slug, double value);
    Q_INVOKABLE void resetAffects();
    Q_INVOKABLE void runProbe(const QString &slug, const QString &prompt);
    Q_INVOKABLE void discoverAffect(const QString &label, const QString &description);
    Q_INVOKABLE void cancelDiscover();
    Q_INVOKABLE void clearDiscoverStatus();
    Q_INVOKABLE void deleteAffect(const QString &slug);

signals:
    void processChanged();
    void healthChanged();
    void statusChanged();
    void configChanged();
    void logsChanged();
    void gpusChanged();
    void assetsChanged();
    void affectsChanged();
    void steeringChanged();
    void probeChanged();
    void discoverChanged();
    void affectDiscovered(const QString &slug);

private:
    QString detectRepoDir() const;
    QString resolvePath(const QString &rel) const;
    QStringList buildServeArgs() const;
    void appendLog(const QString &line);
    void pollGpus();
    void pollHealth();
    void scheduleSteeringApply();
    void pushSteeringNow();
    void runNextProbeStep();
    void launchDiscoverProcess();

    QString m_repoDir;
    QProcess m_proc;
    QProcess m_gpuProc;
    QProcess m_discoverProc;
    QTimer m_gpuTimer;
    QTimer m_healthTimer;
    QTimer m_steerDebounce;
    QNetworkAccessManager m_net;

    bool m_healthy = false;
    bool m_healthInFlight = false;
    bool m_restartPending = false;
    QString m_activeModel;
    QStringList m_logs;
    QVariantList m_gpus;
    QVariantList m_overlays;
    QVariantList m_affects;

    // Loader config (defaults to fast 3P evolved RSI + tree spec on RTX 4090)
    int m_loopPasses = 3;
    QString m_specMode = "tree";       // "off" | "linear" | "tree"
    double m_specThreshold = 0.65;
    QString m_kvMode = "loopdelta";    // "loopdelta" | "tq4" | "fp8" | "bf16"
    bool m_kvSidecar = false;
    int m_maxCtx = 131072;
    bool m_denseFp8 = true;
    bool m_embedCpu = true;
    bool m_noVision = false;
    int m_expertsFp4 = 4;
    QString m_esWeights;
    QString m_host = "127.0.0.1";
    int m_port = 8003;
    QString m_cudaDevices = "1";
    QString m_tapSocket = "/tmp/squidling-taps.sock";

    // Steering state
    QMap<QString, double> m_strengths;
    QString m_steerMode = "both";
    int m_steerTopK = 512;
    double m_lastApplyMs = -1.0;
    QString m_steerError;

    // Async 3-step live probe state
    bool m_probing = false;
    int m_probeStep = 0;
    QString m_probePath;
    QString m_probePrompt;
    QString m_probeLess;
    QString m_probeNeutral;
    QString m_probeMore;

    // Async custom affect neuron discovery state
    bool m_discovering = false;
    bool m_discoverError = false;
    bool m_discoverWaitStop = false;
    bool m_discoverResumeEngine = false;
    bool m_discoverOomSeen = false;
    QString m_discoverStatus;
    QString m_discoverPendingLabel;
    QString m_discoverPendingDesc;
    QString m_discoverSlug;
};
