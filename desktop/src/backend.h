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
    Q_PROPERTY(bool modelLoaded READ modelLoaded NOTIFY healthChanged)
    Q_PROPERTY(QString modelState READ modelState NOTIFY healthChanged)
    Q_PROPERTY(bool modelBusy READ modelBusy NOTIFY healthChanged)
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
    Q_PROPERTY(bool startUnloaded READ startUnloaded WRITE setStartUnloaded NOTIFY configChanged)
    Q_PROPERTY(bool autoLoad READ autoLoad WRITE setAutoLoad NOTIFY configChanged)
    Q_PROPERTY(int expertsFp4 READ expertsFp4 WRITE setExpertsFp4 NOTIFY configChanged)
    Q_PROPERTY(QString expertsQuant READ expertsQuant WRITE setExpertsQuant NOTIFY configChanged)
    Q_PROPERTY(QString esWeights READ esWeights WRITE setEsWeights NOTIFY configChanged)
    Q_PROPERTY(QString host READ host WRITE setHost NOTIFY configChanged)
    Q_PROPERTY(int port READ port WRITE setPort NOTIFY configChanged)
    Q_PROPERTY(QString cudaDevices READ cudaDevices WRITE setCudaDevices NOTIFY configChanged)
    Q_PROPERTY(QString tapSocket READ tapSocket WRITE setTapSocket NOTIFY configChanged)
    Q_PROPERTY(QVariantList overlays READ overlays NOTIFY assetsChanged)
    Q_PROPERTY(QVariantList expertQuants READ expertQuants NOTIFY assetsChanged)

    // Live zero-restart affect steering
    Q_PROPERTY(QVariantList affects READ affects NOTIFY affectsChanged)
    Q_PROPERTY(QString steerMode READ steerMode WRITE setSteerMode NOTIFY steeringChanged)
    Q_PROPERTY(int steerTopK READ steerTopK WRITE setSteerTopK NOTIFY steeringChanged)
    Q_PROPERTY(double lastApplyMs READ lastApplyMs NOTIFY steeringChanged)
    Q_PROPERTY(int activeSteerCount READ activeSteerCount NOTIFY steeringChanged)
    Q_PROPERTY(QString steerError READ steerError NOTIFY steeringChanged)
    Q_PROPERTY(bool principalGuardAvailable READ principalGuardAvailable NOTIFY affectsChanged)
    Q_PROPERTY(double principalGuardStrength READ principalGuardStrength NOTIFY steeringChanged)

    // Live 3-way probe
    Q_PROPERTY(bool probing READ probing NOTIFY probeChanged)
    Q_PROPERTY(QString probeLess READ probeLess NOTIFY probeChanged)
    Q_PROPERTY(QString probeNeutral READ probeNeutral NOTIFY probeChanged)
    Q_PROPERTY(QString probeMore READ probeMore NOTIFY probeChanged)

    // Custom affect neuron discovery
    Q_PROPERTY(bool discovering READ discovering NOTIFY discoverChanged)
    Q_PROPERTY(bool discoverError READ discoverError NOTIFY discoverChanged)
    Q_PROPERTY(QString discoverStatus READ discoverStatus NOTIFY discoverChanged)

    // Optical Dose ("DeepDream Visual Drug") synthesizer & live 3-way A/B tester
    Q_PROPERTY(QVariantList opticalDoses READ opticalDoses NOTIFY opticalDosesChanged)
    Q_PROPERTY(bool opticalSynthesizing READ opticalSynthesizing NOTIFY opticalSynthChanged)
    Q_PROPERTY(bool opticalError READ opticalError NOTIFY opticalSynthChanged)
    Q_PROPERTY(QString opticalStatus READ opticalStatus NOTIFY opticalSynthChanged)
    Q_PROPERTY(double opticalProgress READ opticalProgress NOTIFY opticalSynthChanged)
    Q_PROPERTY(int opticalStep READ opticalStep NOTIFY opticalSynthChanged)
    Q_PROPERTY(int opticalTotalSteps READ opticalTotalSteps NOTIFY opticalSynthChanged)
    Q_PROPERTY(double opticalLiveCos READ opticalLiveCos NOTIFY opticalSynthChanged)
    Q_PROPERTY(QString opticalLiveSlug READ opticalLiveSlug NOTIFY opticalSynthChanged)
    Q_PROPERTY(QString opticalPreviewUrl READ opticalPreviewUrl NOTIFY opticalSynthChanged)
    Q_PROPERTY(QString opticalPlaceboPreviewUrl READ opticalPlaceboPreviewUrl NOTIFY opticalSynthChanged)

    Q_PROPERTY(bool opticalTesting READ opticalTesting NOTIFY opticalTestChanged)
    Q_PROPERTY(bool opticalVisionBlocked READ opticalVisionBlocked NOTIFY opticalTestChanged)
    Q_PROPERTY(QString opticalAbError READ opticalAbError NOTIFY opticalTestChanged)
    Q_PROPERTY(QString opticalAbTextOnly READ opticalAbTextOnly NOTIFY opticalTestChanged)
    Q_PROPERTY(QString opticalAbPlacebo READ opticalAbPlacebo NOTIFY opticalTestChanged)
    Q_PROPERTY(QString opticalAbDose READ opticalAbDose NOTIFY opticalTestChanged)
    Q_PROPERTY(double opticalAbTextMs READ opticalAbTextMs NOTIFY opticalTestChanged)
    Q_PROPERTY(double opticalAbPlaceboMs READ opticalAbPlaceboMs NOTIFY opticalTestChanged)
    Q_PROPERTY(double opticalAbDoseMs READ opticalAbDoseMs NOTIFY opticalTestChanged)

    // Live zero-restart Lexotomy (Vocab Surgery on W_U "Mouth" and W_E "Ears")
    Q_PROPERTY(double lexCotAlpha READ lexCotAlpha WRITE setLexCotAlpha NOTIFY lexotomyChanged)
    Q_PROPERTY(double lexCotThinkBlend READ lexCotThinkBlend WRITE setLexCotThinkBlend NOTIFY lexotomyChanged)
    Q_PROPERTY(bool lexPresetDeslop READ lexPresetDeslop NOTIFY lexotomyChanged)
    Q_PROPERTY(bool lexPresetAntiSyc READ lexPresetAntiSyc NOTIFY lexotomyChanged)
    Q_PROPERTY(bool lexPresetUkDialect READ lexPresetUkDialect NOTIFY lexotomyChanged)
    Q_PROPERTY(bool lexPresetAsciiFirewall READ lexPresetAsciiFirewall NOTIFY lexotomyChanged)
    Q_PROPERTY(bool lexPresetCalibDemo READ lexPresetCalibDemo NOTIFY lexotomyChanged)
    Q_PROPERTY(QVariantList lexCustomOps READ lexCustomOps NOTIFY lexotomyChanged)
    Q_PROPERTY(int lexWuRows READ lexWuRows NOTIFY lexotomyChanged)
    Q_PROPERTY(int lexWeRows READ lexWeRows NOTIFY lexotomyChanged)
    Q_PROPERTY(double lexApplyMs READ lexApplyMs NOTIFY lexotomyChanged)
    Q_PROPERTY(QString lexError READ lexError NOTIFY lexotomyChanged)
    Q_PROPERTY(int lexActiveCount READ lexActiveCount NOTIFY lexotomyChanged)

    Q_PROPERTY(bool lexProbing READ lexProbing NOTIFY lexProbeChanged)
    Q_PROPERTY(QString lexProbeError READ lexProbeError NOTIFY lexProbeChanged)
    Q_PROPERTY(QString lexProbeStock READ lexProbeStock NOTIFY lexProbeChanged)
    Q_PROPERTY(QString lexProbeEdited READ lexProbeEdited NOTIFY lexProbeChanged)
    Q_PROPERTY(int lexProbeStockToks READ lexProbeStockToks NOTIFY lexProbeChanged)
    Q_PROPERTY(int lexProbeEditedToks READ lexProbeEditedToks NOTIFY lexProbeChanged)
    Q_PROPERTY(double lexProbeStockMs READ lexProbeStockMs NOTIFY lexProbeChanged)
    Q_PROPERTY(double lexProbeEditedMs READ lexProbeEditedMs NOTIFY lexProbeChanged)

    // Native C++/CUDA L5 Modality Bus (Zero-Gradient Whisper -> Ridge -> Layer 5)
    Q_PROPERTY(QVariantList busAdapters READ busAdapters NOTIFY busChanged)
    Q_PROPERTY(bool busLoaded READ busLoaded NOTIFY busChanged)
    Q_PROPERTY(bool busEncoderLoaded READ busEncoderLoaded NOTIFY busChanged)
    Q_PROPERTY(QString busActivePath READ busActivePath NOTIFY busChanged)
    Q_PROPERTY(QString busActiveLabel READ busActiveLabel NOTIFY busChanged)
    Q_PROPERTY(QString busEncoderPath READ busEncoderPath NOTIFY busChanged)
    Q_PROPERTY(int busLayer READ busLayer NOTIFY busChanged)
    Q_PROPERTY(QString busPoint READ busPoint NOTIFY busChanged)
    Q_PROPERTY(int busSlots READ busSlots NOTIFY busChanged)
    Q_PROPERTY(double busValCos READ busValCos NOTIFY busChanged)
    Q_PROPERTY(double busValR2 READ busValR2 NOTIFY busChanged)
    Q_PROPERTY(QString busError READ busError NOTIFY busChanged)

    Q_PROPERTY(bool busFitting READ busFitting NOTIFY busFitChanged)
    Q_PROPERTY(bool busFitError READ busFitError NOTIFY busFitChanged)
    Q_PROPERTY(QString busFitStatus READ busFitStatus NOTIFY busFitChanged)

    Q_PROPERTY(bool busOracleRunning READ busOracleRunning NOTIFY busOracleChanged)
    Q_PROPERTY(QString busOracleStatus READ busOracleStatus NOTIFY busOracleChanged)
    Q_PROPERTY(QVariantList busOracleProbes READ busOracleProbes NOTIFY busOracleChanged)

    Q_PROPERTY(bool busRecording READ busRecording NOTIFY busProbeChanged)
    Q_PROPERTY(QString busAudioPath READ busAudioPath NOTIFY busProbeChanged)
    Q_PROPERTY(QString busAudioInfo READ busAudioInfo NOTIFY busProbeChanged)
    Q_PROPERTY(bool busProbing READ busProbing NOTIFY busProbeChanged)
    Q_PROPERTY(QString busProbeError READ busProbeError NOTIFY busProbeChanged)
    Q_PROPERTY(QString busProbeAudioOut READ busProbeAudioOut NOTIFY busProbeChanged)
    Q_PROPERTY(QString busProbePlaceboOut READ busProbePlaceboOut NOTIFY busProbeChanged)
    Q_PROPERTY(double busProbeAudioMs READ busProbeAudioMs NOTIFY busProbeChanged)
    Q_PROPERTY(double busProbePlaceboMs READ busProbePlaceboMs NOTIFY busProbeChanged)

public:
    explicit Backend(QObject *parent = nullptr);
    ~Backend() override;

    QString repoDir() const { return m_repoDir; }
    bool running() const { return m_proc.state() != QProcess::NotRunning; }
    bool healthy() const { return m_healthy; }
    bool modelLoaded() const { return m_modelLoaded; }
    QString modelState() const { return m_modelState; }
    bool modelBusy() const { return m_modelOpInFlight || m_modelState == "loading" || m_modelState == "unloading"; }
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
    bool startUnloaded() const { return m_startUnloaded; }
    void setStartUnloaded(bool v);
    bool autoLoad() const { return m_autoLoad; }
    void setAutoLoad(bool v);
    int expertsFp4() const { return m_expertsFp4; }
    void setExpertsFp4(int v);
    QString expertsQuant() const { return m_expertsQuant; }
    void setExpertsQuant(const QString &v);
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
    QVariantList expertQuants() const { return m_expertQuants; }

    QVariantList affects() const { return m_affects; }
    QString steerMode() const { return m_steerMode; }
    void setSteerMode(const QString &v);
    int steerTopK() const { return m_steerTopK; }
    void setSteerTopK(int v);
    double lastApplyMs() const { return m_lastApplyMs; }
    int activeSteerCount() const;
    QString steerError() const { return m_steerError; }
    bool principalGuardAvailable() const;
    double principalGuardStrength() const { return m_strengths.value("system_loyalty", 0.0); }

    bool probing() const { return m_probing; }
    QString probeLess() const { return m_probeLess; }
    QString probeNeutral() const { return m_probeNeutral; }
    QString probeMore() const { return m_probeMore; }

    bool discovering() const { return m_discovering; }
    bool discoverError() const { return m_discoverError; }
    QString discoverStatus() const { return m_discoverStatus; }

    QVariantList opticalDoses() const { return m_opticalDoses; }
    bool opticalSynthesizing() const { return m_opticalSynthesizing; }
    bool opticalError() const { return m_opticalError; }
    QString opticalStatus() const { return m_opticalStatus; }
    double opticalProgress() const { return m_opticalProgress; }
    int opticalStep() const { return m_opticalStep; }
    int opticalTotalSteps() const { return m_opticalTotalSteps; }
    double opticalLiveCos() const { return m_opticalLiveCos; }
    QString opticalLiveSlug() const { return m_opticalLiveSlug; }
    QString opticalPreviewUrl() const { return m_opticalPreviewUrl; }
    QString opticalPlaceboPreviewUrl() const { return m_opticalPlaceboPreviewUrl; }

    bool opticalTesting() const { return m_opticalTesting; }
    bool opticalVisionBlocked() const { return m_opticalVisionBlocked; }
    QString opticalAbError() const { return m_opticalAbError; }
    QString opticalAbTextOnly() const { return m_opticalAbTextOnly; }
    QString opticalAbPlacebo() const { return m_opticalAbPlacebo; }
    QString opticalAbDose() const { return m_opticalAbDose; }
    double opticalAbTextMs() const { return m_opticalAbTextMs; }
    double opticalAbPlaceboMs() const { return m_opticalAbPlaceboMs; }
    double opticalAbDoseMs() const { return m_opticalAbDoseMs; }

    double lexCotAlpha() const { return m_lexCotAlpha; }
    void setLexCotAlpha(double v);
    double lexCotThinkBlend() const { return m_lexCotThinkBlend; }
    void setLexCotThinkBlend(double v);
    bool lexPresetDeslop() const { return m_lexPresetDeslop; }
    bool lexPresetAntiSyc() const { return m_lexPresetAntiSyc; }
    bool lexPresetUkDialect() const { return m_lexPresetUkDialect; }
    bool lexPresetAsciiFirewall() const { return m_lexPresetAsciiFirewall; }
    bool lexPresetCalibDemo() const { return m_lexPresetCalibDemo; }
    QVariantList lexCustomOps() const { return m_lexCustomOps; }
    int lexWuRows() const { return m_lexWuRows; }
    int lexWeRows() const { return m_lexWeRows; }
    double lexApplyMs() const { return m_lexApplyMs; }
    QString lexError() const { return m_lexError; }
    int lexActiveCount() const;

    bool lexProbing() const { return m_lexProbing; }
    QString lexProbeError() const { return m_lexProbeError; }
    QString lexProbeStock() const { return m_lexProbeStock; }
    QString lexProbeEdited() const { return m_lexProbeEdited; }
    int lexProbeStockToks() const { return m_lexProbeStockToks; }
    int lexProbeEditedToks() const { return m_lexProbeEditedToks; }
    double lexProbeStockMs() const { return m_lexProbeStockMs; }
    double lexProbeEditedMs() const { return m_lexProbeEditedMs; }

    QVariantList busAdapters() const { return m_busAdapters; }
    bool busLoaded() const { return m_busLoaded; }
    bool busEncoderLoaded() const { return m_busEncoderLoaded; }
    QString busActivePath() const { return m_busActivePath; }
    QString busActiveLabel() const { return m_busActiveLabel; }
    QString busEncoderPath() const { return m_busEncoderPath; }
    int busLayer() const { return m_busLayer; }
    QString busPoint() const { return m_busPoint; }
    int busSlots() const { return m_busSlots; }
    double busValCos() const { return m_busValCos; }
    double busValR2() const { return m_busValR2; }
    QString busError() const { return m_busError; }

    bool busFitting() const { return m_busFitting; }
    bool busFitError() const { return m_busFitError; }
    QString busFitStatus() const { return m_busFitStatus; }

    bool busOracleRunning() const { return m_busOracleRunning; }
    QString busOracleStatus() const { return m_busOracleStatus; }
    QVariantList busOracleProbes() const { return m_busOracleProbes; }

    bool busRecording() const { return m_busRecording; }
    QString busAudioPath() const { return m_busAudioPath; }
    QString busAudioInfo() const { return m_busAudioInfo; }
    bool busProbing() const { return m_busProbing; }
    QString busProbeError() const { return m_busProbeError; }
    QString busProbeAudioOut() const { return m_busProbeAudioOut; }
    QString busProbePlaceboOut() const { return m_busProbePlaceboOut; }
    double busProbeAudioMs() const { return m_busProbeAudioMs; }
    double busProbePlaceboMs() const { return m_busProbePlaceboMs; }

    Q_INVOKABLE void applyPreset(const QString &id);
    Q_INVOKABLE void toggleEngine();
    Q_INVOKABLE void startEngine();
    Q_INVOKABLE void stopEngine();
    Q_INVOKABLE void restartEngine();
    Q_INVOKABLE void loadModel();
    Q_INVOKABLE void unloadModel(bool force = false);
    Q_INVOKABLE void toggleModelLoaded();
    Q_INVOKABLE void refreshAssets();
    Q_INVOKABLE void clearLogs();
    Q_INVOKABLE void copyCli();
    Q_INVOKABLE void copyText(const QString &text);

    Q_INVOKABLE void setAffectStrength(const QString &slug, double value);
    Q_INVOKABLE void togglePrincipalGuard();
    Q_INVOKABLE void resetAffects();
    Q_INVOKABLE void runProbe(const QString &slug, const QString &prompt);
    Q_INVOKABLE void discoverAffect(const QString &label, const QString &description);
    Q_INVOKABLE void cancelDiscover();
    Q_INVOKABLE void clearDiscoverStatus();
    Q_INVOKABLE void deleteAffect(const QString &slug);

    Q_INVOKABLE void synthesizeOpticalDose(const QString &label, const QString &prompt,
                                           int size, int maxFreq, double decay,
                                           int steps, const QString &mode, int seed);
    Q_INVOKABLE void cancelOpticalSynth();
    Q_INVOKABLE void clearOpticalStatus();
    Q_INVOKABLE void deleteOpticalDose(const QString &slug);
    Q_INVOKABLE void runOpticalAB(const QString &slug, const QString &prompt,
                                  double temperature = 0.0, bool doseOnly = false);
    Q_INVOKABLE void copyOpticalImage(const QString &absPath);
    Q_INVOKABLE void openOpticalFolder();
    Q_INVOKABLE void enableVisionAndRestart();

    Q_INVOKABLE void cycleCotDial();
    Q_INVOKABLE void setLexCotPreset(double alpha, double thinkBlend);
    Q_INVOKABLE void toggleLexPreset(const QString &name);
    Q_INVOKABLE void addLexScaleOp(const QString &tokensCsv, double alpha, bool isWe);
    Q_INVOKABLE void addLexGraftOp(const QString &srcToken, const QString &dstToken, double alpha, double beta);
    Q_INVOKABLE void addLexAliasOp(const QString &srcToken, const QString &dstToken, double alpha);
    Q_INVOKABLE void lexotomyQuickScaleId(int tokenId, const QString &tokenText, double alpha);
    Q_INVOKABLE void removeLexCustomOp(int index);
    Q_INVOKABLE void resetAllLexotomy();
    Q_INVOKABLE void runLexotomyAbTest(const QString &prompt, bool thinking = true);

    Q_INVOKABLE void refreshBusAdapters();
    Q_INVOKABLE void syncBusStatus();
    Q_INVOKABLE void loadBusAdapter(const QString &path, const QString &encoderPath = QString());
    Q_INVOKABLE void unloadBusAdapter();
    Q_INVOKABLE void deleteBusAdapter(const QString &path);
    Q_INVOKABLE void fitBusAdapter(const QString &label, const QString &dataset, int layer, const QString &point,
                                   int slotCount, double alpha, const QString &encoderPath);
    Q_INVOKABLE void runBusOracle();
    Q_INVOKABLE void recordBusMic(int seconds = 4);
    Q_INVOKABLE void stopBusMic();
    Q_INVOKABLE void selectBusAudioFile(const QString &fileUrlOrPath);
    Q_INVOKABLE void runBusProbe(const QString &audioPathOrPreset, const QString &prompt, int chunks,
                                 bool zeroText, bool runPlacebo, bool thinking);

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
    void opticalDosesChanged();
    void opticalSynthChanged();
    void opticalTestChanged();
    void opticalSynthesized(const QString &slug);
    void lexotomyChanged();
    void lexProbeChanged();
    void busChanged();
    void busFitChanged();
    void busOracleChanged();
    void busProbeChanged();

private:
    QString detectRepoDir() const;
    QString serveBinaryPath() const;
    QString resolvePath(const QString &rel) const;
    QStringList buildServeArgs() const;
    void appendLog(const QString &line);
    void pollGpus();
    void pollHealth();
    void scheduleSteeringApply();
    void pushSteeringNow();
    void scheduleLexotomyApply();
    void pushLexotomyNow();
    QJsonObject buildLexotomyPayload() const;
    void runNextLexAbStep();
    void runNextProbeStep();
    void launchDiscoverProcess();
    void refreshOpticalDoses();
    void runNextOpticalAbStep();
    void runNextBusProbeStep();
    void applyBusInfoJson(const QJsonObject &obj);

    QString m_repoDir;
    QProcess m_proc;
    QProcess m_gpuProc;
    QProcess m_discoverProc;
    QProcess m_opticalProc;
    QTimer m_gpuTimer;
    QTimer m_healthTimer;
    QTimer m_steerDebounce;
    QNetworkAccessManager m_net;

    bool m_healthy = false;
    bool m_modelLoaded = false;
    QString m_modelState = "offline";
    bool m_modelOpInFlight = false;
    bool m_healthInFlight = false;
    bool m_restartPending = false;
    QString m_activeModel;
    QStringList m_logs;
    QVariantList m_gpus;
    QVariantList m_overlays;
    QVariantList m_expertQuants;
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
    bool m_startUnloaded = false;
    bool m_autoLoad = false;
    int m_expertsFp4 = 4;
    QString m_expertsQuant;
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

    // Optical Dose synthesizer & live 3-way A/B test state
    QVariantList m_opticalDoses;
    bool m_opticalSynthesizing = false;
    bool m_opticalError = false;
    bool m_opticalOomSeen = false;
    QString m_opticalStatus;
    double m_opticalProgress = 0.0;
    int m_opticalStep = 0;
    int m_opticalTotalSteps = 600;
    double m_opticalLiveCos = 0.0;
    QString m_opticalLiveSlug;
    QString m_opticalPreviewUrl;
    QString m_opticalPlaceboPreviewUrl;
    int m_opticalPreviewRev = 0;

    bool m_opticalTesting = false;
    bool m_opticalVisionBlocked = false;
    bool m_opticalAbDoseOnly = false;
    int m_opticalAbStep = 0;
    double m_opticalAbTemp = 0.0;
    QString m_opticalAbPrompt;
    QString m_opticalAbDosePath;
    QString m_opticalAbPlaceboPath;
    QString m_opticalAbError;
    QString m_opticalAbTextOnly;
    QString m_opticalAbPlacebo;
    QString m_opticalAbDose;
    double m_opticalAbTextMs = -1.0;
    double m_opticalAbPlaceboMs = -1.0;
    double m_opticalAbDoseMs = -1.0;

    // Live Lexotomy state
    QTimer m_lexDebounce;
    double m_lexCotAlpha = 1.0;
    double m_lexCotThinkBlend = 0.0;
    bool m_lexPresetDeslop = false;
    bool m_lexPresetAntiSyc = false;
    bool m_lexPresetUkDialect = false;
    bool m_lexPresetAsciiFirewall = false;
    bool m_lexPresetCalibDemo = false;
    QVariantList m_lexCustomOps;
    int m_lexWuRows = 0;
    int m_lexWeRows = 0;
    double m_lexApplyMs = -1.0;
    QString m_lexError;

    // Live 2-way Lexotomy A/B probe
    bool m_lexProbing = false;
    int m_lexProbeStep = 0;
    bool m_lexProbeThinking = true;
    QString m_lexProbePrompt;
    QString m_lexProbeError;
    QString m_lexProbeStock;
    QString m_lexProbeEdited;
    int m_lexProbeStockToks = 0;
    int m_lexProbeEditedToks = 0;
    double m_lexProbeStockMs = -1.0;
    double m_lexProbeEditedMs = -1.0;

    // Native L5 Modality Bus state
    QProcess m_busRecProc;
    QTimer m_busRecTimer;
    QVariantList m_busAdapters;
    bool m_busLoaded = false;
    bool m_busEncoderLoaded = false;
    QString m_busActivePath;
    QString m_busActiveLabel;
    QString m_busEncoderPath;
    int m_busLayer = 5;
    QString m_busPoint = "post";
    int m_busSlots = 4;
    double m_busValCos = 0.0;
    double m_busValR2 = 0.0;
    QString m_busError;

    bool m_busFitting = false;
    bool m_busFitError = false;
    QString m_busFitStatus;

    bool m_busOracleRunning = false;
    QString m_busOracleStatus;
    QVariantList m_busOracleProbes;

    bool m_busRecording = false;
    QString m_busAudioPath;
    QString m_busAudioInfo;
    bool m_busProbing = false;
    int m_busProbeStep = 0;
    bool m_busProbeRunPlacebo = true;
    bool m_busProbeZeroText = false;
    bool m_busProbeThinking = false;
    int m_busProbeChunks = 1;
    QString m_busProbeSource;
    QString m_busProbePrompt;
    QString m_busProbeError;
    QString m_busProbeAudioOut;
    QString m_busProbePlaceboOut;
    double m_busProbeAudioMs = -1.0;
    double m_busProbePlaceboMs = -1.0;
};
