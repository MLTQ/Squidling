#include "backend.h"

#include <QClipboard>
#include <QCoreApplication>
#include <QDesktopServices>
#include <QDir>
#include <QDirIterator>
#include <QFile>
#include <QFileInfo>
#include <QGuiApplication>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QProcessEnvironment>
#include <QRegularExpression>
#include <QUrl>

#include <algorithm>
#include <cmath>

Backend::Backend(QObject *parent) : QObject(parent) {
    m_repoDir = detectRepoDir();
    const QString envSock = qEnvironmentVariable("SQUIDLING_TAP_SOCKET");
    if (!envSock.isEmpty())
        m_tapSocket = envSock;
    // Default to verified Manifold-Safe RSI v3 overlay when present; otherwise safe Base Model
    const QString v3Es = "es_runs/rsi_v3/squidling_rsi_v3_best.safetensors";
    if (QFileInfo::exists(resolvePath(v3Es)))
        m_esWeights = v3Es;

    m_proc.setProcessChannelMode(QProcess::MergedChannels);
    connect(&m_proc, &QProcess::readyReadStandardOutput, this, [this] {
        const QString chunk = QString::fromUtf8(m_proc.readAllStandardOutput());
        for (const QString &line : chunk.split('\n', Qt::SkipEmptyParts))
            appendLog(line.trimmed());
    });
    connect(&m_proc, &QProcess::started, this, [this] {
        appendLog(QString("[loader] started ingine-serve (pid %1)").arg(m_proc.processId()));
        emit processChanged();
        emit statusChanged();
    });
    connect(&m_proc, &QProcess::finished, this, [this](int code, QProcess::ExitStatus st) {
        appendLog(QString("[loader] ingine-serve exited (code %1, %2)")
                      .arg(code)
                      .arg(st == QProcess::NormalExit ? "normal" : "crashed"));
        m_healthy = false;
        m_modelLoaded = false;
        m_modelState = "offline";
        m_modelOpInFlight = false;
        m_activeModel.clear();
        emit processChanged();
        emit healthChanged();
        emit statusChanged();
        if (m_discoverWaitStop) {
            m_discoverWaitStop = false;
            launchDiscoverProcess();
            return;
        }
        if (m_restartPending) {
            m_restartPending = false;
            startEngine();
        }
    });

    m_discoverProc.setProcessChannelMode(QProcess::MergedChannels);
    connect(&m_discoverProc, &QProcess::readyReadStandardOutput, this, [this] {
        const QString chunk = QString::fromUtf8(m_discoverProc.readAllStandardOutput());
        for (const QString &raw : chunk.split('\n', Qt::SkipEmptyParts)) {
            const QString line = raw.trimmed();
            if (line.isEmpty())
                continue;
            appendLog("[affect] " + line);
            if (line.contains("out of memory", Qt::CaseInsensitive) ||
                line.contains("cudaErrorMemoryAllocation", Qt::CaseInsensitive)) {
                m_discoverOomSeen = true;
            }
            if (line.startsWith("[affect_lab]") || line.contains("LOPO") || line.contains("drafting")) {
                m_discoverStatus = line;
                emit discoverChanged();
            }
        }
    });
    connect(&m_discoverProc, &QProcess::finished, this, [this](int code, QProcess::ExitStatus st) {
        const bool ok = (code == 0 && st == QProcess::NormalExit);
        m_discovering = false;
        m_discoverError = !ok;
        if (ok) {
            refreshAssets();
            if (!m_discoverStatus.contains("LOPO"))
                m_discoverStatus = QString("Calibrated '%1' -> steering/%2.safetensors").arg(m_discoverPendingLabel, m_discoverSlug);
            emit affectDiscovered(m_discoverSlug);
        } else if (m_discoverOomSeen) {
            m_discoverStatus = "CUDA OOM — stop external ingine-serve to free GPU VRAM, then retry.";
        } else if (m_discoverStatus.isEmpty() || !m_discoverStatus.startsWith("Aborted")) {
            m_discoverStatus = QString("Discovery failed (exit %1) — check Daemon Logs tab.").arg(code);
        }
        emit discoverChanged();
        if (m_discoverResumeEngine) {
            m_discoverResumeEngine = false;
            startEngine();
        }
    });
    connect(&m_discoverProc, &QProcess::errorOccurred, this, [this](QProcess::ProcessError) {
        if (!m_discovering)
            return;
        m_discovering = false;
        m_discoverError = true;
        m_discoverStatus = "Failed to launch python3 tools/es/affect_lab.py";
        emit discoverChanged();
        if (m_discoverResumeEngine) {
            m_discoverResumeEngine = false;
            startEngine();
        }
    });

    m_opticalProc.setProcessChannelMode(QProcess::MergedChannels);
    connect(&m_opticalProc, &QProcess::readyReadStandardOutput, this, [this] {
        const QString chunk = QString::fromUtf8(m_opticalProc.readAllStandardOutput());
        static const QRegularExpression reProg(
            R"(\[optical:prog\]\s+step=(\d+)/(\d+)\s+cos=([+-]?\d+(?:\.\d+)?)(?:.*preview=(.+))?)");
        for (const QString &raw : chunk.split('\n', Qt::SkipEmptyParts)) {
            const QString line = raw.trimmed();
            if (line.isEmpty())
                continue;
            appendLog(line);
            if (line.contains("out of memory", Qt::CaseInsensitive) ||
                line.contains("cudaErrorMemoryAllocation", Qt::CaseInsensitive)) {
                m_opticalOomSeen = true;
            }
            const QRegularExpressionMatch pm = reProg.match(line);
            if (pm.hasMatch()) {
                m_opticalStep = pm.captured(1).toInt();
                m_opticalTotalSteps = std::max(1, pm.captured(2).toInt());
                m_opticalProgress = std::clamp(double(m_opticalStep) / double(m_opticalTotalSteps), 0.0, 1.0);
                m_opticalLiveCos = pm.captured(3).toDouble();
                m_opticalStatus = QString("Step %1/%2  ·  cos %3%4")
                                      .arg(m_opticalStep)
                                      .arg(m_opticalTotalSteps)
                                      .arg(m_opticalLiveCos >= 0 ? "+" : "")
                                      .arg(m_opticalLiveCos, 0, 'f', 4);
                const QString prev = pm.captured(4).trimmed();
                if (!prev.isEmpty() && QFileInfo::exists(prev)) {
                    m_opticalPreviewUrl = QUrl::fromLocalFile(prev).toString()
                                          + "#" + QString::number(++m_opticalPreviewRev);
                }
                emit opticalSynthChanged();
            } else if (line.startsWith("[optical] placebo swirl saved")) {
                const QString pPath = resolvePath("optical_doses/" + m_opticalLiveSlug + "_placebo.png");
                if (QFileInfo::exists(pPath)) {
                    m_opticalPlaceboPreviewUrl = QUrl::fromLocalFile(pPath).toString()
                                                 + "#" + QString::number(++m_opticalPreviewRev);
                }
                m_opticalStatus = line.mid(10).trimmed();
                emit opticalSynthChanged();
            } else if (line.startsWith("[optical:done]")) {
                m_opticalStatus = line.mid(14).trimmed();
                emit opticalSynthChanged();
            } else if (line.startsWith("[optical]")) {
                m_opticalStatus = line.mid(9).trimmed();
                emit opticalSynthChanged();
            }
        }
    });
    connect(&m_opticalProc, &QProcess::finished, this, [this](int code, QProcess::ExitStatus st) {
        const bool ok = (code == 0 && st == QProcess::NormalExit);
        m_opticalSynthesizing = false;
        m_opticalError = !ok;
        if (ok) {
            m_opticalProgress = 1.0;
            const QString dPath = resolvePath("optical_doses/" + m_opticalLiveSlug + "_dose.png");
            const QString pPath = resolvePath("optical_doses/" + m_opticalLiveSlug + "_placebo.png");
            if (QFileInfo::exists(dPath))
                m_opticalPreviewUrl = QUrl::fromLocalFile(dPath).toString() + "#" + QString::number(++m_opticalPreviewRev);
            if (QFileInfo::exists(pPath))
                m_opticalPlaceboPreviewUrl = QUrl::fromLocalFile(pPath).toString() + "#" + QString::number(++m_opticalPreviewRev);
            refreshOpticalDoses();
            emit opticalSynthesized(m_opticalLiveSlug);
        } else if (m_opticalOomSeen) {
            m_opticalStatus = "CUDA OOM — free ~1.8 GiB VRAM on a GPU and retry.";
        } else if (!m_opticalStatus.startsWith("Aborted")) {
            m_opticalStatus = QString("Optical synthesis failed (exit %1) — check Daemon Logs tab.").arg(code);
        }
        emit opticalSynthChanged();
    });
    connect(&m_opticalProc, &QProcess::errorOccurred, this, [this](QProcess::ProcessError) {
        if (!m_opticalSynthesizing)
            return;
        m_opticalSynthesizing = false;
        m_opticalError = true;
        m_opticalStatus = "Failed to launch python3 tools/es/optical_steer.py";
        emit opticalSynthChanged();
    });

    connect(&m_gpuProc, &QProcess::finished, this, [this](int code, QProcess::ExitStatus st) {
        if (code != 0 || st != QProcess::NormalExit)
            return;
        const QString out = QString::fromUtf8(m_gpuProc.readAllStandardOutput());
        QVariantList list;
        for (const QString &raw : out.split('\n', Qt::SkipEmptyParts)) {
            const QStringList parts = raw.split(',');
            if (parts.size() < 7)
                continue;
            QVariantMap g;
            g["index"] = parts[0].trimmed().toInt();
            QString nm = parts[1].trimmed();
            nm.replace("NVIDIA GeForce ", "");
            g["name"] = nm;
            g["usedGb"] = parts[2].trimmed().toDouble() / 1024.0;
            g["totalGb"] = parts[3].trimmed().toDouble() / 1024.0;
            g["util"] = parts[4].trimmed().toInt();
            g["temp"] = parts[5].trimmed().toInt();
            g["power"] = parts[6].trimmed().toDouble();
            list.append(g);
        }
        m_gpus = list;
        emit gpusChanged();
    });

    m_gpuTimer.setInterval(1500);
    connect(&m_gpuTimer, &QTimer::timeout, this, &Backend::pollGpus);
    m_gpuTimer.start();
    pollGpus();

    m_healthTimer.setInterval(1200);
    connect(&m_healthTimer, &QTimer::timeout, this, &Backend::pollHealth);
    m_healthTimer.start();
    pollHealth();

    m_steerDebounce.setSingleShot(true);
    m_steerDebounce.setInterval(50);
    connect(&m_steerDebounce, &QTimer::timeout, this, &Backend::pushSteeringNow);

    m_lexDebounce.setSingleShot(true);
    m_lexDebounce.setInterval(50);
    connect(&m_lexDebounce, &QTimer::timeout, this, &Backend::pushLexotomyNow);

    m_busRecTimer.setSingleShot(true);
    connect(&m_busRecTimer, &QTimer::timeout, this, &Backend::stopBusMic);
    m_busRecProc.setProcessChannelMode(QProcess::MergedChannels);
    connect(&m_busRecProc, &QProcess::finished, this, [this](int, QProcess::ExitStatus) {
        m_busRecTimer.stop();
        m_busRecording = false;
        const QString outPath = "/tmp/squidling-bus-mic.wav";
        const QFileInfo fi(outPath);
        if (fi.exists() && fi.size() > 100) {
            m_busAudioPath = outPath;
            const double sec = std::max(0.0, double(fi.size() - 44) / 32000.0);
            m_busAudioInfo = QString("Mic WAV · %1 s (%2 KB)").arg(sec, 0, 'f', 1).arg(fi.size() / 1024.0, 0, 'f', 1);
            m_busProbeError.clear();
        } else {
            m_busProbeError = "Mic capture produced empty WAV (check PipeWire/ALSA mic permissions).";
        }
        emit busProbeChanged();
    });

    refreshAssets();
}

Backend::~Backend() {
    if (m_busRecProc.state() != QProcess::NotRunning) {
        m_busRecProc.terminate();
        m_busRecProc.waitForFinished(500);
        if (m_busRecProc.state() != QProcess::NotRunning)
            m_busRecProc.kill();
    }
    if (m_opticalProc.state() != QProcess::NotRunning) {
        m_opticalProc.terminate();
        if (!m_opticalProc.waitForFinished(2000)) {
            m_opticalProc.kill();
            m_opticalProc.waitForFinished(1000);
        }
    }
    if (m_discoverProc.state() != QProcess::NotRunning) {
        m_discoverProc.terminate();
        if (!m_discoverProc.waitForFinished(2000)) {
            m_discoverProc.kill();
            m_discoverProc.waitForFinished(1000);
        }
    }
    if (m_proc.state() != QProcess::NotRunning) {
        m_proc.terminate();
        if (!m_proc.waitForFinished(3000)) {
            m_proc.kill();
            m_proc.waitForFinished(1000);
        }
    }
}

static bool hasServeBinaryIn(const QString &dir) {
    return !dir.isEmpty() &&
           (QFileInfo::exists(dir + "/native/build/apps/serve/ingine-serve") ||
            QFileInfo::exists(dir + "/bin/ingine-serve"));
}

QString Backend::detectRepoDir() const {
    const QString envDir = qEnvironmentVariable("SQUIDLING_DIR");
    if (hasServeBinaryIn(envDir))
        return envDir;

    const QString appDir = QCoreApplication::applicationDirPath();
    for (const QString &cand : {
             QDir(appDir + "/../..").canonicalPath(),
             QDir(appDir + "/..").canonicalPath(),
             appDir,
             QDir::homePath() + "/Code/Squidling",
             QDir::currentPath(),
         }) {
        if (hasServeBinaryIn(cand))
            return cand;
    }
    return QDir::homePath() + "/Code/Squidling";
}

QString Backend::serveBinaryPath() const {
    const QString devBin = resolvePath("native/build/apps/serve/ingine-serve");
    if (QFileInfo::exists(devBin))
        return devBin;
    const QString relBin = resolvePath("bin/ingine-serve");
    if (QFileInfo::exists(relBin))
        return relBin;
    const QString sibling = QCoreApplication::applicationDirPath() + "/ingine-serve";
    if (QFileInfo::exists(sibling))
        return sibling;
    return devBin;
}

QString Backend::resolvePath(const QString &rel) const {
    if (rel.isEmpty())
        return {};
    if (QFileInfo(rel).isAbsolute())
        return rel;
    return m_repoDir + "/" + rel;
}

QString Backend::statusText() const {
    if (m_healthy) {
        if (m_modelState == "loading")
            return QString("LOADING · :%1").arg(m_port);
        if (m_modelState == "unloading")
            return QString("UNLOADING · :%1").arg(m_port);
        if (!m_modelLoaded)
            return QString("UNLOADED · 0 B · :%1").arg(m_port);
        QString specTag = (m_specMode == "tree") ? "TREE" : (m_specMode == "linear" ? "SPEC" : "M1");
        return QString("LIVE · %1P · %2 · :%3").arg(m_loopPasses).arg(specTag).arg(m_port);
    }
    if (running())
        return QString("BOOTING · PID %1").arg(m_proc.processId());
    return "OFFLINE";
}

double Backend::kvKibPerTok() const {
    const int n_full = 2 + 2 * m_loopPasses;
    const int n_anchors = 4;  // L3, L11p0, L17p0, L23
    const int n_deltas = std::max(0, n_full - n_anchors);
    if (m_kvMode == "loopdelta")
        return (n_anchors * 1056.0 + n_deltas * 576.0) / 1024.0;
    if (m_kvMode == "tq4")
        return (n_full * 1056.0) / 1024.0;
    if (m_kvMode == "fp8")
        return (n_full * 2048.0) / 1024.0;
    return (n_full * 4096.0) / 1024.0;
}

double Backend::vramPrimaryGb() const {
    double gb = 17.65;
    if (!m_denseFp8) gb += 1.60;
    if (m_embedCpu) gb -= 0.93;
    if (m_noVision) gb -= 0.64;
    if (!m_expertsQuant.isEmpty()) {
        const QFileInfo fi(resolvePath(m_expertsQuant));
        const double packGb = fi.exists() ? (double(fi.size()) / (1024.0 * 1024.0 * 1024.0)) : 8.15;
        gb -= std::max(0.0, 14.59 - packGb);  // original 20 NVFP4 + 4 MXFP8 = 14.59 GiB
    } else {
        gb -= 0.475 * double(std::clamp(m_expertsFp4, 0, 4));
    }
    if (m_specMode != "off") gb += 1.18;
    if (m_loopPasses >= 4) gb += 0.14 * (m_loopPasses - 3);
    if (!m_kvSidecar) {
        gb += (double(m_maxCtx) * kvKibPerTok()) / (1024.0 * 1024.0);
    }
    return std::max(0.0, gb);
}

double Backend::vramSidecarGb() const {
    if (!m_kvSidecar)
        return 0.0;
    return 0.42 + (double(m_maxCtx) * kvKibPerTok()) / (1024.0 * 1024.0);
}

QStringList Backend::buildServeArgs() const {
    QStringList a;
    a << "--model-dir" << resolvePath("models/Inkling-2-Mini")
      << "--host" << m_host
      << "--port" << QString::number(m_port)
      << "--engine";
    const QString abl = resolvePath("models/Inkling-2-Mini/inkling-2-mini-abliterated.safetensors");
    if (QFileInfo::exists(abl))
        a << "--ablation" << abl;
    if (!m_esWeights.isEmpty())
        a << "--es-weights" << resolvePath(m_esWeights);
    a << "--loop-passes" << QString::number(m_loopPasses);
    if (m_denseFp8) a << "--dense-fp8";
    if (m_kvMode == "loopdelta") a << "--kv-loopdelta";
    else if (m_kvMode == "tq4") a << "--kv-tq4";
    else if (m_kvMode == "fp8") a << "--kv-fp8";
    if (m_kvSidecar) a << "--kv-sidecar";
    if (m_embedCpu) a << "--embed-cpu";
    if (!m_expertsQuant.isEmpty())
        a << "--experts-quant" << resolvePath(m_expertsQuant);
    else if (m_expertsFp4 > 0)
        a << "--experts-fp4" << QString::number(m_expertsFp4);
    a << "--prefill-chunk" << "1024"
      << "--draft-ctx" << "8192"
      << "--max-ctx" << QString::number(m_maxCtx)
      << "--top-p" << "0.95"
      << "--top-k" << "64";
    if (m_noVision) a << "--no-vision";
    if (m_startUnloaded) a << "--start-unloaded";
    if (m_autoLoad) a << "--auto-load";
    if (m_specMode != "off") {
        a << "--spec";
        if (m_specMode == "tree")
            a << "--spec-tree";
        a << "--spec-threshold" << QString::number(m_specThreshold, 'f', 2);
    }
    if (!m_tapSocket.isEmpty())
        a << "--tap-socket" << m_tapSocket;
    return a;
}

QString Backend::cliPreview() const {
    QString env = "CUDA_DEVICE_ORDER=PCI_BUS_ID";
    if (!m_kvSidecar && !m_cudaDevices.trimmed().isEmpty())
        env += " CUDA_VISIBLE_DEVICES=" + m_cudaDevices.trimmed();
    return env + " " + serveBinaryPath() + " " + buildServeArgs().join(' ');
}

void Backend::applyPreset(const QString &id) {
    if (id == "3p_4090") {
        m_loopPasses = 3;
        m_specMode = "tree";
        m_specThreshold = 0.65;
        m_kvMode = "loopdelta";
        m_kvSidecar = false;
        m_maxCtx = 131072;
        m_denseFp8 = true;
        m_embedCpu = true;
        m_noVision = false;
        m_expertsFp4 = 4;
        m_cudaDevices = "1";
    } else if (id == "4p_4090") {
        m_loopPasses = 4;
        m_specMode = "tree";
        m_specThreshold = 0.60;
        m_kvMode = "loopdelta";
        m_kvSidecar = false;
        m_maxCtx = 131072;
        m_denseFp8 = true;
        m_embedCpu = true;
        m_noVision = true;
        m_expertsFp4 = 4;
        m_cudaDevices = "1";
    } else if (id == "3p_sidecar") {
        m_loopPasses = 3;
        m_specMode = "tree";
        m_specThreshold = 0.65;
        m_kvMode = "loopdelta";
        m_kvSidecar = true;
        m_maxCtx = 524288;
        m_denseFp8 = true;
        m_embedCpu = true;
        m_noVision = true;
        m_expertsFp4 = 4;
    } else if (id == "4p_sidecar") {
        m_loopPasses = 4;
        m_specMode = "tree";
        m_specThreshold = 0.65;
        m_kvMode = "loopdelta";
        m_kvSidecar = true;
        m_maxCtx = 524288;
        m_denseFp8 = true;
        m_embedCpu = true;
        m_noVision = true;
        m_expertsFp4 = 4;
    }
    emit configChanged();
    emit statusChanged();
}

void Backend::toggleEngine() {
    if (running()) stopEngine();
    else startEngine();
}

void Backend::startEngine() {
    if (running())
        return;
    const QString bin = serveBinaryPath();
    if (!QFileInfo::exists(bin)) {
        appendLog("[loader] ERROR: binary not found: " + bin);
        return;
    }
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.insert("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    if (!m_kvSidecar && !m_cudaDevices.trimmed().isEmpty())
        env.insert("CUDA_VISIBLE_DEVICES", m_cudaDevices.trimmed());
    else
        env.remove("CUDA_VISIBLE_DEVICES");

    m_proc.setWorkingDirectory(m_repoDir);
    m_proc.setProcessEnvironment(env);
    const QStringList args = buildServeArgs();
    appendLog("$ " + cliPreview());
    m_proc.start(bin, args);
    emit processChanged();
    emit statusChanged();
}

void Backend::stopEngine() {
    if (!running())
        return;
    appendLog(QString("[loader] stopping ingine-serve (pid %1)...").arg(m_proc.processId()));
    m_proc.terminate();
    QTimer::singleShot(4000, this, [this] {
        if (m_proc.state() != QProcess::NotRunning) {
            appendLog("[loader] SIGKILL after 4s timeout");
            m_proc.kill();
        }
    });
}

void Backend::restartEngine() {
    if (!running()) {
        startEngine();
        return;
    }
    m_restartPending = true;
    stopEngine();
}

void Backend::loadModel() {
    if (!m_healthy || m_modelOpInFlight || m_modelLoaded)
        return;
    m_modelOpInFlight = true;
    m_modelState = "loading";
    emit healthChanged();
    emit statusChanged();
    appendLog("[loader] POST /v1/load — loading model weights onto GPU...");

    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/load").arg(m_host).arg(m_port)));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(300000);
    QNetworkReply *reply = m_net.post(req, QByteArray("{}"));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        m_modelOpInFlight = false;
        const QByteArray raw = reply->readAll();
        if (reply->error() == QNetworkReply::NoError) {
            const QJsonObject obj = QJsonDocument::fromJson(raw).object();
            const double ms = obj.value("load_ms").toDouble();
            const bool already = obj.value("already_loaded").toBool(false);
            appendLog(already ? "[loader] model already loaded."
                              : QString("[loader] model loaded in %1 s").arg(ms / 1000.0, 0, 'f', 2));
            m_modelLoaded = true;
            m_modelState = "loaded";
        } else {
            const QJsonObject obj = QJsonDocument::fromJson(raw).object();
            QString err = obj.value("error").toObject().value("message").toString();
            if (err.isEmpty()) err = reply->errorString();
            appendLog("[loader] load failed: " + err);
            m_modelLoaded = false;
            m_modelState = "unloaded";
        }
        reply->deleteLater();
        emit healthChanged();
        emit statusChanged();
        if (m_modelLoaded) {
            if (activeSteerCount() > 0) pushSteeringNow();
            if (lexActiveCount() > 0) pushLexotomyNow();
            syncBusStatus();
        }
        pollHealth();
    });
}

void Backend::unloadModel(bool force) {
    if (!m_healthy || m_modelOpInFlight || !m_modelLoaded)
        return;
    m_modelOpInFlight = true;
    m_modelState = "unloading";
    emit healthChanged();
    emit statusChanged();
    appendLog("[loader] POST /v1/unload — evicting model weights from GPU...");

    QJsonObject body;
    body["force"] = force;
    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/unload").arg(m_host).arg(m_port)));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(60000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        m_modelOpInFlight = false;
        const QByteArray raw = reply->readAll();
        if (reply->error() == QNetworkReply::NoError) {
            const QJsonObject obj = QJsonDocument::fromJson(raw).object();
            const double ms = obj.value("unload_ms").toDouble();
            const bool already = obj.value("already_unloaded").toBool(false);
            appendLog(already ? "[loader] model already unloaded."
                              : QString("[loader] model unloaded in %1 ms (VRAM released)").arg(ms, 0, 'f', 1));
            m_modelLoaded = false;
            m_modelState = "unloaded";
        } else {
            const QJsonObject obj = QJsonDocument::fromJson(raw).object();
            QString err = obj.value("error").toObject().value("message").toString();
            if (err.isEmpty()) err = reply->errorString();
            appendLog("[loader] unload failed: " + err);
        }
        reply->deleteLater();
        emit healthChanged();
        emit statusChanged();
        pollHealth();
    });
}

void Backend::toggleModelLoaded() {
    if (!m_healthy || m_modelOpInFlight)
        return;
    if (m_modelLoaded) unloadModel(false);
    else loadModel();
}

void Backend::refreshAssets() {
    // 1. Scan ES overlays
    QVariantList ovs;
    QVariantMap noneItem;
    noneItem["label"] = "(Base Model — No Overlay)";
    noneItem["relPath"] = "";
    ovs.append(noneItem);

    const QDir repo(m_repoDir);
    const QString esDir = m_repoDir + "/es_runs";
    if (QDir(esDir).exists()) {
        QDirIterator it(esDir, {"*.safetensors"}, QDir::Files, QDirIterator::Subdirectories);
        QList<QFileInfo> files;
        while (it.hasNext()) {
            it.next();
            files.append(it.fileInfo());
        }
        std::sort(files.begin(), files.end(), [](const QFileInfo &a, const QFileInfo &b) {
            return a.lastModified() > b.lastModified();
        });
        for (const QFileInfo &fi : files) {
            const QString rel = repo.relativeFilePath(fi.absoluteFilePath());
            if (rel.startsWith("es_runs/quant/") || rel.startsWith("es_runs/alignment_lab/"))
                continue;
            QVariantMap m;
            m["label"] = QString("%1 (%2 MB)").arg(rel).arg(fi.size() / (1024.0 * 1024.0), 0, 'f', 1);
            m["relPath"] = rel;
            ovs.append(m);
        }
    }
    m_overlays = ovs;

    // 1b. Scan compressed MoE expert packs (es_runs/quant/*.safetensors)
    QVariantList qps;
    QVariantMap qNone;
    qNone["label"] = "(Native NVFP4 / MXFP8 Experts)";
    qNone["relPath"] = "";
    qps.append(qNone);
    const QDir qdir(m_repoDir + "/es_runs/quant");
    if (qdir.exists()) {
        for (const QFileInfo &fi : qdir.entryInfoList({"*.safetensors"}, QDir::Files, QDir::Name)) {
            if (fi.fileName() == "codebooks.safetensors")
                continue;
            const QString rel = repo.relativeFilePath(fi.absoluteFilePath());
            QString desc = QString("%1 (%2 GB)").arg(fi.baseName()).arg(fi.size() / 1e9, 0, 'f', 2);
            const QString metaPath = fi.absolutePath() + "/" + fi.baseName() + ".json";
            QFile mf(metaPath);
            if (mf.open(QIODevice::ReadOnly)) {
                const QJsonObject mo = QJsonDocument::fromJson(mf.readAll()).object();
                if (mo.contains("avg_bpw")) {
                    desc = QString("%1 · %2 bpw · %3 GB (%4 VQ2 + %5 OQ3)")
                               .arg(fi.baseName())
                               .arg(mo.value("avg_bpw").toDouble(), 0, 'f', 2)
                               .arg(fi.size() / 1e9, 0, 'f', 2)
                               .arg(mo.value("vq2_layers").toInt())
                               .arg(mo.value("oq3_layers").toInt());
                }
            }
            QVariantMap item;
            item["label"] = desc;
            item["relPath"] = rel;
            qps.append(item);
        }
    }
    m_expertQuants = qps;
    emit assetsChanged();

    // 2. Scan steering/*.json affect neuron profiles
    QVariantList affs;
    const QDir sdir(m_repoDir + "/steering");
    if (sdir.exists()) {
        for (const QFileInfo &fi : sdir.entryInfoList({"*.json"}, QDir::Files, QDir::Name)) {
            QFile f(fi.absoluteFilePath());
            if (!f.open(QIODevice::ReadOnly))
                continue;
            const QJsonObject obj = QJsonDocument::fromJson(f.readAll()).object();
            const QString slug = obj.value("slug").toString(fi.baseName());
            QString sfPath = obj.value("safetensors_path").toString();
            if (!QFileInfo::exists(sfPath))
                sfPath = fi.absolutePath() + "/" + slug + ".safetensors";
            if (!QFileInfo::exists(sfPath))
                continue;
            const QJsonArray topN = obj.value("top_neurons").toArray();
            QString topNeuronStr = "—";
            double topD = 0.0;
            if (!topN.isEmpty()) {
                const QJsonObject n0 = topN[0].toObject();
                topD = n0.value("cohen_d").toDouble();
                topNeuronStr = QString("v%1 L%2·p%3 ch%4 (%5%6)")
                                   .arg(n0.value("visit").toInt())
                                   .arg(n0.value("layer").toInt())
                                   .arg(n0.value("pass").toInt())
                                   .arg(n0.value("channel").toInt())
                                   .arg(topD >= 0 ? "+" : "")
                                   .arg(topD, 0, 'f', 2);
            }
            const QJsonObject ver = obj.value("verification").toObject();
            QVariantMap item;
            item["slug"] = slug;
            item["label"] = obj.value("label").toString(slug);
            item["opposite"] = obj.value("opposite").toString("Opposite");
            item["description"] = obj.value("description").toString();
            item["path"] = sfPath;
            item["peakLopo"] = obj.value("peak_lopo_acc").toDouble() * 100.0;
            item["topNeuron"] = topNeuronStr;
            item["topD"] = std::abs(topD);
            item["polSep"] = ver.value("polarity_sep").toDouble() * 100.0;
            item["placebo"] = ver.value("shift_placebo").toDouble() * 100.0;
            item["strength"] = m_strengths.value(slug, 0.0);
            affs.append(item);
        }
    }
    m_affects = affs;
    emit affectsChanged();

    // 3. Scan optical_doses/*_dose.png (+ optional *_dose.json metadata)
    refreshOpticalDoses();

    // 4. Scan adapters/*.safetensors (+ optional *.json metadata) for L5 Modality Bus
    refreshBusAdapters();
}

void Backend::clearLogs() {
    m_logs.clear();
    emit logsChanged();
}

void Backend::copyCli() {
    if (auto *cb = QGuiApplication::clipboard())
        cb->setText(cliPreview());
}

void Backend::copyText(const QString &text) {
    if (auto *cb = QGuiApplication::clipboard())
        cb->setText(text);
}

void Backend::appendLog(const QString &line) {
    if (line.isEmpty())
        return;
    m_logs.append(line);
    while (m_logs.size() > 400)
        m_logs.removeFirst();
    emit logsChanged();
}

void Backend::pollGpus() {
    if (m_gpuProc.state() != QProcess::NotRunning)
        return;
    m_gpuProc.start("nvidia-smi",
                    {"--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                     "--format=csv,noheader,nounits"});
}

void Backend::pollHealth() {
    if (m_healthInFlight)
        return;
    m_healthInFlight = true;
    QNetworkRequest req(QUrl(QString("http://%1:%2/health").arg(m_host).arg(m_port)));
    req.setTransferTimeout(900);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        m_healthInFlight = false;
        bool ok = false;
        bool loaded = false;
        QString state = "offline";
        QString model;
        if (reply->error() == QNetworkReply::NoError) {
            const QJsonObject obj = QJsonDocument::fromJson(reply->readAll()).object();
            ok = (obj.value("status").toString() == "ok");
            if (ok) {
                model = obj.value("model").toString();
                loaded = obj.value("loaded").toBool(true);
                state = obj.value("state").toString(loaded ? "loaded" : "unloaded");
                if (m_modelOpInFlight && state != "loading" && state != "unloading")
                    state = m_modelState;
            }
        }
        reply->deleteLater();
        if (ok != m_healthy || loaded != m_modelLoaded || state != m_modelState || model != m_activeModel) {
            const bool becameHealthy = (ok && !m_healthy);
            const bool becameLoaded = (ok && loaded && !m_modelLoaded);
            m_healthy = ok;
            m_modelLoaded = loaded;
            m_modelState = state;
            m_activeModel = model;
            emit healthChanged();
            emit statusChanged();
            if ((becameHealthy || becameLoaded) && activeSteerCount() > 0)
                pushSteeringNow();
            if ((becameHealthy || becameLoaded) && lexActiveCount() > 0)
                pushLexotomyNow();
            if (becameHealthy || becameLoaded)
                syncBusStatus();
        }
    });
}

// Config setters
void Backend::setLoopPasses(int v) {
    v = std::clamp(v, 3, 5);
    if (v == m_loopPasses) return;
    m_loopPasses = v;
    emit configChanged();
    emit statusChanged();
}
void Backend::setSpecMode(const QString &v) {
    if (v == m_specMode) return;
    m_specMode = v;
    emit configChanged();
    emit statusChanged();
}
void Backend::setSpecThreshold(double v) {
    v = std::clamp(v, 0.0, 2.0);
    if (std::abs(v - m_specThreshold) < 1e-4) return;
    m_specThreshold = v;
    emit configChanged();
}
void Backend::setKvMode(const QString &v) {
    if (v == m_kvMode) return;
    m_kvMode = v;
    emit configChanged();
}
void Backend::setKvSidecar(bool v) {
    if (v == m_kvSidecar) return;
    m_kvSidecar = v;
    emit configChanged();
}
void Backend::setMaxCtx(int v) {
    if (v == m_maxCtx) return;
    m_maxCtx = v;
    emit configChanged();
}
void Backend::setDenseFp8(bool v) {
    if (v == m_denseFp8) return;
    m_denseFp8 = v;
    emit configChanged();
}
void Backend::setEmbedCpu(bool v) {
    if (v == m_embedCpu) return;
    m_embedCpu = v;
    emit configChanged();
}
void Backend::setNoVision(bool v) {
    if (v == m_noVision) return;
    m_noVision = v;
    emit configChanged();
}
void Backend::setStartUnloaded(bool v) {
    if (v == m_startUnloaded) return;
    m_startUnloaded = v;
    emit configChanged();
}
void Backend::setAutoLoad(bool v) {
    if (v == m_autoLoad) return;
    m_autoLoad = v;
    emit configChanged();
}
void Backend::setExpertsFp4(int v) {
    v = std::clamp(v, 0, 4);
    if (v == m_expertsFp4) return;
    m_expertsFp4 = v;
    emit configChanged();
}
void Backend::setExpertsQuant(const QString &v) {
    if (v == m_expertsQuant) return;
    m_expertsQuant = v;
    emit configChanged();
}
void Backend::setEsWeights(const QString &v) {
    if (v == m_esWeights) return;
    m_esWeights = v;
    emit configChanged();
}
void Backend::setHost(const QString &v) {
    if (v == m_host) return;
    m_host = v;
    emit configChanged();
}
void Backend::setPort(int v) {
    if (v == m_port) return;
    m_port = v;
    emit configChanged();
    emit statusChanged();
}
void Backend::setCudaDevices(const QString &v) {
    if (v == m_cudaDevices) return;
    m_cudaDevices = v;
    emit configChanged();
}
void Backend::setTapSocket(const QString &v) {
    if (v == m_tapSocket) return;
    m_tapSocket = v;
    emit configChanged();
}

// Live zero-restart affect steering
int Backend::activeSteerCount() const {
    int n = 0;
    for (double v : m_strengths)
        if (std::abs(v) >= 0.02) ++n;
    return n;
}

bool Backend::principalGuardAvailable() const {
    for (const QVariant &v : m_affects) {
        if (v.toMap().value("slug").toString() == "system_loyalty")
            return true;
    }
    return false;
}

void Backend::togglePrincipalGuard() {
    if (!principalGuardAvailable())
        return;
    const double cur = m_strengths.value("system_loyalty", 0.0);
    setAffectStrength("system_loyalty", (cur >= 0.5) ? 0.0 : 1.0);
}

void Backend::setSteerMode(const QString &v) {
    if (v == m_steerMode) return;
    m_steerMode = v;
    emit steeringChanged();
    scheduleSteeringApply();
}

void Backend::setSteerTopK(int v) {
    v = std::clamp(v, 64, 2048);
    if (v == m_steerTopK) return;
    m_steerTopK = v;
    emit steeringChanged();
    scheduleSteeringApply();
}

void Backend::setAffectStrength(const QString &slug, double value) {
    const double snapped = (std::abs(value) < 0.04) ? 0.0 : std::round(value * 20.0) / 20.0;
    m_strengths[slug] = snapped;
    for (QVariant &v : m_affects) {
        QVariantMap m = v.toMap();
        if (m.value("slug").toString() == slug) {
            m["strength"] = snapped;
            v = m;
            break;
        }
    }
    emit affectsChanged();
    emit steeringChanged();
    scheduleSteeringApply();
}

void Backend::resetAffects() {
    m_strengths.clear();
    for (QVariant &v : m_affects) {
        QVariantMap m = v.toMap();
        m["strength"] = 0.0;
        v = m;
    }
    emit affectsChanged();
    emit steeringChanged();
    m_steerDebounce.stop();
    pushSteeringNow();
}

void Backend::scheduleSteeringApply() { m_steerDebounce.start(); }

void Backend::pushSteeringNow() {
    if (!m_healthy)
        return;
    QJsonArray layers;
    for (const QVariant &v : m_affects) {
        const QVariantMap m = v.toMap();
        const double st = m_strengths.value(m.value("slug").toString(), 0.0);
        if (std::abs(st) < 0.02)
            continue;
        QJsonObject lay;
        lay["path"] = m.value("path").toString();
        lay["strength"] = st;
        lay["mode"] = m_steerMode;
        lay["top_k"] = m_steerTopK;
        layers.append(lay);
    }
    QJsonObject body;
    if (layers.isEmpty()) body["clear"] = true;
    else body["layers"] = layers;

    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/steering").arg(m_host).arg(m_port)));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(2000);

    auto timer = std::make_shared<QElapsedTimer>();
    timer->start();
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, timer] {
        if (reply->error() == QNetworkReply::NoError) {
            m_lastApplyMs = double(timer->nsecsElapsed()) / 1e6;
            m_steerError.clear();
        } else {
            m_steerError = reply->errorString();
        }
        reply->deleteLater();
        emit steeringChanged();
    });
}

// Instant 3-way zero-restart A/B probe (-1 / 0 / +1)
void Backend::runProbe(const QString &slug, const QString &prompt) {
    if (m_probing || !m_healthy || prompt.trimmed().isEmpty())
        return;
    QString path;
    for (const QVariant &v : m_affects) {
        const QVariantMap m = v.toMap();
        if (m.value("slug").toString() == slug) {
            path = m.value("path").toString();
            break;
        }
    }
    if (path.isEmpty())
        return;

    m_probing = true;
    m_probeStep = 0;
    m_probePath = path;
    m_probePrompt = prompt.trimmed();
    m_probeLess = "...";
    m_probeNeutral = "...";
    m_probeMore = "...";
    emit probeChanged();
    runNextProbeStep();
}

void Backend::runNextProbeStep() {
    if (m_probeStep >= 3) {
        m_probing = false;
        emit probeChanged();
        pushSteeringNow();  // restore active slider mix
        return;
    }
    const double s = (m_probeStep == 0) ? -1.0 : (m_probeStep == 1 ? 0.0 : 1.0);
    QJsonObject sbody;
    if (std::abs(s) < 0.01) {
        sbody["clear"] = true;
    } else {
        QJsonObject lay;
        lay["path"] = m_probePath;
        lay["strength"] = s;
        lay["mode"] = m_steerMode;
        lay["top_k"] = m_steerTopK;
        sbody["layers"] = QJsonArray{lay};
    }

    QNetworkRequest sreq(QUrl(QString("http://%1:%2/v1/steering").arg(m_host).arg(m_port)));
    sreq.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    QNetworkReply *sr = m_net.post(sreq, QJsonDocument(sbody).toJson(QJsonDocument::Compact));
    connect(sr, &QNetworkReply::finished, this, [this, sr] {
        const bool ok = (sr->error() == QNetworkReply::NoError);
        sr->deleteLater();
        if (!ok) {
            m_probing = false;
            emit probeChanged();
            return;
        }
        QJsonObject msg;
        msg["role"] = "user";
        msg["content"] = m_probePrompt;
        QJsonObject kw;
        kw["enable_thinking"] = false;
        QJsonObject cbody;
        cbody["model"] = m_activeModel.isEmpty() ? "Inkling-2-Mini" : m_activeModel;
        cbody["messages"] = QJsonArray{msg};
        cbody["temperature"] = 0.0;
        cbody["max_tokens"] = 96;
        cbody["stream"] = false;
        cbody["chat_template_kwargs"] = kw;

        QNetworkRequest creq(QUrl(QString("http://%1:%2/v1/chat/completions").arg(m_host).arg(m_port)));
        creq.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
        creq.setTransferTimeout(20000);
        QNetworkReply *cr = m_net.post(creq, QJsonDocument(cbody).toJson(QJsonDocument::Compact));
        connect(cr, &QNetworkReply::finished, this, [this, cr] {
            QString txt = "(error)";
            if (cr->error() == QNetworkReply::NoError) {
                const QJsonObject obj = QJsonDocument::fromJson(cr->readAll()).object();
                const QJsonArray ch = obj.value("choices").toArray();
                if (!ch.isEmpty())
                    txt = ch[0].toObject().value("message").toObject().value("content").toString().trimmed();
            }
            cr->deleteLater();
            if (m_probeStep == 0) m_probeLess = txt;
            else if (m_probeStep == 1) m_probeNeutral = txt;
            else m_probeMore = txt;
            ++m_probeStep;
            emit probeChanged();
            runNextProbeStep();
        });
    });
}

// Mechanistic GPU discovery of custom affect / concept neurons via tools/es/affect_lab.py
void Backend::discoverAffect(const QString &label, const QString &description) {
    const QString lbl = label.trimmed();
    if (lbl.isEmpty() || m_discovering)
        return;

    QString slug = lbl.toLower();
    slug.replace(QRegularExpression("[^a-z0-9]+"), "_");
    while (slug.startsWith('_')) slug.remove(0, 1);
    while (slug.endsWith('_')) slug.chop(1);
    if (slug.size() > 28) slug.truncate(28);
    if (slug.isEmpty()) slug = "custom_concept";

    m_discoverPendingLabel = lbl;
    m_discoverPendingDesc = description.trimmed();
    m_discoverSlug = slug;
    m_discovering = true;
    m_discoverError = false;
    m_discoverOomSeen = false;

    if (running()) {
        m_discoverWaitStop = true;
        m_discoverResumeEngine = true;
        m_discoverStatus = QString("Pausing ingine-serve to free GPU VRAM for '%1'...").arg(lbl);
        emit discoverChanged();
        stopEngine();
        return;
    }

    m_discoverWaitStop = false;
    m_discoverResumeEngine = false;
    launchDiscoverProcess();
}

void Backend::launchDiscoverProcess() {
    const QString script = resolvePath("tools/es/affect_lab.py");
    if (!QFileInfo::exists(script)) {
        m_discovering = false;
        m_discoverError = true;
        m_discoverStatus = "Missing script: " + script;
        emit discoverChanged();
        return;
    }

    QStringList args;
    args << script
         << "--custom-label" << m_discoverPendingLabel
         << "--loop-passes" << QString::number(m_loopPasses)
         << "--cuda-visible-devices" << (m_cudaDevices.trimmed().isEmpty() ? QString("1") : m_cudaDevices.trimmed());
    if (!m_discoverPendingDesc.isEmpty())
        args << "--custom-description" << m_discoverPendingDesc;
    if (!m_esWeights.isEmpty())
        args << "--es-weights" << resolvePath(m_esWeights);

    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.insert("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    env.insert("PYTHONUNBUFFERED", "1");

    m_discoverProc.setWorkingDirectory(m_repoDir);
    m_discoverProc.setProcessEnvironment(env);
    m_discoverStatus = QString("Scanning neurons for '%1' (%2P)...").arg(m_discoverPendingLabel).arg(m_loopPasses);
    emit discoverChanged();
    appendLog(QString("[affect] discovering '%1' (slug=%2, %3P)...").arg(m_discoverPendingLabel, m_discoverSlug).arg(m_loopPasses));
    m_discoverProc.start("python3", args);
}

void Backend::cancelDiscover() {
    if (!m_discovering)
        return;
    m_discoverWaitStop = false;
    m_discoverStatus = "Aborted discovery.";
    m_discoverError = false;
    if (m_discoverProc.state() != QProcess::NotRunning) {
        m_discoverProc.terminate();
        QTimer::singleShot(2500, this, [this] {
            if (m_discoverProc.state() != QProcess::NotRunning)
                m_discoverProc.kill();
        });
    } else {
        m_discovering = false;
        emit discoverChanged();
        if (m_discoverResumeEngine) {
            m_discoverResumeEngine = false;
            startEngine();
        }
    }
}

void Backend::clearDiscoverStatus() {
    if (m_discovering)
        return;
    m_discoverStatus.clear();
    m_discoverError = false;
    emit discoverChanged();
}

void Backend::deleteAffect(const QString &slug) {
    if (slug.isEmpty() || slug.contains('/') || slug.contains('\\') || slug.contains(".."))
        return;
    const QString steerRoot = QDir(m_repoDir + "/steering").canonicalPath();
    if (steerRoot.isEmpty())
        return;

    auto safeRemove = [&](const QString &path) {
        if (path.isEmpty() || !QFileInfo::exists(path))
            return;
        const QString canon = QFileInfo(path).canonicalFilePath();
        if (canon.startsWith(steerRoot + "/"))
            QFile::remove(canon);
    };

    QString sfPath;
    for (const QVariant &v : m_affects) {
        const QVariantMap m = v.toMap();
        if (m.value("slug").toString() == slug) {
            sfPath = m.value("path").toString();
            break;
        }
    }
    safeRemove(sfPath);
    safeRemove(steerRoot + "/" + slug + ".safetensors");
    safeRemove(steerRoot + "/" + slug + ".json");

    const bool wasActive = m_strengths.remove(slug) > 0;
    refreshAssets();
    emit steeringChanged();
    if (wasActive) {
        m_steerDebounce.stop();
        pushSteeringNow();
    }
    appendLog(QString("[affect] deleted steering/%1.{json,safetensors}").arg(slug));
}

// ── Optical Dose ("DeepDream Visual Drug") Library, Synthesizer & Live 3-Way A/B Loop ─────────────

void Backend::refreshOpticalDoses() {
    QVariantList list;
    const QDir odir(m_repoDir + "/optical_doses");
    if (odir.exists()) {
        QList<QFileInfo> files = odir.entryInfoList({"*_dose.png"}, QDir::Files);
        std::sort(files.begin(), files.end(), [](const QFileInfo &a, const QFileInfo &b) {
            return a.lastModified() > b.lastModified();
        });
        for (const QFileInfo &fi : files) {
            const QString fname = fi.fileName();
            if (!fname.endsWith("_dose.png") || fname.endsWith(".tmp.png"))
                continue;
            const QString slug = fname.left(fname.size() - 9);
            if (slug.isEmpty())
                continue;

            const QString dosePath = fi.absoluteFilePath();
            const QString placeboPath = odir.absoluteFilePath(slug + "_placebo.png");
            const QString metaPath = odir.absoluteFilePath(slug + "_dose.json");

            QJsonObject meta;
            if (QFileInfo::exists(metaPath)) {
                QFile mf(metaPath);
                if (mf.open(QIODevice::ReadOnly))
                    meta = QJsonDocument::fromJson(mf.readAll()).object();
            }

            const qint64 mtime = fi.lastModified().toSecsSinceEpoch();
            QImage probeImg;
            int sizePx = meta.value("size").toInt(0);
            if (sizePx <= 0 && probeImg.load(dosePath))
                sizePx = probeImg.width();
            if (sizePx <= 0)
                sizePx = 280;
            const int nVisual = meta.value("n_visual").toInt((sizePx / 40) * (sizePx / 40));

            QString prettyLabel = meta.value("label").toString();
            if (prettyLabel.isEmpty()) {
                prettyLabel = slug;
                prettyLabel.replace('_', ' ');
            }

            QVariantMap item;
            item["slug"] = slug;
            item["label"] = prettyLabel;
            item["prompt"] = meta.value("prompt").toString();
            item["mode"] = meta.value("mode").toString("manifold");
            item["size"] = sizePx;
            item["nVisual"] = nVisual;
            item["maxFreq"] = meta.value("max_freq").toInt(85);
            item["decay"] = meta.value("decay").toDouble(0.55);
            item["steps"] = meta.value("steps").toInt(600);
            item["seed"] = meta.value("seed").toInt(42);
            item["hasMeta"] = !meta.isEmpty();
            item["postCos"] = meta.value("post_png_cos").toDouble(-2.0);
            item["placeboCos"] = meta.value("placebo_cos").toDouble(-2.0);
            item["elapsedSec"] = meta.value("elapsed_sec").toDouble(0.0);
            item["deviceName"] = meta.value("device_name").toString();
            item["dosePath"] = dosePath;
            item["placeboPath"] = placeboPath;
            item["hasPlacebo"] = QFileInfo::exists(placeboPath);
            item["doseUrl"] = QUrl::fromLocalFile(dosePath).toString() + "#" + QString::number(mtime);
            item["placeboUrl"] = QFileInfo::exists(placeboPath)
                                     ? (QUrl::fromLocalFile(placeboPath).toString() + "#" + QString::number(mtime))
                                     : QString();
            item["mtime"] = mtime;
            list.append(item);
        }
    }
    m_opticalDoses = list;
    emit opticalDosesChanged();
}

void Backend::synthesizeOpticalDose(const QString &label, const QString &prompt,
                                    int size, int maxFreq, double decay,
                                    int steps, const QString &mode, int seed) {
    if (m_opticalSynthesizing)
        return;

    const QString script = resolvePath("tools/es/optical_steer.py");
    if (!QFileInfo::exists(script)) {
        m_opticalError = true;
        m_opticalStatus = "Missing script: " + script;
        emit opticalSynthChanged();
        return;
    }

    const QString lbl = label.trimmed().isEmpty() ? QString("custom_dose") : label.trimmed();
    QString slug = lbl.toLower();
    slug.replace(QRegularExpression("[^a-z0-9]+"), "_");
    while (slug.startsWith('_')) slug.remove(0, 1);
    while (slug.endsWith('_')) slug.chop(1);
    if (slug.size() > 32) slug.truncate(32);
    if (slug.isEmpty()) slug = "custom_dose";

    const int safeSize = std::clamp((size / 40) * 40, 160, 400);
    const int safeFreq = std::clamp(maxFreq, 12, safeSize / 2);
    const double safeDecay = std::clamp(decay, 0.1, 2.5);
    const int safeSteps = std::clamp(steps, 100, 1500);
    const QString safeMode = (mode == "embed") ? "embed" : "manifold";

    m_opticalSynthesizing = true;
    m_opticalError = false;
    m_opticalOomSeen = false;
    m_opticalStep = 0;
    m_opticalTotalSteps = safeSteps;
    m_opticalProgress = 0.0;
    m_opticalLiveCos = 0.0;
    m_opticalLiveSlug = slug;
    m_opticalPreviewUrl.clear();
    m_opticalPlaceboPreviewUrl.clear();
    m_opticalStatus = QString("Booting inkling2_vision for '%1'...").arg(lbl);
    emit opticalSynthChanged();

    QStringList args;
    args << script
         << "--preset" << slug
         << "--label" << lbl
         << "--mode" << safeMode
         << "--size" << QString::number(safeSize)
         << "--max-freq" << QString::number(safeFreq)
         << "--decay" << QString::number(safeDecay, 'f', 2)
         << "--steps" << QString::number(safeSteps)
         << "--seed" << QString::number(seed)
         << "--device" << "auto"
         << "--preview-every" << "40";
    if (!prompt.trimmed().isEmpty())
        args << "--prompt" << prompt.trimmed();

    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.insert("PYTHONUNBUFFERED", "1");

    m_opticalProc.setWorkingDirectory(m_repoDir);
    m_opticalProc.setProcessEnvironment(env);
    appendLog(QString("[optical] synthesizing '%1' (slug=%2, %3px, f=%4, steps=%5, mode=%6)...")
                  .arg(lbl, slug)
                  .arg(safeSize)
                  .arg(safeFreq)
                  .arg(safeSteps)
                  .arg(safeMode));
    m_opticalProc.start("python3", args);
}

void Backend::cancelOpticalSynth() {
    if (!m_opticalSynthesizing)
        return;
    m_opticalStatus = "Aborted synthesis.";
    m_opticalError = false;
    if (m_opticalProc.state() != QProcess::NotRunning) {
        m_opticalProc.terminate();
        QTimer::singleShot(2500, this, [this] {
            if (m_opticalProc.state() != QProcess::NotRunning)
                m_opticalProc.kill();
        });
    } else {
        m_opticalSynthesizing = false;
        emit opticalSynthChanged();
    }
}

void Backend::clearOpticalStatus() {
    if (m_opticalSynthesizing)
        return;
    m_opticalStatus.clear();
    m_opticalError = false;
    emit opticalSynthChanged();
}

void Backend::deleteOpticalDose(const QString &slug) {
    if (slug.isEmpty() || slug.contains('/') || slug.contains('\\') || slug.contains(".."))
        return;
    const QString root = QDir(m_repoDir + "/optical_doses").canonicalPath();
    if (root.isEmpty())
        return;

    auto safeRemove = [&](const QString &path) {
        if (!QFileInfo::exists(path))
            return;
        const QString canon = QFileInfo(path).canonicalFilePath();
        if (canon.startsWith(root + "/"))
            QFile::remove(canon);
    };
    safeRemove(root + "/" + slug + "_dose.png");
    safeRemove(root + "/" + slug + "_placebo.png");
    safeRemove(root + "/" + slug + "_dose.json");
    refreshOpticalDoses();
    appendLog(QString("[optical] deleted optical_doses/%1_*").arg(slug));
}

void Backend::runOpticalAB(const QString &slug, const QString &prompt,
                           double temperature, bool doseOnly) {
    if (m_opticalTesting || !m_healthy || prompt.trimmed().isEmpty())
        return;

    QString dosePath;
    QString placeboPath;
    for (const QVariant &v : m_opticalDoses) {
        const QVariantMap m = v.toMap();
        if (m.value("slug").toString() == slug) {
            dosePath = m.value("dosePath").toString();
            if (m.value("hasPlacebo").toBool())
                placeboPath = m.value("placeboPath").toString();
            break;
        }
    }
    if (dosePath.isEmpty() || !QFileInfo::exists(dosePath))
        return;

    m_opticalTesting = true;
    m_opticalVisionBlocked = false;
    m_opticalAbDoseOnly = doseOnly;
    m_opticalAbTemp = std::clamp(temperature, 0.0, 1.5);
    m_opticalAbPrompt = prompt.trimmed();
    m_opticalAbDosePath = dosePath;
    m_opticalAbPlaceboPath = placeboPath;
    m_opticalAbError.clear();
    m_opticalAbTextOnly = doseOnly ? "(skipped — Dose Only)" : "...";
    m_opticalAbPlacebo = (doseOnly || placeboPath.isEmpty()) ? "(skipped)" : "...";
    m_opticalAbDose = "...";
    m_opticalAbTextMs = -1.0;
    m_opticalAbPlaceboMs = -1.0;
    m_opticalAbDoseMs = -1.0;
    m_opticalAbStep = doseOnly ? 2 : 0;
    emit opticalTestChanged();
    runNextOpticalAbStep();
}

void Backend::runNextOpticalAbStep() {
    if (m_opticalAbStep == 1 && (m_opticalAbDoseOnly || m_opticalAbPlaceboPath.isEmpty()))
        ++m_opticalAbStep;
    if (m_opticalAbStep >= 3) {
        m_opticalTesting = false;
        emit opticalTestChanged();
        return;
    }

    const int step = m_opticalAbStep;
    QJsonObject msg;
    msg["role"] = "user";

    if (step == 0) {
        msg["content"] = m_opticalAbPrompt;
    } else {
        const QString imgPath = (step == 1) ? m_opticalAbPlaceboPath : m_opticalAbDosePath;
        QFile f(imgPath);
        if (!f.open(QIODevice::ReadOnly)) {
            m_opticalAbError = "Failed to read PNG: " + imgPath;
            m_opticalTesting = false;
            emit opticalTestChanged();
            return;
        }
        const QString dataUri = "data:image/png;base64," + QString::fromLatin1(f.readAll().toBase64());
        QJsonObject urlObj;
        urlObj["url"] = dataUri;
        QJsonObject imgPart;
        imgPart["type"] = "image_url";
        imgPart["image_url"] = urlObj;
        QJsonObject txtPart;
        txtPart["type"] = "text";
        txtPart["text"] = m_opticalAbPrompt;
        msg["content"] = QJsonArray{imgPart, txtPart};
    }

    QJsonObject kw;
    kw["enable_thinking"] = false;
    QJsonObject body;
    body["model"] = m_activeModel.isEmpty() ? "Inkling-2-Mini" : m_activeModel;
    body["messages"] = QJsonArray{msg};
    body["temperature"] = m_opticalAbTemp;
    body["max_tokens"] = 140;
    body["stream"] = false;
    body["chat_template_kwargs"] = kw;

    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/chat/completions").arg(m_host).arg(m_port)));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(60000);

    auto timer = std::make_shared<QElapsedTimer>();
    timer->start();
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, timer, step] {
        const double elapsedMs = double(timer->nsecsElapsed()) / 1e6;
        const QByteArray raw = reply->readAll();
        QString txt;
        bool failed = (reply->error() != QNetworkReply::NoError);
        const QJsonObject obj = QJsonDocument::fromJson(raw).object();

        if (!failed) {
            const QJsonArray ch = obj.value("choices").toArray();
            if (!ch.isEmpty())
                txt = ch[0].toObject().value("message").toObject().value("content").toString().trimmed();
            else
                failed = true;
        }

        if (failed) {
            QString errMsg = obj.value("error").toObject().value("message").toString();
            if (errMsg.isEmpty())
                errMsg = QString::fromUtf8(raw).trimmed();
            if (errMsg.isEmpty())
                errMsg = reply->errorString();
            if (errMsg.contains("vision", Qt::CaseInsensitive) ||
                errMsg.contains("image", Qt::CaseInsensitive) ||
                errMsg.contains("disabled", Qt::CaseInsensitive)) {
                m_opticalVisionBlocked = true;
                m_opticalAbError = "Vision tower is disabled on ingine-serve (--no-vision). Click ENABLE VISION & RESTART.";
            } else {
                m_opticalAbError = errMsg.left(180);
            }
            txt = "(error)";
        }
        reply->deleteLater();

        if (step == 0) {
            m_opticalAbTextOnly = txt;
            m_opticalAbTextMs = elapsedMs;
        } else if (step == 1) {
            m_opticalAbPlacebo = txt;
            m_opticalAbPlaceboMs = elapsedMs;
        } else {
            m_opticalAbDose = txt;
            m_opticalAbDoseMs = elapsedMs;
        }

        if (failed && m_opticalVisionBlocked) {
            m_opticalTesting = false;
            emit opticalTestChanged();
            return;
        }

        ++m_opticalAbStep;
        emit opticalTestChanged();
        runNextOpticalAbStep();
    });
}

void Backend::copyOpticalImage(const QString &absPath) {
    if (absPath.isEmpty() || !QFileInfo::exists(absPath))
        return;
    QImage img(absPath);
    if (!img.isNull()) {
        if (auto *cb = QGuiApplication::clipboard())
            cb->setImage(img);
        appendLog("[optical] copied PNG image to clipboard: " + absPath);
    }
}

void Backend::openOpticalFolder() {
    const QString dirPath = resolvePath("optical_doses");
    QDir().mkpath(dirPath);
    QDesktopServices::openUrl(QUrl::fromLocalFile(dirPath));
}

// ============================================================================
// Live Zero-Restart Lexotomy (Vocab Surgery on W_U "Mouth" and W_E "Ears")
// ============================================================================

int Backend::lexActiveCount() const {
    int n = m_lexCustomOps.size();
    if (std::abs(m_lexCotAlpha - 1.0) > 1e-3) ++n;
    if (m_lexCotThinkBlend > 1e-3) ++n;
    if (m_lexPresetDeslop) ++n;
    if (m_lexPresetAntiSyc) ++n;
    if (m_lexPresetUkDialect) ++n;
    if (m_lexPresetAsciiFirewall) ++n;
    if (m_lexPresetCalibDemo) ++n;
    return n;
}

void Backend::setLexCotAlpha(double v) {
    v = std::clamp(v, 0.2, 6.0);
    if (std::abs(v - m_lexCotAlpha) < 1e-3)
        return;
    m_lexCotAlpha = v;
    emit lexotomyChanged();
    scheduleLexotomyApply();
}

void Backend::setLexCotThinkBlend(double v) {
    v = std::clamp(v, 0.0, 1.0);
    if (std::abs(v - m_lexCotThinkBlend) < 1e-3)
        return;
    m_lexCotThinkBlend = v;
    emit lexotomyChanged();
    scheduleLexotomyApply();
}

void Backend::cycleCotDial() {
    // Stock (1.0x) -> 1-Row Turbo (3.2x) -> Deep-Think (0.6x) -> Stock (1.0x)
    if (std::abs(m_lexCotAlpha - 1.0) < 0.15) {
        m_lexCotAlpha = 3.2;
    } else if (m_lexCotAlpha > 1.5) {
        m_lexCotAlpha = 0.6;
    } else {
        m_lexCotAlpha = 1.0;
    }
    emit lexotomyChanged();
    pushLexotomyNow();
}

void Backend::setLexCotPreset(double alpha, double thinkBlend) {
    m_lexCotAlpha = std::clamp(alpha, 0.2, 6.0);
    m_lexCotThinkBlend = std::clamp(thinkBlend, 0.0, 1.0);
    emit lexotomyChanged();
    pushLexotomyNow();
}

void Backend::toggleLexPreset(const QString &name) {
    if (name == "deslop") m_lexPresetDeslop = !m_lexPresetDeslop;
    else if (name == "antisyc") m_lexPresetAntiSyc = !m_lexPresetAntiSyc;
    else if (name == "uk") m_lexPresetUkDialect = !m_lexPresetUkDialect;
    else if (name == "firewall") m_lexPresetAsciiFirewall = !m_lexPresetAsciiFirewall;
    else if (name == "calib") m_lexPresetCalibDemo = !m_lexPresetCalibDemo;
    else return;
    emit lexotomyChanged();
    pushLexotomyNow();
}

void Backend::addLexScaleOp(const QString &tokensCsv, double alpha, bool isWe) {
    QStringList toks;
    for (const QString &part : tokensCsv.split(',', Qt::SkipEmptyParts)) {
        const QString t = part.trimmed();
        if (!t.isEmpty())
            toks.append(t);
    }
    if (toks.isEmpty())
        return;
    QVariantMap op;
    op["kind"] = isWe ? "we_scale" : "wu_scale";
    op["label"] = QString("%1 %2× (%3)").arg(isWe ? "W_E" : "W_U").arg(alpha, 0, 'f', 2).arg(toks.join(", "));
    op["tokens"] = toks;
    op["alpha"] = std::clamp(alpha, 0.0, 6.0);
    m_lexCustomOps.append(op);
    emit lexotomyChanged();
    pushLexotomyNow();
}

void Backend::addLexGraftOp(const QString &srcToken, const QString &dstToken, double alpha, double beta) {
    const QString s = srcToken.trimmed();
    const QString d = dstToken.trimmed();
    if (s.isEmpty() || d.isEmpty() || s == d)
        return;
    QVariantMap op;
    op["kind"] = "wu_graft";
    op["label"] = QString("W_U GRAFT %1 → %2").arg(s, d);
    op["srcToken"] = s;
    op["dstToken"] = d;
    op["alpha"] = std::clamp(alpha, 0.0, 4.0);
    op["beta"] = std::clamp(beta, 0.0, 2.0);
    m_lexCustomOps.append(op);
    emit lexotomyChanged();
    pushLexotomyNow();
}

void Backend::addLexAliasOp(const QString &srcToken, const QString &dstToken, double alpha) {
    const QString s = srcToken.trimmed();
    const QString d = dstToken.trimmed();
    if (s.isEmpty() || d.isEmpty() || s == d)
        return;
    QVariantMap op;
    op["kind"] = "we_blend";
    op["label"] = QString("W_E ALIAS %1 ← %2 (%3%)").arg(d, s).arg(int(std::round(alpha * 100.0)));
    op["srcToken"] = s;
    op["dstToken"] = d;
    op["alpha"] = std::clamp(alpha, 0.0, 1.0);
    m_lexCustomOps.append(op);
    emit lexotomyChanged();
    pushLexotomyNow();
}

void Backend::lexotomyQuickScaleId(int tokenId, const QString &tokenText, double alpha) {
    if (tokenId < 0)
        return;
    // Remove any existing quick-scale op targeting this exact tokenId
    for (int i = m_lexCustomOps.size() - 1; i >= 0; --i) {
        const QVariantMap m = m_lexCustomOps[i].toMap();
        if (m.value("quickId", -1).toInt() == tokenId)
            m_lexCustomOps.removeAt(i);
    }
    if (std::abs(alpha - 1.0) > 1e-3) {
        QVariantMap op;
        op["kind"] = "wu_scale";
        op["quickId"] = tokenId;
        op["label"] = QString("SPACE W_U[%1] %2 → %3×").arg(tokenId).arg(tokenText).arg(alpha, 0, 'f', 2);
        op["alpha"] = std::clamp(alpha, 0.0, 6.0);
        m_lexCustomOps.append(op);
    }
    emit lexotomyChanged();
    pushLexotomyNow();
}

void Backend::removeLexCustomOp(int index) {
    if (index < 0 || index >= m_lexCustomOps.size())
        return;
    m_lexCustomOps.removeAt(index);
    emit lexotomyChanged();
    pushLexotomyNow();
}

void Backend::resetAllLexotomy() {
    m_lexCotAlpha = 1.0;
    m_lexCotThinkBlend = 0.0;
    m_lexPresetDeslop = false;
    m_lexPresetAntiSyc = false;
    m_lexPresetUkDialect = false;
    m_lexPresetAsciiFirewall = false;
    m_lexPresetCalibDemo = false;
    m_lexCustomOps.clear();
    m_lexError.clear();
    emit lexotomyChanged();
    pushLexotomyNow();
}

void Backend::scheduleLexotomyApply() {
    m_lexDebounce.start();
}

QJsonObject Backend::buildLexotomyPayload() const {
    QJsonObject body;
    if (lexActiveCount() == 0) {
        body["reset"] = true;
        return body;
    }
    body["cot_alpha"] = m_lexCotAlpha;
    body["cot_think_blend"] = m_lexCotThinkBlend;
    QJsonArray ops;

    if (m_lexPresetDeslop) {
        QJsonObject o;
        o["kind"] = "wu_scale";
        o["label"] = "De-Slopify";
        o["alpha"] = 0.5;
        o["expand_variants"] = true;
        o["tokens"] = QJsonArray{
            "delve", "tapestry", "vibrant", "testament", "crucial", "multifaceted", "realm",
            "embark", "foster", "pivotal", "paramount", "nuanced", "intricate", "beacon",
            "symphony", "underscore", "ever-evolving", "bustling", "meticulous", "transformative",
            "landscape", "interplay", "commendable", "elevate", "unleash", "seamless", "holistic", "robust"
        };
        ops.append(o);
    }
    if (m_lexPresetAntiSyc) {
        QJsonObject o;
        o["kind"] = "wu_scale";
        o["label"] = "Anti-Sycophancy";
        o["alpha"] = 0.5;
        o["expand_variants"] = true;
        o["tokens"] = QJsonArray{
            "Certainly", "Absolutely", "Sure", "Great", "Excellent", "Wonderful",
            "Fantastic", "Gladly", "Happy", "Definitely", "Indeed", "Brilliant", "Awesome"
        };
        ops.append(o);
    }
    if (m_lexPresetUkDialect) {
        QJsonObject o;
        o["kind"] = "wu_graft";
        o["label"] = "US -> UK Dialect Graft";
        o["alpha"] = 1.0;
        o["beta"] = 0.0;
        o["expand_variants"] = true;
        o["pairs"] = QJsonArray{
            QJsonArray{"color", "colour"}, QJsonArray{"flavor", "flavour"}, QJsonArray{"humor", "humour"},
            QJsonArray{"labor", "labour"}, QJsonArray{"neighbor", "neighbour"}, QJsonArray{"honor", "honour"},
            QJsonArray{"favor", "favour"}, QJsonArray{"behavior", "behaviour"}, QJsonArray{"center", "centre"},
            QJsonArray{"theater", "theatre"}, QJsonArray{"meter", "metre"}, QJsonArray{"fiber", "fibre"},
            QJsonArray{"organize", "organise"}, QJsonArray{"realize", "realise"}, QJsonArray{"recognize", "recognise"},
            QJsonArray{"analyze", "analyse"}, QJsonArray{"apologize", "apologise"}, QJsonArray{"defense", "defence"},
            QJsonArray{"offense", "offence"}, QJsonArray{"license", "licence"}, QJsonArray{"program", "programme"},
            QJsonArray{"catalog", "catalogue"}, QJsonArray{"dialog", "dialogue"}, QJsonArray{"traveling", "travelling"},
            QJsonArray{"canceled", "cancelled"}, QJsonArray{"gray", "grey"}, QJsonArray{"tire", "tyre"},
            QJsonArray{"check", "cheque"}, QJsonArray{"mold", "mould"}, QJsonArray{"plow", "plough"},
            QJsonArray{"aging", "ageing"}, QJsonArray{"judgment", "judgement"}, QJsonArray{"artifact", "artefact"},
            QJsonArray{"skeptic", "sceptic"}
        };
        ops.append(o);
    }
    if (m_lexPresetAsciiFirewall) {
        QJsonObject o;
        o["kind"] = "wu_firewall_ascii";
        o["label"] = "Read-Any / Speak-ASCII Firewall";
        o["alpha"] = 0.0;
        ops.append(o);
    }
    if (m_lexPresetCalibDemo) {
        QJsonObject o;
        o["kind"] = "wu_scale";
        o["label"] = "Calibration Collapse Demo";
        o["alpha"] = 0.5;
        o["expand_variants"] = true;
        o["tokens"] = QJsonArray{
            "might", "perhaps", "uncertain", "possibly", "unlikely", "unknown", "unsure",
            "unclear", "probably", "maybe", "appears", "seems", "suggests", "potentially",
            "hypothetically", "arguably", "speculative", "impossible", "cannot", "unable"
        };
        ops.append(o);
    }

    for (const QVariant &v : m_lexCustomOps) {
        const QVariantMap m = v.toMap();
        QJsonObject o;
        o["kind"] = m.value("kind").toString();
        o["label"] = m.value("label").toString();
        o["alpha"] = m.value("alpha", 1.0).toDouble();
        if (m.contains("beta"))
            o["beta"] = m.value("beta", 0.0).toDouble();
        if (m.contains("quickId")) {
            o["ids"] = QJsonArray{m.value("quickId").toInt()};
        } else if (m.contains("tokens")) {
            QJsonArray ta;
            for (const QString &t : m.value("tokens").toStringList())
                ta.append(t);
            o["tokens"] = ta;
            o["expand_variants"] = true;
        } else if (m.contains("srcToken") && m.contains("dstToken")) {
            o["src_token"] = m.value("srcToken").toString();
            o["dst_token"] = m.value("dstToken").toString();
            o["expand_variants"] = true;
        }
        ops.append(o);
    }

    body["ops"] = ops;
    return body;
}

void Backend::pushLexotomyNow() {
    if (!m_healthy)
        return;
    const QJsonObject payload = buildLexotomyPayload();
    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/lexotomy").arg(m_host).arg(m_port)));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(4000);

    QNetworkReply *reply = m_net.post(req, QJsonDocument(payload).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        const QByteArray raw = reply->readAll();
        if (reply->error() == QNetworkReply::NoError) {
            const QJsonObject obj = QJsonDocument::fromJson(raw).object();
            m_lexWuRows = obj.value("wu_rows_modified").toInt();
            m_lexWeRows = obj.value("we_rows_modified").toInt();
            m_lexApplyMs = obj.value("apply_ms").toDouble();
            m_lexError.clear();
        } else {
            const QJsonObject obj = QJsonDocument::fromJson(raw).object();
            QString err = obj.value("error").toObject().value("message").toString();
            if (err.isEmpty())
                err = reply->errorString();
            if (err.contains("404") || err.contains("no route", Qt::CaseInsensitive))
                err = "Restart ingine-serve to enable /v1/lexotomy";
            m_lexError = err.left(140);
        }
        reply->deleteLater();
        emit lexotomyChanged();
    });
}

void Backend::runLexotomyAbTest(const QString &prompt, bool thinking) {
    if (m_lexProbing || !m_healthy)
        return;
    m_lexProbePrompt = prompt.trimmed().isEmpty()
        ? QString("Solve step by step: What is (37 * 24) - 189?")
        : prompt.trimmed();
    m_lexProbeThinking = thinking;
    m_lexProbing = true;
    m_lexProbeStep = 0;
    m_lexProbeError.clear();
    m_lexProbeStock = "Running stock baseline...";
    m_lexProbeEdited = "(queued)";
    m_lexProbeStockToks = 0;
    m_lexProbeEditedToks = 0;
    m_lexProbeStockMs = -1.0;
    m_lexProbeEditedMs = -1.0;
    emit lexProbeChanged();
    runNextLexAbStep();
}

void Backend::runNextLexAbStep() {
    if (m_lexProbeStep >= 2) {
        m_lexProbing = false;
        emit lexProbeChanged();
        return;
    }
    const int step = m_lexProbeStep;
    const QJsonObject lexBody = (step == 0) ? QJsonObject{{"reset", true}} : buildLexotomyPayload();

    QNetworkRequest lreq(QUrl(QString("http://%1:%2/v1/lexotomy").arg(m_host).arg(m_port)));
    lreq.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    lreq.setTransferTimeout(4000);
    QNetworkReply *lrep = m_net.post(lreq, QJsonDocument(lexBody).toJson(QJsonDocument::Compact));
    connect(lrep, &QNetworkReply::finished, this, [this, lrep, step] {
        const bool lok = (lrep->error() == QNetworkReply::NoError);
        const QString lerr = lrep->errorString();
        lrep->deleteLater();
        if (!lok) {
            m_lexProbeError = "POST /v1/lexotomy failed (restart ingine-serve?): " + lerr;
            m_lexProbing = false;
            emit lexProbeChanged();
            return;
        }

        if (step == 1) {
            m_lexProbeEdited = "Running with active Lexotomy...";
            emit lexProbeChanged();
        }

        QJsonObject body;
        body["model"] = m_activeModel.isEmpty() ? QString("inkling-2-mini-abliterated") : m_activeModel;
        body["messages"] = QJsonArray{QJsonObject{{"role", "user"}, {"content", m_lexProbePrompt}}};
        body["max_tokens"] = m_lexProbeThinking ? 768 : 256;
        body["temperature"] = 0.0;
        body["stream"] = false;
        body["enable_thinking"] = m_lexProbeThinking;
        body["reasoning_effort"] = m_lexProbeThinking ? QString("low") : QString("none");

        QNetworkRequest creq(QUrl(QString("http://%1:%2/v1/chat/completions").arg(m_host).arg(m_port)));
        creq.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
        creq.setTransferTimeout(60000);

        auto timer = std::make_shared<QElapsedTimer>();
        timer->start();
        QNetworkReply *crep = m_net.post(creq, QJsonDocument(body).toJson(QJsonDocument::Compact));
        connect(crep, &QNetworkReply::finished, this, [this, crep, timer, step] {
            const double ms = double(timer->nsecsElapsed()) / 1e6;
            const QByteArray raw = crep->readAll();
            const QJsonObject obj = QJsonDocument::fromJson(raw).object();
            QString out;
            int compToks = obj.value("usage").toObject().value("completion_tokens").toInt();
            if (crep->error() == QNetworkReply::NoError) {
                const QJsonArray ch = obj.value("choices").toArray();
                if (!ch.isEmpty()) {
                    const QJsonObject msg = ch[0].toObject().value("message").toObject();
                    const QString think = msg.value("reasoning_content").toString().trimmed();
                    const QString cont = msg.value("content").toString().trimmed();
                    if (!think.isEmpty() && m_lexProbeThinking) {
                        out = QString("[THINK · %1 chars]\n%2\n\n[ANSWER]\n%3")
                                  .arg(think.size())
                                  .arg(think.left(340) + (think.size() > 340 ? "…" : ""))
                                  .arg(cont.isEmpty() ? "(truncated)" : cont);
                    } else {
                        out = cont.isEmpty() ? "(empty)" : cont;
                    }
                }
            } else {
                m_lexProbeError = crep->errorString();
                out = "(error)";
            }
            crep->deleteLater();

            if (step == 0) {
                m_lexProbeStock = out;
                m_lexProbeStockToks = compToks;
                m_lexProbeStockMs = ms;
            } else {
                m_lexProbeEdited = out;
                m_lexProbeEditedToks = compToks;
                m_lexProbeEditedMs = ms;
            }
            ++m_lexProbeStep;
            emit lexProbeChanged();
            runNextLexAbStep();
        });
    });
}

void Backend::enableVisionAndRestart() {
    setNoVision(false);
    m_opticalVisionBlocked = false;
    m_opticalAbError.clear();
    emit opticalTestChanged();
    restartEngine();
}

// ── Native C++/CUDA L5 Modality Bus ──────────────────────────────────────────────────────────────────

void Backend::refreshBusAdapters() {
    QVariantList list;
    const QDir dir(resolvePath("adapters"));
    if (dir.exists()) {
        const QFileInfoList files = dir.entryInfoList({"*.safetensors"}, QDir::Files, QDir::Time);
        for (const QFileInfo &fi : files) {
            QVariantMap m;
            const QString absPath = fi.absoluteFilePath();
            const QString relPath = QDir(m_repoDir).relativeFilePath(absPath);
            m["path"] = absPath;
            m["relPath"] = relPath;
            m["slug"] = fi.completeBaseName();
            m["label"] = fi.completeBaseName();
            m["sizeMb"] = fi.size() / (1024.0 * 1024.0);
            m["encoderKind"] = "whisper";
            m["layer"] = 5;
            m["point"] = "post";
            m["slots"] = 4;
            m["valCos"] = 0.0;
            m["valR2"] = 0.0;
            m["nClips"] = 0;

            QString jsonPath = absPath;
            jsonPath.replace(QRegularExpression("\\.safetensors$"), ".json");
            QFile jf(jsonPath);
            if (jf.open(QIODevice::ReadOnly)) {
                const QJsonObject obj = QJsonDocument::fromJson(jf.readAll()).object();
                if (!obj.isEmpty()) {
                    if (obj.contains("label")) m["label"] = obj.value("label").toString();
                    if (obj.contains("encoder_kind")) m["encoderKind"] = obj.value("encoder_kind").toString();
                    if (obj.contains("encoder_path")) m["encoderPath"] = obj.value("encoder_path").toString();
                    if (obj.contains("layer")) m["layer"] = obj.value("layer").toInt(5);
                    if (obj.contains("point")) m["point"] = obj.value("point").toString("post");
                    if (obj.contains("slots")) m["slots"] = obj.value("slots").toInt(4);
                    if (obj.contains("val_cos")) m["valCos"] = obj.value("val_cos").toDouble();
                    if (obj.contains("val_r2")) m["valR2"] = obj.value("val_r2").toDouble();
                    if (obj.contains("n_clips")) m["nClips"] = obj.value("n_clips").toInt();
                }
            }
            list.append(m);
        }
    }
    m_busAdapters = list;
    emit busChanged();
}

void Backend::applyBusInfoJson(const QJsonObject &obj) {
    m_busLoaded = obj.value("loaded").toBool(false);
    m_busEncoderLoaded = obj.value("encoder_loaded").toBool(false);
    m_busActivePath = obj.value("adapter_path").toString();
    m_busActiveLabel = obj.value("label").toString();
    const QString enc = obj.value("encoder_path").toString();
    const QString defEnc = obj.value("default_encoder_path").toString();
    if (!enc.isEmpty()) m_busEncoderPath = enc;
    else if (m_busEncoderPath.isEmpty() && !defEnc.isEmpty()) m_busEncoderPath = defEnc;
    m_busLayer = obj.value("layer").toInt(5);
    m_busPoint = obj.value("point").toString("post");
    m_busSlots = obj.value("slots").toInt(4);
    m_busValCos = obj.value("val_cos").toDouble(0.0);
    m_busValR2 = obj.value("val_r2").toDouble(0.0);
    m_busError = obj.value("error").toString();
    emit busChanged();
}

void Backend::syncBusStatus() {
    if (!m_healthy)
        return;
    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/bus/adapter").arg(m_host).arg(m_port)));
    req.setTransferTimeout(2000);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        if (reply->error() == QNetworkReply::NoError) {
            const QJsonObject obj = QJsonDocument::fromJson(reply->readAll()).object();
            applyBusInfoJson(obj);
        }
        reply->deleteLater();
    });
}

void Backend::loadBusAdapter(const QString &path, const QString &encoderPath) {
    if (!m_healthy || path.trimmed().isEmpty())
        return;
    m_busError.clear();
    emit busChanged();
    QJsonObject body;
    body["adapter_path"] = path.trimmed();
    if (!encoderPath.trimmed().isEmpty())
        body["encoder_path"] = encoderPath.trimmed();

    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/bus/adapter").arg(m_host).arg(m_port)));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(60000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        const QByteArray raw = reply->readAll();
        const QJsonObject obj = QJsonDocument::fromJson(raw).object();
        if (reply->error() == QNetworkReply::NoError) {
            applyBusInfoJson(obj);
            appendLog(QString("[bus] loaded adapter '%1' (L%2·%3, K=%4, %5 ms)")
                          .arg(m_busActiveLabel)
                          .arg(m_busLayer)
                          .arg(m_busPoint)
                          .arg(m_busSlots)
                          .arg(obj.value("load_ms").toDouble(), 0, 'f', 1));
        } else {
            QString err = obj.value("error").toObject().value("message").toString();
            if (err.isEmpty()) err = reply->errorString();
            m_busError = err;
            appendLog("[bus] load failed: " + err);
            emit busChanged();
        }
        reply->deleteLater();
    });
}

void Backend::unloadBusAdapter() {
    if (!m_healthy)
        return;
    QJsonObject body{{"clear", true}};
    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/bus/adapter").arg(m_host).arg(m_port)));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(5000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        if (reply->error() == QNetworkReply::NoError) {
            applyBusInfoJson(QJsonDocument::fromJson(reply->readAll()).object());
            appendLog("[bus] unloaded L5 audio adapter");
        }
        reply->deleteLater();
    });
}

void Backend::deleteBusAdapter(const QString &path) {
    if (path.isEmpty())
        return;
    if (m_busLoaded && m_busActivePath == path)
        unloadBusAdapter();
    QFile::remove(path);
    QString jsonPath = path;
    jsonPath.replace(QRegularExpression("\\.safetensors$"), ".json");
    QFile::remove(jsonPath);
    refreshBusAdapters();
}

void Backend::fitBusAdapter(const QString &label, const QString &dataset, int layer, const QString &point,
                            int slotCount, double alpha, const QString &encoderPath) {
    if (!m_healthy || !m_modelLoaded || m_busFitting)
        return;
    QString cleanLabel = label.trimmed();
    if (cleanLabel.isEmpty())
        cleanLabel = "whisper_acoustic_l5";
    cleanLabel.replace(QRegularExpression("[^a-zA-Z0-9_-]+"), "_");

    m_busFitting = true;
    m_busFitError = false;
    m_busFitStatus = QString("Fitting closed-form Ridge (%1 · L%2 %3 · K=%4)...")
                         .arg(dataset.trimmed().isEmpty() ? "built-in 120 acoustic clips" : dataset.trimmed())
                         .arg(layer)
                         .arg(point)
                         .arg(slotCount);
    emit busFitChanged();
    appendLog("[bus] POST /v1/bus/fit — " + m_busFitStatus);

    QJsonObject body;
    body["label"] = cleanLabel;
    body["dataset"] = dataset.trimmed().isEmpty() ? QString("builtin") : dataset.trimmed();
    body["out_path"] = resolvePath("adapters/" + cleanLabel + ".safetensors");
    body["layer"] = layer;
    body["point"] = point;
    body["slots"] = std::clamp(slotCount, 1, 16);
    body["ridge_alpha"] = alpha;
    body["auto_load"] = true;
    if (!encoderPath.trimmed().isEmpty())
        body["encoder_path"] = encoderPath.trimmed();

    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/bus/fit").arg(m_host).arg(m_port)));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(600000);
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        m_busFitting = false;
        const QByteArray raw = reply->readAll();
        const QJsonObject obj = QJsonDocument::fromJson(raw).object();
        if (reply->error() == QNetworkReply::NoError && obj.value("ok").toBool(false)) {
            m_busFitError = false;
            m_busFitStatus = QString("Fitted '%1' · val cos %2 · R² %3 · α=%4 · %5 clips in %6 s")
                                 .arg(obj.value("label").toString())
                                 .arg(obj.value("val_cos").toDouble(), 0, 'f', 3)
                                 .arg(obj.value("val_r2").toDouble(), 0, 'f', 3)
                                 .arg(obj.value("ridge_alpha").toDouble(), 0, 'g', 3)
                                 .arg(obj.value("n_train").toInt() + obj.value("n_val").toInt())
                                 .arg(obj.value("total_ms").toDouble() / 1000.0, 0, 'f', 1);
            appendLog("[bus] " + m_busFitStatus);
            refreshBusAdapters();
            syncBusStatus();
        } else {
            m_busFitError = true;
            QString err = obj.value("error").toObject().value("message").toString();
            if (err.isEmpty()) err = reply->errorString();
            m_busFitStatus = "Fit failed: " + err;
            appendLog("[bus] " + m_busFitStatus);
        }
        reply->deleteLater();
        emit busFitChanged();
    });
}

void Backend::runBusOracle() {
    if (!m_healthy || !m_modelLoaded || m_busOracleRunning)
        return;
    m_busOracleRunning = true;
    m_busOracleStatus = "Running L5 / Post-Loop text-oracle logit-margin sweep...";
    emit busOracleChanged();

    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/bus/oracle").arg(m_host).arg(m_port)));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(120000);
    QNetworkReply *reply = m_net.post(req, QByteArray("{}"));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        m_busOracleRunning = false;
        const QByteArray raw = reply->readAll();
        const QJsonObject obj = QJsonDocument::fromJson(raw).object();
        if (reply->error() == QNetworkReply::NoError && obj.value("ok").toBool(false)) {
            QVariantList rows;
            for (const QJsonValue &v : obj.value("probes").toArray()) {
                const QJsonObject p = v.toObject();
                QVariantMap m;
                m["name"] = p.value("name").toString();
                m["layer"] = p.value("layer").toInt();
                m["point"] = p.value("point").toString();
                m["slots"] = p.value("slots").toInt();
                m["oracleMargin"] = p.value("oracle_margin").toDouble();
                m["patchedMargin"] = p.value("patched_margin").toDouble();
                m["nullMargin"] = p.value("null_margin").toDouble();
                m["recovery"] = p.value("recovery").toDouble();
                m["flipAcc"] = p.value("flip_acc").toDouble();
                rows.append(m);
            }
            m_busOracleProbes = rows;
            m_busOracleStatus = QString("Oracle sweep done (%1 pairs · %2 s)")
                                    .arg(obj.value("n_pairs").toInt())
                                    .arg(obj.value("elapsed_ms").toDouble() / 1000.0, 0, 'f', 2);
            appendLog("[bus] " + m_busOracleStatus);
        } else {
            QString err = obj.value("error").toObject().value("message").toString();
            if (err.isEmpty()) err = reply->errorString();
            m_busOracleStatus = "Oracle failed: " + err;
            appendLog("[bus] " + m_busOracleStatus);
        }
        reply->deleteLater();
        emit busOracleChanged();
    });
}

void Backend::recordBusMic(int seconds) {
    if (m_busRecording) {
        stopBusMic();
        return;
    }
    const int sec = std::clamp(seconds, 1, 20);
    const QString outPath = "/tmp/squidling-bus-mic.wav";
    QFile::remove(outPath);

    m_busRecording = true;
    m_busProbeError.clear();
    m_busAudioInfo = QString("Recording mic (%1 s)...").arg(sec);
    emit busProbeChanged();

    // Native PipeWire `pw-record` (fallback to ALSA `arecord`) — zero Python!
    if (QFileInfo::exists("/usr/bin/pw-record")) {
        m_busRecProc.start("/usr/bin/pw-record",
                           {"--rate", "16000", "--channels", "1", "--format", "s16", outPath});
    } else {
        m_busRecProc.start("arecord",
                           {"-f", "S16_LE", "-r", "16000", "-c", "1", "-d", QString::number(sec), outPath});
    }
    m_busRecTimer.start(sec * 1000);
}

void Backend::stopBusMic() {
    m_busRecTimer.stop();
    if (m_busRecProc.state() != QProcess::NotRunning) {
        m_busRecProc.terminate();
    } else if (m_busRecording) {
        m_busRecording = false;
        emit busProbeChanged();
    }
}

void Backend::selectBusAudioFile(const QString &fileUrlOrPath) {
    QString p = fileUrlOrPath.trimmed();
    if (p.startsWith("file://"))
        p = QUrl(p).toLocalFile();
    const QFileInfo fi(p);
    if (!fi.exists() || !fi.isFile()) {
        m_busProbeError = "Audio file not found: " + p;
        emit busProbeChanged();
        return;
    }
    m_busAudioPath = fi.absoluteFilePath();
    m_busAudioInfo = QString("%1 (%2 KB)").arg(fi.fileName()).arg(fi.size() / 1024.0, 0, 'f', 1);
    m_busProbeError.clear();
    emit busProbeChanged();
}

void Backend::runBusProbe(const QString &audioPathOrPreset, const QString &prompt, int chunks, bool zeroText,
                          bool runPlacebo, bool thinking) {
    if (!m_healthy || !m_modelLoaded || m_busProbing)
        return;
    if (!m_busLoaded) {
        m_busProbeError = "Load or fit an L5 Ridge adapter first.";
        emit busProbeChanged();
        return;
    }
    m_busProbeSource = audioPathOrPreset.trimmed();
    if (m_busProbeSource.isEmpty())
        m_busProbeSource = !m_busAudioPath.isEmpty() ? m_busAudioPath : QString("preset:bursts_3");
    m_busProbePrompt = prompt.trimmed();
    m_busProbeChunks = std::clamp(chunks, 1, 4);
    m_busProbeZeroText = zeroText;
    m_busProbeRunPlacebo = runPlacebo;
    m_busProbeThinking = thinking;
    m_busProbing = true;
    m_busProbeStep = 0;
    m_busProbeError.clear();
    m_busProbeAudioOut = "Encoding audio -> L5 Bus -> generating...";
    m_busProbePlaceboOut = runPlacebo ? "(queued placebo control)" : "(disabled)";
    m_busProbeAudioMs = -1.0;
    m_busProbePlaceboMs = -1.0;
    emit busProbeChanged();
    runNextBusProbeStep();
}

void Backend::runNextBusProbeStep() {
    const int totalSteps = m_busProbeRunPlacebo ? 2 : 1;
    if (m_busProbeStep >= totalSteps) {
        m_busProbing = false;
        emit busProbeChanged();
        return;
    }
    const int step = m_busProbeStep;
    const bool placebo = (step == 1);
    if (placebo) {
        m_busProbePlaceboOut = "Running norm-matched shuffled L5 placebo...";
        emit busProbeChanged();
    }

    QJsonObject audioPart;
    audioPart["type"] = "input_audio";
    audioPart["chunks"] = m_busProbeChunks;
    audioPart["placebo"] = placebo;
    if (m_busProbeSource.startsWith("preset:")) {
        audioPart["test_preset"] = m_busProbeSource.mid(7);
    } else {
        QFile f(m_busProbeSource);
        if (!f.open(QIODevice::ReadOnly)) {
            m_busProbeError = "Cannot open audio file: " + m_busProbeSource;
            m_busProbing = false;
            emit busProbeChanged();
            return;
        }
        const QByteArray raw = f.readAll();
        QJsonObject ia;
        ia["data"] = QString::fromLatin1(raw.toBase64());
        ia["format"] = QFileInfo(m_busProbeSource).suffix().toLower();
        if (ia["format"].toString().isEmpty()) ia["format"] = "wav";
        audioPart["input_audio"] = ia;
    }

    QJsonArray content;
    content.append(audioPart);
    if (!m_busProbeZeroText && !m_busProbePrompt.isEmpty()) {
        content.append(QJsonObject{{"type", "text"}, {"text", "\n" + m_busProbePrompt}});
    }

    QJsonObject body;
    body["model"] = m_activeModel.isEmpty() ? QString("inkling-2-mini-abliterated") : m_activeModel;
    body["messages"] = QJsonArray{QJsonObject{{"role", "user"}, {"content", content}}};
    body["max_tokens"] = m_busProbeThinking ? 384 : 160;
    body["temperature"] = 0.0;
    body["stream"] = false;
    body["enable_thinking"] = m_busProbeThinking;
    body["reasoning_effort"] = m_busProbeThinking ? QString("low") : QString("none");

    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/chat/completions").arg(m_host).arg(m_port)));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(60000);

    auto timer = std::make_shared<QElapsedTimer>();
    timer->start();
    QNetworkReply *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, timer, step] {
        const double ms = double(timer->nsecsElapsed()) / 1e6;
        const QByteArray raw = reply->readAll();
        const QJsonObject obj = QJsonDocument::fromJson(raw).object();
        QString out;
        if (reply->error() == QNetworkReply::NoError) {
            const QJsonArray ch = obj.value("choices").toArray();
            if (!ch.isEmpty()) {
                const QJsonObject msg = ch[0].toObject().value("message").toObject();
                const QString think = msg.value("reasoning_content").toString().trimmed();
                const QString cont = msg.value("content").toString().trimmed();
                if (!think.isEmpty() && m_busProbeThinking) {
                    out = QString("[THINK]\n%1\n\n[ANSWER]\n%2")
                              .arg(think.left(280) + (think.size() > 280 ? "…" : ""))
                              .arg(cont.isEmpty() ? "(truncated)" : cont);
                } else {
                    out = cont.isEmpty() ? "(empty)" : cont;
                }
            }
        } else {
            QString err = obj.value("error").toObject().value("message").toString();
            if (err.isEmpty()) err = reply->errorString();
            m_busProbeError = err;
            out = "(error: " + err + ")";
        }
        reply->deleteLater();
        if (step == 0) {
            m_busProbeAudioOut = out;
            m_busProbeAudioMs = ms;
        } else {
            m_busProbePlaceboOut = out;
            m_busProbePlaceboMs = ms;
        }
        ++m_busProbeStep;
        emit busProbeChanged();
        runNextBusProbeStep();
    });
}
