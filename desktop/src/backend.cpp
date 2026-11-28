#include "backend.h"

#include <QClipboard>
#include <QCoreApplication>
#include <QDir>
#include <QDirIterator>
#include <QFile>
#include <QFileInfo>
#include <QGuiApplication>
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
    const QString cleanEs = "es_runs/overnight_rsi_v2/squidling_overnight_clean_no_unembed.safetensors";
    const QString defaultEs = "es_runs/overnight_rsi_v2/squidling_overnight_best.safetensors";
    if (QFileInfo::exists(resolvePath(cleanEs)))
        m_esWeights = cleanEs;
    else if (QFileInfo::exists(resolvePath(defaultEs)))
        m_esWeights = defaultEs;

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

    refreshAssets();
}

Backend::~Backend() {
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

QString Backend::detectRepoDir() const {
    const QString envDir = qEnvironmentVariable("SQUIDLING_DIR");
    if (!envDir.isEmpty() && QFileInfo::exists(envDir + "/native/build/apps/serve/ingine-serve"))
        return envDir;

    const QString appDir = QCoreApplication::applicationDirPath();
    for (const QString &cand : {
             QDir(appDir + "/../..").canonicalPath(),
             QDir(appDir + "/..").canonicalPath(),
             QDir::homePath() + "/Code/Squidling",
             QDir::currentPath(),
         }) {
        if (!cand.isEmpty() && QFileInfo::exists(cand + "/native/build/apps/serve/ingine-serve"))
            return cand;
    }
    return QDir::homePath() + "/Code/Squidling";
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
    gb -= 0.475 * double(std::clamp(m_expertsFp4, 0, 4));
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
    if (m_expertsFp4 > 0) a << "--experts-fp4" << QString::number(m_expertsFp4);
    a << "--prefill-chunk" << "1024"
      << "--draft-ctx" << "8192"
      << "--max-ctx" << QString::number(m_maxCtx);
    if (m_noVision) a << "--no-vision";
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
    return env + " " + resolvePath("native/build/apps/serve/ingine-serve") + " " + buildServeArgs().join(' ');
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
    const QString bin = resolvePath("native/build/apps/serve/ingine-serve");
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
            QVariantMap m;
            m["label"] = QString("%1 (%2 MB)").arg(rel).arg(fi.size() / (1024.0 * 1024.0), 0, 'f', 1);
            m["relPath"] = rel;
            ovs.append(m);
        }
    }
    m_overlays = ovs;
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
}

void Backend::clearLogs() {
    m_logs.clear();
    emit logsChanged();
}

void Backend::copyCli() {
    if (auto *cb = QGuiApplication::clipboard())
        cb->setText(cliPreview());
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
    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/models").arg(m_host).arg(m_port)));
    req.setTransferTimeout(900);
    QNetworkReply *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        m_healthInFlight = false;
        bool ok = false;
        QString model;
        if (reply->error() == QNetworkReply::NoError) {
            const QJsonObject obj = QJsonDocument::fromJson(reply->readAll()).object();
            const QJsonArray data = obj.value("data").toArray();
            ok = !data.isEmpty();
            if (ok)
                model = data[0].toObject().value("id").toString();
        }
        reply->deleteLater();
        if (ok != m_healthy || model != m_activeModel) {
            m_healthy = ok;
            m_activeModel = model;
            emit healthChanged();
            emit statusChanged();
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
void Backend::setExpertsFp4(int v) {
    v = std::clamp(v, 0, 4);
    if (v == m_expertsFp4) return;
    m_expertsFp4 = v;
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
