import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

// Native C++/CUDA L5 Modality Bus Workbench (Zero Python):
// Fit closed-form Ridge maps from frozen Whisper -> Layer 5 (B1), verify L5 oracle recovery,
// and run live mic/WAV/synthetic audio -> L5 Bus vs norm-matched shuffled placebo A/B probes.
Item {
    id: root

    property color accentColor: "#2de2e6"
    property color accentFg: "#080b10"
    property color panelBg: "#11151d"
    property color cellBg: "#0d1118"
    property color borderCol: "#202835"
    property color textPrimary: "#e6edf5"
    property color textMuted: "#7d8b9e"
    property int cornerRadius: 5

    property int fitLayer: 5
    property string fitPoint: "post"
    property int fitSlots: 4
    property string selectedPreset: "bursts_3"
    property bool usePreset: true
    property int probeChunks: 1
    property bool probeZeroText: false
    property bool probeRunPlacebo: true
    property bool probeThinking: false

    readonly property bool hasFieldFocus: fitLabelInput.activeFocus || fitDatasetInput.activeFocus
                                       || audioPathInput.activeFocus || probePromptInput.activeFocus

    component ChipBtn: Rectangle {
        property string text: ""
        property bool active: false
        property color activeCol: root.accentColor
        signal clicked()
        height: 22
        implicitWidth: lbl.implicitWidth + 14
        radius: 4
        color: active ? Qt.rgba(activeCol.r, activeCol.g, activeCol.b, 0.22) : root.cellBg
        border.width: 1
        border.color: active ? activeCol : root.borderCol
        Text {
            id: lbl
            anchors.centerIn: parent
            text: parent.text
            font.family: "monospace"
            font.pixelSize: 9
            font.bold: parent.active
            color: parent.active ? root.textPrimary : root.textMuted
        }
        MouseArea {
            anchors.fill: parent
            cursorShape: Qt.PointingHandCursor
            onClicked: parent.clicked()
        }
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 10
        spacing: 8

        // ── Top Status Bar ─────────────────────────────────────────────────────────────────────────
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 34
            radius: root.cornerRadius
            color: root.panelBg
            border.width: 1
            border.color: backend.busLoaded ? root.accentColor : root.borderCol

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 10; anchors.rightMargin: 10
                spacing: 8

                Rectangle {
                    width: 7; height: 7; radius: 4
                    color: backend.busError.length > 0 ? "#f87171"
                         : (backend.busLoaded ? "#34d399" : "#475569")
                }
                Text {
                    text: "L5 MODALITY BUS · WHISPER → RIDGE W → LAYER 5 (ZERO GRADIENTS)"
                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.textPrimary
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                }
                Text {
                    visible: backend.busError.length > 0
                    text: backend.busError
                    font.family: "monospace"; font.pixelSize: 9; color: "#fca5a5"
                    elide: Text.ElideRight
                    Layout.maximumWidth: 220
                }
                Text {
                    visible: backend.busError.length === 0
                    text: backend.busLoaded
                          ? (backend.busActiveLabel + " · L" + backend.busLayer + "·" + backend.busPoint.toUpperCase()
                             + " · K=" + backend.busSlots
                             + (backend.busValCos > 0 ? (" · cos " + backend.busValCos.toFixed(3)) : ""))
                          : "NO ADAPTER LOADED"
                    font.family: "monospace"; font.pixelSize: 9
                    color: backend.busLoaded ? "#6ee7b7" : root.textMuted
                }
                ChipBtn {
                    visible: backend.busLoaded
                    text: "UNLOAD"
                    active: true
                    activeCol: "#f87171"
                    onClicked: backend.unloadBusAdapter()
                }
                ChipBtn {
                    text: "SYNC"
                    active: false
                    onClicked: { backend.refreshBusAdapters(); backend.syncBusStatus(); }
                }
            }
        }

        // ── Main Two-Column Workbench ──────────────────────────────────────────────────────────────
        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 8

            // ── LEFT COLUMN: Adapters + Closed-Form Ridge Calibrator + Oracle Sweep ────────────────
            ColumnLayout {
                Layout.preferredWidth: Math.max(320, parent.width * 0.45)
                Layout.fillHeight: true
                spacing: 8

                // 1. Saved Ridge Adapters
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 132
                    radius: root.cornerRadius
                    color: root.panelBg
                    border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.margins: 8
                        spacing: 6

                        RowLayout {
                            Layout.fillWidth: true
                            Text {
                                text: "RIDGE ADAPTERS (" + backend.busAdapters.length + ")"
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.textPrimary
                                Layout.fillWidth: true
                            }
                            Text {
                                text: backend.busEncoderPath.length > 0 ? "WHISPER READY" : "NO WHISPER CACHE"
                                font.family: "monospace"; font.pixelSize: 8
                                color: backend.busEncoderPath.length > 0 ? "#6ee7b7" : "#fbbf24"
                            }
                        }

                        Flickable {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            contentHeight: adapterCol.implicitHeight
                            clip: true

                            ColumnLayout {
                                id: adapterCol
                                width: parent.width
                                spacing: 4

                                Text {
                                    visible: backend.busAdapters.length === 0
                                    text: "No adapters in adapters/*.safetensors yet — click FIT RIDGE ADAPTER below."
                                    font.family: "monospace"; font.pixelSize: 9; color: root.textMuted
                                    wrapMode: Text.WordWrap
                                    Layout.fillWidth: true
                                }

                                Repeater {
                                    model: backend.busAdapters
                                    delegate: Rectangle {
                                        readonly property bool isActive: backend.busLoaded && backend.busActivePath === modelData.path
                                        Layout.fillWidth: true
                                        implicitHeight: 34
                                        radius: 4
                                        color: isActive ? Qt.rgba(root.accentColor.r, root.accentColor.g, root.accentColor.b, 0.14) : root.cellBg
                                        border.width: 1
                                        border.color: isActive ? root.accentColor : root.borderCol

                                        RowLayout {
                                            anchors.fill: parent
                                            anchors.leftMargin: 8; anchors.rightMargin: 6
                                            spacing: 6

                                            ColumnLayout {
                                                Layout.fillWidth: true
                                                spacing: 1
                                                Text {
                                                    text: modelData.label
                                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                                    color: isActive ? root.textPrimary : "#c7d3e3"
                                                    elide: Text.ElideRight; Layout.fillWidth: true
                                                }
                                                Text {
                                                    text: "L" + modelData.layer + "·" + String(modelData.point).toUpperCase()
                                                          + " K=" + modelData.slots
                                                          + " · cos " + Number(modelData.valCos).toFixed(3)
                                                          + " · " + Number(modelData.sizeMb).toFixed(1) + " MB"
                                                    font.family: "monospace"; font.pixelSize: 8; color: root.textMuted
                                                    elide: Text.ElideRight; Layout.fillWidth: true
                                                }
                                            }
                                            ChipBtn {
                                                text: isActive ? "ACTIVE" : "LOAD"
                                                active: isActive
                                                activeCol: "#34d399"
                                                onClicked: backend.loadBusAdapter(modelData.path, "")
                                            }
                                            ChipBtn {
                                                text: "×"
                                                active: false
                                                onClicked: backend.deleteBusAdapter(modelData.path)
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // 2. Closed-Form Ridge Calibrator (100% Native C++/CUDA)
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 196
                    radius: root.cornerRadius
                    color: root.panelBg
                    border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.margins: 8
                        spacing: 6

                        Text {
                            text: "FIT CLOSED-FORM RIDGE ADAPTER (NATIVE CUDA)"
                            font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.textPrimary
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 6
                            TextField {
                                id: fitLabelInput
                                Layout.fillWidth: true
                                text: "whisper_acoustic_l5"
                                placeholderText: "Adapter label (e.g. whisper_qa_l5)"
                                font.family: "monospace"; font.pixelSize: 10
                                color: root.textPrimary
                                background: Rectangle {
                                    radius: 4; color: root.cellBg
                                    border.width: 1; border.color: fitLabelInput.activeFocus ? root.accentColor : root.borderCol
                                }
                            }
                        }

                        TextField {
                            id: fitDatasetInput
                            Layout.fillWidth: true
                            text: "builtin"
                            placeholderText: "'builtin' (120 acoustic clips) or path to WAV/JSONL folder"
                            font.family: "monospace"; font.pixelSize: 9
                            color: root.textPrimary
                            background: Rectangle {
                                radius: 4; color: root.cellBg
                                border.width: 1; border.color: fitDatasetInput.activeFocus ? root.accentColor : root.borderCol
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 4
                            Text { text: "SLOT K:"; font.family: "monospace"; font.pixelSize: 9; color: root.textMuted }
                            ChipBtn { text: "K=1"; active: root.fitSlots === 1; onClicked: root.fitSlots = 1 }
                            ChipBtn { text: "K=4"; active: root.fitSlots === 4; onClicked: root.fitSlots = 4 }
                            ChipBtn { text: "K=8"; active: root.fitSlots === 8; onClicked: root.fitSlots = 8 }
                            Item { Layout.fillWidth: true }
                            ChipBtn { text: "POST-L5 (B1)"; active: root.fitPoint === "post"; onClicked: root.fitPoint = "post" }
                            ChipBtn { text: "PRE-L5"; active: root.fitPoint === "pre"; onClicked: root.fitPoint = "pre" }
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 6
                            Rectangle {
                                Layout.fillWidth: true
                                height: 28
                                radius: 4
                                color: (backend.healthy && backend.modelLoaded && !backend.busFitting) ? root.accentColor : "#1b2330"
                                Text {
                                    anchors.centerIn: parent
                                    text: backend.busFitting ? "SOLVING RIDGE (CHOLESKY)..." : "FIT & HOT-LOAD RIDGE ADAPTER"
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: (backend.healthy && backend.modelLoaded && !backend.busFitting) ? root.accentFg : root.textMuted
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    enabled: backend.healthy && backend.modelLoaded && !backend.busFitting
                                    cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                                    onClicked: backend.fitBusAdapter(fitLabelInput.text, fitDatasetInput.text,
                                                                     root.fitLayer, root.fitPoint, root.fitSlots, 0.0, "")
                                }
                            }
                        }

                        Text {
                            visible: backend.busFitStatus.length > 0
                            text: backend.busFitStatus
                            font.family: "monospace"; font.pixelSize: 8
                            color: backend.busFitError ? "#fca5a5" : "#6ee7b7"
                            wrapMode: Text.WordWrap
                            Layout.fillWidth: true
                        }
                    }
                }

                // 3. Native L5 Text-Oracle Logit-Margin Sweep
                Rectangle {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    radius: root.cornerRadius
                    color: root.panelBg
                    border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.margins: 8
                        spacing: 6

                        RowLayout {
                            Layout.fillWidth: true
                            Text {
                                text: "L5 ORACLE LOGIT-MARGIN CHECK"
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.textPrimary
                                Layout.fillWidth: true
                            }
                            ChipBtn {
                                text: backend.busOracleRunning ? "RUNNING..." : "RUN ORACLE"
                                active: backend.healthy && backend.modelLoaded && !backend.busOracleRunning
                                onClicked: backend.runBusOracle()
                            }
                        }

                        Text {
                            visible: backend.busOracleStatus.length > 0
                            text: backend.busOracleStatus
                            font.family: "monospace"; font.pixelSize: 8; color: root.textMuted
                            elide: Text.ElideRight; Layout.fillWidth: true
                        }

                        Flickable {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            contentHeight: oracleCol.implicitHeight
                            clip: true

                            ColumnLayout {
                                id: oracleCol
                                width: parent.width
                                spacing: 5

                                Text {
                                    visible: backend.busOracleProbes.length === 0
                                    text: "Verifies Inkling-2-Mini's L5 bus directly on your weights:\nPost-L5 (B1) K=4/8 vs K=1 vs Pre-L5 vs Post-Loop L18."
                                    font.family: "monospace"; font.pixelSize: 9; color: root.textMuted
                                    wrapMode: Text.WordWrap
                                    Layout.fillWidth: true
                                }

                                Repeater {
                                    model: backend.busOracleProbes
                                    delegate: ColumnLayout {
                                        readonly property double rec: Math.max(0.0, Math.min(1.2, Number(modelData.recovery)))
                                        Layout.fillWidth: true
                                        spacing: 2
                                        RowLayout {
                                            Layout.fillWidth: true
                                            Text {
                                                text: modelData.name
                                                font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.textPrimary
                                                Layout.fillWidth: true
                                            }
                                            Text {
                                                text: (Number(modelData.recovery) * 100.0).toFixed(1) + "% rec · "
                                                      + (Number(modelData.flipAcc) * 100.0).toFixed(0) + "% flip"
                                                font.family: "monospace"; font.pixelSize: 9
                                                color: Number(modelData.recovery) > 0.5 ? "#6ee7b7"
                                                     : (Number(modelData.recovery) > 0.15 ? "#fcd34d" : "#fca5a5")
                                            }
                                        }
                                        Rectangle {
                                            Layout.fillWidth: true; height: 5; radius: 2; color: root.cellBg
                                            Rectangle {
                                                width: parent.width * Math.min(1.0, rec)
                                                height: parent.height; radius: 2
                                                color: Number(modelData.recovery) > 0.5 ? root.accentColor
                                                     : (Number(modelData.recovery) > 0.15 ? "#f59e0b" : "#ef4444")
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // ── RIGHT COLUMN: Live Mic/WAV/Synthetic Audio Hearing & Causal Placebo A/B ────────────
            ColumnLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 8

                // Audio Source + Controls Card
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 204
                    radius: root.cornerRadius
                    color: root.panelBg
                    border.width: 1; border.color: root.borderCol

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.margins: 8
                        spacing: 6

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 6
                            Text {
                                text: "AUDIO INPUT → L5 BUS"
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.textPrimary
                                Layout.fillWidth: true
                            }
                            ChipBtn {
                                text: backend.busRecording ? "● STOP MIC" : "REC MIC (4s)"
                                active: backend.busRecording
                                activeCol: "#ef4444"
                                onClicked: {
                                    root.usePreset = false;
                                    backend.recordBusMic(4);
                                }
                            }
                            ChipBtn {
                                text: "REC 8s"
                                active: false
                                onClicked: {
                                    root.usePreset = false;
                                    backend.recordBusMic(8);
                                }
                            }
                        }

                        // Quick built-in C++ synthetic audio clips
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 4
                            Repeater {
                                model: [
                                    { id: "bursts_3", lbl: "3 BURSTS" },
                                    { id: "bursts_5_reverb", lbl: "5+REVERB" },
                                    { id: "order_low_high", lbl: "LOW→HIGH" },
                                    { id: "order_high_low", lbl: "HIGH→LOW" },
                                    { id: "alarm_siren", lbl: "SIREN" },
                                    { id: "rain_noise", lbl: "RAIN" }
                                ]
                                delegate: ChipBtn {
                                    text: modelData.lbl
                                    active: root.usePreset && root.selectedPreset === modelData.id
                                    onClicked: {
                                        root.selectedPreset = modelData.id;
                                        root.usePreset = true;
                                    }
                                }
                            }
                        }

                        // Custom WAV/MP3 path + mic status
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 6
                            TextField {
                                id: audioPathInput
                                Layout.fillWidth: true
                                text: backend.busAudioPath
                                placeholderText: "Path to WAV/MP3/FLAC/OGG (or use REC MIC / synthetic clip above)"
                                font.family: "monospace"; font.pixelSize: 9
                                color: root.textPrimary
                                onTextEdited: root.usePreset = false
                                background: Rectangle {
                                    radius: 4; color: root.cellBg
                                    border.width: 1; border.color: audioPathInput.activeFocus ? root.accentColor : root.borderCol
                                }
                            }
                            ChipBtn {
                                text: "USE FILE"
                                active: !root.usePreset && audioPathInput.text.length > 0
                                onClicked: {
                                    root.usePreset = false;
                                    backend.selectBusAudioFile(audioPathInput.text);
                                }
                            }
                        }

                        Text {
                            visible: backend.busAudioInfo.length > 0
                            text: backend.busAudioInfo
                            font.family: "monospace"; font.pixelSize: 8; color: "#6ee7b7"
                            elide: Text.ElideRight; Layout.fillWidth: true
                        }

                        // Question prompt + controls
                        TextField {
                            id: probePromptInput
                            Layout.fillWidth: true
                            enabled: !root.probeZeroText
                            text: "Describe what you hear: how many bursts or events, pitch, indoor reverb vs dry, and order."
                            placeholderText: "Question about the audio..."
                            font.family: "monospace"; font.pixelSize: 9
                            color: root.probeZeroText ? root.textMuted : root.textPrimary
                            background: Rectangle {
                                radius: 4; color: root.cellBg
                                border.width: 1; border.color: probePromptInput.activeFocus ? root.accentColor : root.borderCol
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 4
                            Text { text: "SPLIT:"; font.family: "monospace"; font.pixelSize: 9; color: root.textMuted }
                            ChipBtn { text: "1×"; active: root.probeChunks === 1; onClicked: root.probeChunks = 1 }
                            ChipBtn { text: "2× ORDER"; active: root.probeChunks === 2; onClicked: root.probeChunks = 2 }
                            ChipBtn { text: "4×"; active: root.probeChunks === 4; onClicked: root.probeChunks = 4 }
                            ChipBtn { text: "ZERO-TEXT"; active: root.probeZeroText; activeCol: "#f59e0b"; onClicked: root.probeZeroText = !root.probeZeroText }
                            ChipBtn { text: "PLACEBO A/B"; active: root.probeRunPlacebo; activeCol: "#a78bfa"; onClicked: root.probeRunPlacebo = !root.probeRunPlacebo }
                            ChipBtn { text: "THINK"; active: root.probeThinking; onClicked: root.probeThinking = !root.probeThinking }
                            Item { Layout.fillWidth: true }
                            Rectangle {
                                Layout.preferredWidth: 112; height: 26; radius: 4
                                color: (backend.healthy && backend.modelLoaded && backend.busLoaded && !backend.busProbing)
                                       ? root.accentColor : "#1b2330"
                                Text {
                                    anchors.centerIn: parent
                                    text: backend.busProbing ? "PROBING..." : "RUN LIVE PROBE"
                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                    color: (backend.healthy && backend.modelLoaded && backend.busLoaded && !backend.busProbing)
                                           ? root.accentFg : root.textMuted
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    enabled: backend.healthy && backend.modelLoaded && backend.busLoaded && !backend.busProbing
                                    cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                                    onClicked: {
                                        var src = root.usePreset ? ("preset:" + root.selectedPreset) : audioPathInput.text;
                                        backend.runBusProbe(src, probePromptInput.text, root.probeChunks,
                                                            root.probeZeroText, root.probeRunPlacebo, root.probeThinking);
                                    }
                                }
                            }
                        }
                    }
                }

                Text {
                    visible: backend.busProbeError.length > 0
                    text: backend.busProbeError
                    font.family: "monospace"; font.pixelSize: 9; color: "#fca5a5"
                    wrapMode: Text.WordWrap
                    Layout.fillWidth: true
                }

                // Causal A/B Output Panels (Real Audio -> L5 Bus vs Shuffled Placebo Control)
                RowLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 8

                    // Real Audio -> L5 Bus
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        radius: root.cornerRadius
                        color: root.panelBg
                        border.width: 1
                        border.color: backend.busProbeAudioMs >= 0 ? root.accentColor : root.borderCol

                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 8
                            spacing: 6
                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: "AUDIO → L5 BUS"
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentColor
                                    Layout.fillWidth: true
                                }
                                Text {
                                    visible: backend.busProbeAudioMs >= 0
                                    text: backend.busProbeAudioMs.toFixed(0) + " ms"
                                    font.family: "monospace"; font.pixelSize: 9; color: "#6ee7b7"
                                }
                            }
                            ScrollView {
                                Layout.fillWidth: true; Layout.fillHeight: true
                                clip: true
                                TextArea {
                                    readOnly: true; selectByMouse: true
                                    wrapMode: TextArea.WordWrap
                                    font.family: "monospace"; font.pixelSize: 10
                                    color: root.textPrimary
                                    background: Rectangle { radius: 4; color: root.cellBg }
                                    text: backend.busProbeAudioOut.length > 0
                                          ? backend.busProbeAudioOut
                                          : "Fit or load an L5 Ridge adapter, pick an audio clip or record mic, and click RUN LIVE PROBE."
                                }
                            }
                        }
                    }

                    // Shuffled Placebo Control
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        radius: root.cornerRadius
                        color: root.panelBg
                        border.width: 1
                        border.color: root.borderCol

                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 8
                            spacing: 6
                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: "SHUFFLED L5 PLACEBO"
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#c4b5fd"
                                    Layout.fillWidth: true
                                }
                                Text {
                                    visible: backend.busProbePlaceboMs >= 0
                                    text: backend.busProbePlaceboMs.toFixed(0) + " ms"
                                    font.family: "monospace"; font.pixelSize: 9; color: root.textMuted
                                }
                            }
                            ScrollView {
                                Layout.fillWidth: true; Layout.fillHeight: true
                                clip: true
                                TextArea {
                                    readOnly: true; selectByMouse: true
                                    wrapMode: TextArea.WordWrap
                                    font.family: "monospace"; font.pixelSize: 10
                                    color: "#b4c0d2"
                                    background: Rectangle { radius: 4; color: root.cellBg }
                                    text: backend.busProbePlaceboOut.length > 0
                                          ? backend.busProbePlaceboOut
                                          : "Norm-matched channel-shuffled L5 control output appears here for causal A/B comparison."
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
