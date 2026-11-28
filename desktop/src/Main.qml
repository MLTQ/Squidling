import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import Squidling 1.0

ApplicationWindow {
    id: win
    width: 1140
    height: 720
    minimumWidth: 900
    minimumHeight: 600
    visible: true
    title: "Squidling"
    color: "#0c0f14"

    Material.theme: Material.Dark
    Material.accent: theme.accent
    Material.roundedScale: theme.radius

    property int activeTab: 0  // 0 = Telemetry, 1 = Affect, 2 = Logs
    property bool helpOpen: false
    property string selectedAffectSlug: backend.affects.length > 0 ? backend.affects[0].slug : ""
    property string confirmDeleteSlug: ""
    property string affectFilter: ""

    readonly property bool anyFieldFocused: promptInput.activeFocus || hostField.activeFocus || portField.activeFocus || cudaField.activeFocus
                                         || discoverLabelInput.activeFocus || discoverDescInput.activeFocus || affectFilterInput.activeFocus

    function filteredAffects() {
        var q = win.affectFilter.trim().toLowerCase();
        var all = backend.affects;
        if (!q) return all;
        var out = [];
        for (var i = 0; i < all.length; ++i) {
            var a = all[i];
            var hay = (a.label + " " + a.slug + " " + a.opposite + " " + a.description).toLowerCase();
            if (hay.indexOf(q) >= 0) out.push(a);
        }
        return out;
    }

    Timer {
        id: deleteConfirmTimer
        interval: 2600
        onTriggered: win.confirmDeleteSlug = ""
    }

    Connections {
        target: backend
        function onAffectDiscovered(slug) {
            win.selectedAffectSlug = slug;
            discoverLabelInput.text = "";
            discoverDescInput.text = "";
            affectFilterInput.text = "";
        }
        function onAffectsChanged() {
            var all = backend.affects;
            if (all.length === 0) {
                win.selectedAffectSlug = "";
                return;
            }
            var found = false;
            for (var i = 0; i < all.length; ++i) {
                if (all[i].slug === win.selectedAffectSlug) { found = true; break; }
            }
            if (!found) win.selectedAffectSlug = all[0].slug;
        }
    }

    readonly property color panelBg: "#11151d"
    readonly property color cellBg: "#0d1118"
    readonly property color borderCol: "#202835"
    readonly property color textPrimary: "#e6edf5"
    readonly property color textMuted: "#7d8b9e"
    readonly property int r: Math.min(6, theme.radius)

    Shortcut { sequence: "Space"; context: Qt.ApplicationShortcut; onActivated: if (!win.anyFieldFocused) backend.toggleEngine() }
    Shortcut { sequence: "R"; context: Qt.ApplicationShortcut; onActivated: if (!win.anyFieldFocused) backend.restartEngine() }
    Shortcut { sequence: "1"; context: Qt.ApplicationShortcut; onActivated: if (!win.anyFieldFocused) win.activeTab = 0 }
    Shortcut { sequence: "2"; context: Qt.ApplicationShortcut; onActivated: if (!win.anyFieldFocused) win.activeTab = 1 }
    Shortcut { sequence: "3"; context: Qt.ApplicationShortcut; onActivated: if (!win.anyFieldFocused) win.activeTab = 2 }
    Shortcut { sequence: "0"; context: Qt.ApplicationShortcut; onActivated: if (!win.anyFieldFocused) backend.resetAffects() }
    Shortcut { sequence: "C"; context: Qt.ApplicationShortcut; onActivated: if (!win.anyFieldFocused) backend.copyCli() }
    Shortcut { sequence: "?"; context: Qt.ApplicationShortcut; onActivated: if (!win.anyFieldFocused) win.helpOpen = !win.helpOpen }
    Shortcut { sequence: "Escape"; context: Qt.ApplicationShortcut; onActivated: { win.helpOpen = false; win.confirmDeleteSlug = ""; } }
    Shortcut { sequence: "Q"; context: Qt.ApplicationShortcut; onActivated: if (!win.anyFieldFocused) Qt.quit() }

    component SegButton: Rectangle {
        property string text: ""
        property bool active: false
        signal clicked()
        height: 24
        radius: Math.min(4, theme.radius)
        color: active ? Qt.rgba(Qt.color(theme.accent).r, Qt.color(theme.accent).g, Qt.color(theme.accent).b, 0.22) : "#0d1118"
        border.width: 1
        border.color: active ? theme.accent : borderCol
        Layout.fillWidth: true
        Text {
            anchors.centerIn: parent
            text: parent.text
            font.family: "monospace"
            font.pixelSize: 11
            font.bold: parent.active
            color: parent.active ? textPrimary : textMuted
        }
        MouseArea {
            anchors.fill: parent
            cursorShape: Qt.PointingHandCursor
            onClicked: parent.clicked()
        }
    }

    component ToggleChip: Rectangle {
        property string label: ""
        property bool checked: false
        signal toggled(bool v)
        height: 24
        radius: Math.min(4, theme.radius)
        color: checked ? Qt.rgba(Qt.color(theme.accent).r, Qt.color(theme.accent).g, Qt.color(theme.accent).b, 0.16) : "#0d1118"
        border.width: 1
        border.color: checked ? theme.accent : borderCol
        Layout.fillWidth: true
        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 7
            anchors.rightMargin: 7
            spacing: 5
            Rectangle {
                width: 6; height: 6; radius: 3
                color: checked ? theme.accent : "#394456"
            }
            Text {
                text: label
                font.family: "monospace"
                font.pixelSize: 10
                color: checked ? textPrimary : textMuted
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
        }
        MouseArea {
            anchors.fill: parent
            cursorShape: Qt.PointingHandCursor
            onClicked: parent.toggled(!parent.checked)
        }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // ── Top Hardware & Daemon Status Bar ───────────────────────────────────────────────────────
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 42
            color: "#0f131a"
            Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: borderCol }

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 12
                anchors.rightMargin: 12
                spacing: 10

                // Brand + Status LED
                RowLayout {
                    spacing: 7
                    Rectangle {
                        width: 8; height: 8; radius: 4
                        color: backend.healthy ? "#22c55e" : (backend.running ? "#f59e0b" : "#475569")
                    }
                    Text {
                        text: "SQUIDLING"
                        font.family: "monospace"
                        font.pixelSize: 13
                        font.bold: true
                        color: textPrimary
                    }
                    Rectangle {
                        Layout.preferredHeight: 20
                        Layout.preferredWidth: statusLbl.implicitWidth + 14
                        radius: Math.min(4, theme.radius)
                        color: backend.healthy ? "#0d261a" : (backend.running ? "#2b200d" : "#151a22")
                        border.width: 1
                        border.color: backend.healthy ? "#1f6a43" : (backend.running ? "#855b14" : borderCol)
                        Text {
                            id: statusLbl
                            anchors.centerIn: parent
                            text: backend.statusText
                            font.family: "monospace"
                            font.pixelSize: 10
                            color: backend.healthy ? "#6ee7b7" : (backend.running ? "#fcd34d" : textMuted)
                        }
                    }
                }

                // Live GPU Chips
                Repeater {
                    model: backend.gpus
                    delegate: Rectangle {
                        Layout.preferredHeight: 22
                        Layout.preferredWidth: gpuTxt.implicitWidth + 14
                        radius: Math.min(4, theme.radius)
                        color: cellBg
                        border.width: 1
                        border.color: borderCol
                        Text {
                            id: gpuTxt
                            anchors.centerIn: parent
                            font.family: "monospace"
                            font.pixelSize: 10
                            color: "#b9c6d8"
                            text: "G" + modelData.index + " " + modelData.usedGb.toFixed(1) + "/" + modelData.totalGb.toFixed(0) + "G  "
                                  + modelData.temp + "°C  " + modelData.power.toFixed(0) + "W"
                        }
                    }
                }

                Item { Layout.fillWidth: true }

                // Live Tap Speed Readout
                Text {
                    visible: tapScope.tokPerSec > 0.1
                    font.family: "monospace"
                    font.pixelSize: 11
                    font.bold: true
                    color: theme.accent
                    text: tapScope.tokPerSec.toFixed(1) + " tok/s"
                          + (tapScope.specWidth > 1 ? (" · " + tapScope.specAccepted + "/" + tapScope.specWidth) : "")
                }

                // Start / Stop + Restart + Keys
                Rectangle {
                    Layout.preferredHeight: 26
                    Layout.preferredWidth: 82
                    radius: Math.min(4, theme.radius)
                    color: backend.running ? "#341419" : theme.accent
                    border.width: 1
                    border.color: backend.running ? "#b91c1c" : theme.accent
                    Text {
                        anchors.centerIn: parent
                        text: backend.running ? "STOP" : "LAUNCH"
                        font.family: "monospace"
                        font.pixelSize: 11
                        font.bold: true
                        color: backend.running ? "#fca5a5" : theme.accentForeground
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: backend.toggleEngine()
                    }
                }

                Rectangle {
                    Layout.preferredHeight: 26; Layout.preferredWidth: 28; radius: Math.min(4, theme.radius)
                    color: cellBg; border.width: 1; border.color: borderCol
                    Text { anchors.centerIn: parent; text: "R"; font.family: "monospace"; font.pixelSize: 11; color: textPrimary }
                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.restartEngine() }
                }

                Rectangle {
                    Layout.preferredHeight: 26; Layout.preferredWidth: 26; radius: Math.min(4, theme.radius)
                    color: win.helpOpen ? theme.accent : cellBg
                    border.width: 1; border.color: win.helpOpen ? theme.accent : borderCol
                    Text { anchors.centerIn: parent; text: "?"; font.family: "monospace"; font.pixelSize: 11; color: win.helpOpen ? theme.accentForeground : textMuted }
                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: win.helpOpen = !win.helpOpen }
                }
            }
        }

        // ── Main Two-Pane Instrument Body ──────────────────────────────────────────────────────────
        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            // ── Left Pane: Concise Technical Engine Loader ─────────────────────────────────────────
            Rectangle {
                Layout.preferredWidth: 368
                Layout.fillHeight: true
                color: panelBg
                Rectangle { anchors.right: parent.right; width: 1; height: parent.height; color: borderCol }

                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 12
                    spacing: 9

                    // Presets
                    Text { text: "PROFILES"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textMuted }
                    GridLayout {
                        columns: 2
                        columnSpacing: 6
                        rowSpacing: 6
                        Layout.fillWidth: true
                        SegButton {
                            text: "3P · 4090"
                            active: backend.loopPasses === 3 && !backend.kvSidecar
                            onClicked: backend.applyPreset("3p_4090")
                        }
                        SegButton {
                            text: "4P · 4090"
                            active: backend.loopPasses === 4 && !backend.kvSidecar
                            onClicked: backend.applyPreset("4p_4090")
                        }
                        SegButton {
                            text: "3P · SIDECAR 512K"
                            active: backend.loopPasses === 3 && backend.kvSidecar
                            onClicked: backend.applyPreset("3p_sidecar")
                        }
                        SegButton {
                            text: "4P · SIDECAR 512K"
                            active: backend.loopPasses === 4 && backend.kvSidecar
                            onClicked: backend.applyPreset("4p_sidecar")
                        }
                    }

                    Rectangle { Layout.fillWidth: true; height: 1; color: borderCol }

                    // Loop Passes
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        Text { text: "LOOP PASSES"; font.family: "monospace"; font.pixelSize: 10; color: textMuted; Layout.preferredWidth: 88 }
                        SegButton { text: "3P"; active: backend.loopPasses === 3; onClicked: backend.loopPasses = 3 }
                        SegButton { text: "4P"; active: backend.loopPasses === 4; onClicked: backend.loopPasses = 4 }
                        SegButton { text: "5P"; active: backend.loopPasses === 5; onClicked: backend.loopPasses = 5 }
                    }

                    // Speculative Decoding Mode
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        Text { text: "SPECULATOR"; font.family: "monospace"; font.pixelSize: 10; color: textMuted; Layout.preferredWidth: 88 }
                        SegButton { text: "OFF"; active: backend.specMode === "off"; onClicked: backend.specMode = "off" }
                        SegButton { text: "LINEAR"; active: backend.specMode === "linear"; onClicked: backend.specMode = "linear" }
                        SegButton { text: "TREE"; active: backend.specMode === "tree"; onClicked: backend.specMode = "tree" }
                    }

                    // Spec threshold / tree alpha
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        visible: backend.specMode !== "off"
                        Text {
                            text: backend.specMode === "tree" ? "TREE ALPHA" : "CONF THRESH"
                            font.family: "monospace"; font.pixelSize: 10; color: textMuted; Layout.preferredWidth: 88
                        }
                        Slider {
                            Layout.fillWidth: true
                            from: 0.25; to: 0.95; stepSize: 0.05
                            value: backend.specThreshold
                            onMoved: backend.specThreshold = value
                        }
                        Text {
                            text: backend.specThreshold.toFixed(2)
                            font.family: "monospace"; font.pixelSize: 11; color: textPrimary; Layout.preferredWidth: 34; horizontalAlignment: Text.AlignRight
                        }
                    }

                    // KV Cache Compression
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        Text { text: "KV CACHE"; font.family: "monospace"; font.pixelSize: 10; color: textMuted; Layout.preferredWidth: 88 }
                        SegButton { text: "LD-TQ"; active: backend.kvMode === "loopdelta"; onClicked: backend.kvMode = "loopdelta" }
                        SegButton { text: "TQ4"; active: backend.kvMode === "tq4"; onClicked: backend.kvMode = "tq4" }
                        SegButton { text: "FP8"; active: backend.kvMode === "fp8"; onClicked: backend.kvMode = "fp8" }
                        SegButton { text: "BF16"; active: backend.kvMode === "bf16"; onClicked: backend.kvMode = "bf16" }
                    }

                    // Context Length
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 5
                        Text { text: "MAX CTX"; font.family: "monospace"; font.pixelSize: 10; color: textMuted; Layout.preferredWidth: 88 }
                        SegButton { text: "32K"; active: backend.maxCtx === 32768; onClicked: backend.maxCtx = 32768 }
                        SegButton { text: "128K"; active: backend.maxCtx === 131072; onClicked: backend.maxCtx = 131072 }
                        SegButton { text: "256K"; active: backend.maxCtx === 262144; onClicked: backend.maxCtx = 262144 }
                        SegButton { text: "512K"; active: backend.maxCtx === 524288; onClicked: backend.maxCtx = 524288 }
                        SegButton { text: "1M"; active: backend.maxCtx === 1048576; onClicked: backend.maxCtx = 1048576 }
                    }

                    // Memory & Offload Switches
                    GridLayout {
                        columns: 2
                        columnSpacing: 6
                        rowSpacing: 6
                        Layout.fillWidth: true
                        ToggleChip { label: "SIDECAR GPU KV"; checked: backend.kvSidecar; onToggled: function(v) { backend.kvSidecar = v } }
                        ToggleChip { label: "DENSE FP8"; checked: backend.denseFp8; onToggled: function(v) { backend.denseFp8 = v } }
                        ToggleChip { label: "EMBED CPU"; checked: backend.embedCpu; onToggled: function(v) { backend.embedCpu = v } }
                        ToggleChip { label: "NO VISION"; checked: backend.noVision; onToggled: function(v) { backend.noVision = v } }
                    }

                    // FP4 MoE Experts
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        Text { text: "EXPERTS FP4"; font.family: "monospace"; font.pixelSize: 10; color: textMuted; Layout.preferredWidth: 88 }
                        Repeater {
                            model: [0, 1, 2, 3, 4]
                            delegate: SegButton {
                                text: String(modelData)
                                active: backend.expertsFp4 === modelData
                                onClicked: backend.expertsFp4 = modelData
                            }
                        }
                    }

                    // ES Overlay Selector
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 3
                        RowLayout {
                            Layout.fillWidth: true
                            Text { text: "ES WEIGHTS OVERLAY"; font.family: "monospace"; font.pixelSize: 10; color: textMuted }
                            Item { Layout.fillWidth: true }
                            Text {
                                text: "RESCAN"
                                font.family: "monospace"; font.pixelSize: 9; color: theme.accent
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.refreshAssets() }
                            }
                        }
                        ComboBox {
                            id: overlayBox
                            Layout.fillWidth: true
                            Layout.preferredHeight: 30
                            font.family: "monospace"
                            font.pixelSize: 10
                            model: backend.overlays
                            textRole: "label"
                            currentIndex: {
                                for (var i = 0; i < backend.overlays.length; ++i)
                                    if (backend.overlays[i].relPath === backend.esWeights) return i;
                                return 0;
                            }
                            onActivated: function(idx) {
                                if (idx >= 0 && idx < backend.overlays.length)
                                    backend.esWeights = backend.overlays[idx].relPath;
                            }
                        }
                    }

                    // Host / Port / CUDA_VISIBLE_DEVICES
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        TextField {
                            id: hostField
                            Layout.fillWidth: true
                            font.family: "monospace"; font.pixelSize: 11
                            placeholderText: "Host"
                            text: backend.host
                            onEditingFinished: backend.host = text
                        }
                        TextField {
                            id: portField
                            Layout.preferredWidth: 74
                            font.family: "monospace"; font.pixelSize: 11
                            placeholderText: "Port"
                            text: String(backend.port)
                            onEditingFinished: { var n = parseInt(text); if (n > 0 && n < 65536) backend.port = n; }
                        }
                        TextField {
                            id: cudaField
                            Layout.preferredWidth: 64
                            enabled: !backend.kvSidecar
                            font.family: "monospace"; font.pixelSize: 11
                            placeholderText: "GPU"
                            text: backend.cudaDevices
                            onEditingFinished: backend.cudaDevices = text
                        }
                    }

                    // VRAM Budget Estimator
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 44
                        radius: r
                        color: cellBg
                        border.width: 1
                        border.color: borderCol
                        RowLayout {
                            anchors.fill: parent
                            anchors.leftMargin: 9
                            anchors.rightMargin: 9
                            ColumnLayout {
                                spacing: 1
                                Text { text: "EST PRIMARY VRAM"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                                Text {
                                    text: backend.vramPrimaryGb.toFixed(2) + " GiB"
                                    font.family: "monospace"; font.pixelSize: 12; font.bold: true
                                    color: backend.vramPrimaryGb > 22.8 ? "#f87171" : "#6ee7b7"
                                }
                            }
                            Item { Layout.fillWidth: true }
                            ColumnLayout {
                                spacing: 1
                                visible: backend.kvSidecar
                                Text { text: "EST SIDECAR"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                                Text {
                                    text: backend.vramSidecarGb.toFixed(2) + " GiB"
                                    font.family: "monospace"; font.pixelSize: 12; font.bold: true
                                    color: backend.vramSidecarGb > 7.5 ? "#f87171" : theme.accent
                                }
                            }
                            Item { Layout.fillWidth: true; visible: backend.kvSidecar }
                            ColumnLayout {
                                spacing: 1
                                Text { text: "KV RATE"; font.family: "monospace"; font.pixelSize: 9; color: textMuted; horizontalAlignment: Text.AlignRight; Layout.alignment: Qt.AlignRight }
                                Text {
                                    text: backend.kvKibPerTok.toFixed(2) + " KiB/t"
                                    font.family: "monospace"; font.pixelSize: 11; color: textPrimary; Layout.alignment: Qt.AlignRight
                                }
                            }
                        }
                    }

                    Item { Layout.fillHeight: true }

                    // CLI Preview + Copy
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 54
                        radius: r
                        color: "#090c11"
                        border.width: 1
                        border.color: borderCol
                        RowLayout {
                            anchors.fill: parent
                            anchors.margins: 6
                            spacing: 6
                            Text {
                                Layout.fillWidth: true
                                Layout.fillHeight: true
                                text: backend.cliPreview
                                font.family: "monospace"
                                font.pixelSize: 9
                                color: "#8b9bb0"
                                wrapMode: Text.WrapAnywhere
                                elide: Text.ElideRight
                                maximumLineCount: 3
                            }
                            Rectangle {
                                width: 42; height: 24; radius: Math.min(4, theme.radius)
                                color: cellBg; border.width: 1; border.color: borderCol
                                Text { anchors.centerIn: parent; text: "COPY"; font.family: "monospace"; font.pixelSize: 9; color: theme.accent }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.copyCli() }
                            }
                        }
                    }
                }
            }

            // ── Right Pane: Native Oscilloscope / Live Affect Steering / Logs ──────────────────────
            ColumnLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 0

                // Compact Tool Tab Strip
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 34
                    color: "#0f131a"
                    Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: borderCol }

                    RowLayout {
                        anchors.fill: parent
                        anchors.leftMargin: 10
                        anchors.rightMargin: 10
                        spacing: 6

                        Repeater {
                            model: [
                                { id: 0, label: "[1] TELEMETRY SCOPE" },
                                { id: 1, label: "[2] AFFECT STEERING" + (backend.activeSteerCount > 0 ? (" (" + backend.activeSteerCount + ")") : "") },
                                { id: 2, label: "[3] DAEMON LOGS" }
                            ]
                            delegate: Rectangle {
                                Layout.preferredHeight: 24
                                Layout.preferredWidth: tabTxt.implicitWidth + 18
                                radius: Math.min(4, theme.radius)
                                color: win.activeTab === modelData.id ? Qt.rgba(Qt.color(theme.accent).r, Qt.color(theme.accent).g, Qt.color(theme.accent).b, 0.18) : "transparent"
                                border.width: win.activeTab === modelData.id ? 1 : 0
                                border.color: theme.accent
                                Text {
                                    id: tabTxt
                                    anchors.centerIn: parent
                                    text: modelData.label
                                    font.family: "monospace"
                                    font.pixelSize: 10
                                    font.bold: win.activeTab === modelData.id
                                    color: win.activeTab === modelData.id ? textPrimary : textMuted
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: win.activeTab = modelData.id
                                }
                            }
                        }

                        Item { Layout.fillWidth: true }

                        Text {
                            font.family: "monospace"
                            font.pixelSize: 10
                            color: textMuted
                            text: "API  http://" + backend.host + ":" + backend.port + "/v1"
                        }
                    }
                }

                // Tab 0: Native 60 FPS Residual Tap Oscilloscope
                ColumnLayout {
                    visible: win.activeTab === 0
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 0

                    Item {
                        Layout.fillWidth: true
                        Layout.fillHeight: true

                        TapScopeItem {
                            id: tapScope
                            anchors.fill: parent
                            socketPath: backend.tapSocket
                            tokenizerPath: backend.repoDir + "/models/Inkling-2-Mini/tokenizer.json"
                            accentColor: theme.accent
                        }

                        // Live Decoded Output Stream Panel directly beneath the 3D Surprisal Sphere
                        Rectangle {
                            readonly property real pad: 10
                            readonly property real sphereBottom: pad + (tapScope.height - 3 * pad) * 0.62
                            x: tapScope.width * 0.50 + 5
                            y: sphereBottom + pad
                            width: Math.max(120, tapScope.width * 0.50 - 15)
                            height: Math.max(60, tapScope.height - y - pad)
                            color: "#10141b"
                            border.width: 1
                            border.color: "#1e2631"

                            ColumnLayout {
                                anchors.fill: parent
                                anchors.margins: 0
                                spacing: 0

                                // Header bar
                                RowLayout {
                                    Layout.fillWidth: true
                                    Layout.preferredHeight: 22
                                    Layout.leftMargin: 8
                                    Layout.rightMargin: 8
                                    spacing: 6

                                    Rectangle {
                                        width: 6; height: 6; radius: 3
                                        color: tapScope.phase === "decode" ? "#34d399"
                                             : (tapScope.phase === "prefill" ? "#fbbf24" : "#394456")
                                    }
                                    Text {
                                        text: "LIVE OUTPUT"
                                        font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textMuted
                                    }
                                    Text {
                                        visible: tapScope.liveTokens > 0
                                        text: (tapScope.exactStream ? "FULL" : "SAMPLED") + " · " + tapScope.liveTokens + " tok"
                                        font.family: "monospace"; font.pixelSize: 9
                                        color: tapScope.exactStream ? "#34d399" : "#fbbf24"
                                    }
                                    Item { Layout.fillWidth: true }
                                    Text {
                                        text: "COPY"
                                        font.family: "monospace"; font.pixelSize: 9; color: textMuted
                                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: tapScope.copyOutput() }
                                    }
                                    Text {
                                        text: "CLR"
                                        font.family: "monospace"; font.pixelSize: 9; color: textMuted
                                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: tapScope.clearOutput() }
                                    }
                                }

                                Rectangle { Layout.fillWidth: true; Layout.preferredHeight: 1; color: "#19202b" }

                                Flickable {
                                    id: outputFlick
                                    Layout.fillWidth: true
                                    Layout.fillHeight: true
                                    clip: true
                                    contentWidth: width
                                    contentHeight: Math.max(height, liveOutArea.implicitHeight + 8)
                                    boundsBehavior: Flickable.StopAtBounds

                                    property bool stickBottom: true
                                    onContentYChanged: {
                                        if (moving) stickBottom = (contentY + height >= contentHeight - 24);
                                    }
                                    onContentHeightChanged: {
                                        if (stickBottom) contentY = Math.max(0, contentHeight - height);
                                    }

                                    TextArea {
                                        id: liveOutArea
                                        width: outputFlick.width
                                        readOnly: true
                                        selectByMouse: true
                                        wrapMode: TextArea.Wrap
                                        topPadding: 5; bottomPadding: 6; leftPadding: 8; rightPadding: 8
                                        font.family: "monospace"
                                        font.pixelSize: 10
                                        color: tapScope.liveOutput.length > 0 ? "#cbd5e1" : "#4b5869"
                                        background: null
                                        text: tapScope.liveOutput.length > 0
                                              ? tapScope.liveOutput
                                              : "(idle — live decoded prompt tail & generated tokens appear here)"
                                    }
                                }
                            }
                        }
                    }

                    // Bottom Telemetry Numeric Strip
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 34
                        color: "#0f131a"
                        Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: borderCol }
                        RowLayout {
                            anchors.fill: parent
                            anchors.leftMargin: 12
                            anchors.rightMargin: 12
                            spacing: 16
                            Text { font.family: "monospace"; font.pixelSize: 10; color: textMuted; text: "PHASE: " + tapScope.phase.toUpperCase() }
                            Text { font.family: "monospace"; font.pixelSize: 10; color: textPrimary; text: "POS: " + tapScope.position }
                            Text { font.family: "monospace"; font.pixelSize: 10; color: theme.accent; text: "LOOP DRIFT: " + tapScope.loopDrift.toFixed(4) }
                            Text { font.family: "monospace"; font.pixelSize: 10; color: "#c084fc"; text: "VELOCITY: " + tapScope.latentVelocity.toFixed(3) }
                            Text { font.family: "monospace"; font.pixelSize: 10; color: "#34d399"; text: "SPEC: " + (tapScope.specRatio * 100).toFixed(0) + "%" }
                            Text { font.family: "monospace"; font.pixelSize: 10; color: textMuted; text: "PKTS: " + tapScope.packetsTotal }
                            Item { Layout.fillWidth: true }
                            Text {
                                text: "CLEAR"
                                font.family: "monospace"; font.pixelSize: 10; color: textMuted
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: tapScope.clearTrace() }
                            }
                        }
                    }
                }

                // Tab 1: Zero-Restart Live Affect Neuron Steering
                ColumnLayout {
                    visible: win.activeTab === 1
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.margins: 12
                    spacing: 10

                    // Mode & Top-K Control Strip
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        SegButton { text: "HYBRID"; active: backend.steerMode === "both"; onClicked: backend.steerMode = "both"; Layout.preferredWidth: 80 }
                        SegButton { text: "TOP-K NEURONS"; active: backend.steerMode === "neurons"; onClicked: backend.steerMode = "neurons"; Layout.preferredWidth: 110 }
                        SegButton { text: "VECTOR"; active: backend.steerMode === "bias"; onClicked: backend.steerMode = "bias"; Layout.preferredWidth: 80 }

                        Text { text: "K=" + backend.steerTopK; font.family: "monospace"; font.pixelSize: 10; color: theme.accent; Layout.leftMargin: 6 }
                        Slider {
                            Layout.preferredWidth: 100
                            from: 64; to: 2048; stepSize: 64
                            value: backend.steerTopK
                            onMoved: backend.steerTopK = Math.round(value)
                        }

                        Item { Layout.fillWidth: true }

                        Text {
                            visible: backend.lastApplyMs >= 0
                            font.family: "monospace"; font.pixelSize: 10; color: "#6ee7b7"
                            text: "HOT-SWAP " + backend.lastApplyMs.toFixed(2) + " ms"
                        }

                        Rectangle {
                            Layout.preferredHeight: 24; Layout.preferredWidth: 92; radius: Math.min(4, theme.radius)
                            color: "#221417"; border.width: 1; border.color: "#7f1d1d"
                            Text { anchors.centerIn: parent; text: "RESET [0]"; font.family: "monospace"; font.pixelSize: 10; color: "#fca5a5" }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.resetAffects() }
                        }
                    }

                    // Discover New Concept Neuron + Live Filter Bar
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: backend.discoverStatus.length > 0 ? 64 : 38
                        radius: r
                        color: panelBg
                        border.width: 1
                        border.color: backend.discovering ? theme.accent : borderCol

                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 6
                            spacing: 4

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 6

                                TextField {
                                    id: discoverLabelInput
                                    Layout.preferredWidth: 160
                                    Layout.preferredHeight: 26
                                    topPadding: 3; bottomPadding: 3
                                    enabled: !backend.discovering
                                    font.family: "monospace"; font.pixelSize: 10
                                    placeholderText: "New concept..."
                                    onAccepted: if (text.trim().length > 0 && !backend.discovering) backend.discoverAffect(text, discoverDescInput.text)
                                }

                                TextField {
                                    id: discoverDescInput
                                    Layout.fillWidth: true
                                    Layout.preferredHeight: 26
                                    topPadding: 3; bottomPadding: 3
                                    enabled: !backend.discovering
                                    font.family: "monospace"; font.pixelSize: 10
                                    placeholderText: "Behavioral cue (optional)"
                                    onAccepted: if (discoverLabelInput.text.trim().length > 0 && !backend.discovering) backend.discoverAffect(discoverLabelInput.text, text)
                                }

                                Rectangle {
                                    Layout.preferredHeight: 26
                                    Layout.preferredWidth: 102
                                    radius: Math.min(4, theme.radius)
                                    color: backend.discovering ? "#2a1619"
                                         : (discoverLabelInput.text.trim().length > 0 ? theme.accent : "#181e29")
                                    border.width: 1
                                    border.color: backend.discovering ? "#b91c1c"
                                                : (discoverLabelInput.text.trim().length > 0 ? theme.accent : borderCol)
                                    Text {
                                        anchors.centerIn: parent
                                        font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                        color: backend.discovering ? "#fca5a5"
                                             : (discoverLabelInput.text.trim().length > 0 ? theme.accentForeground : textMuted)
                                        text: backend.discovering ? "ABORT" : "+ DISCOVER"
                                    }
                                    MouseArea {
                                        anchors.fill: parent
                                        cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            if (backend.discovering) backend.cancelDiscover();
                                            else if (discoverLabelInput.text.trim().length > 0) backend.discoverAffect(discoverLabelInput.text, discoverDescInput.text);
                                        }
                                    }
                                }

                                Rectangle { Layout.preferredWidth: 1; Layout.preferredHeight: 20; color: borderCol }

                                TextField {
                                    id: affectFilterInput
                                    Layout.preferredWidth: 132
                                    Layout.preferredHeight: 26
                                    topPadding: 3; bottomPadding: 3
                                    font.family: "monospace"; font.pixelSize: 10
                                    placeholderText: "Filter list..."
                                    onTextChanged: win.affectFilter = text
                                }
                            }

                            RowLayout {
                                visible: backend.discoverStatus.length > 0
                                Layout.fillWidth: true
                                spacing: 6
                                Rectangle {
                                    width: 6; height: 6; radius: 3
                                    color: backend.discovering ? theme.accent : (backend.discoverError ? "#ef4444" : "#34d399")
                                }
                                Text {
                                    Layout.fillWidth: true
                                    text: backend.discoverStatus
                                    font.family: "monospace"; font.pixelSize: 9
                                    color: backend.discoverError ? "#fca5a5" : (backend.discovering ? textPrimary : "#6ee7b7")
                                    elide: Text.ElideRight
                                }
                                Text {
                                    visible: !backend.discovering
                                    text: "×"
                                    font.family: "monospace"; font.pixelSize: 11; color: textMuted
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.clearDiscoverStatus() }
                                }
                            }
                        }
                    }

                    // Affect Sliders List
                    ListView {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        clip: true
                        spacing: 7
                        model: {
                            var _dep1 = backend.affects;
                            var _dep2 = win.affectFilter;
                            return win.filteredAffects();
                        }
                        delegate: Rectangle {
                            width: ListView.view.width
                            height: 76
                            radius: r
                            color: win.selectedAffectSlug === modelData.slug ? "#151c27" : cellBg
                            border.width: 1
                            border.color: Math.abs(modelData.strength) >= 0.02 ? theme.accent
                                        : (win.selectedAffectSlug === modelData.slug ? "#334155" : borderCol)

                            MouseArea {
                                anchors.fill: parent
                                onClicked: win.selectedAffectSlug = modelData.slug
                            }

                            ColumnLayout {
                                anchors.fill: parent
                                anchors.margins: 8
                                spacing: 4
                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 8
                                    Text {
                                        text: modelData.label
                                        font.family: "monospace"; font.pixelSize: 12; font.bold: true; color: textPrimary
                                    }
                                    Text {
                                        text: "LOPO " + modelData.peakLopo.toFixed(0) + "%  ·  " + modelData.topNeuron
                                        font.family: "monospace"; font.pixelSize: 10; color: textMuted
                                        elide: Text.ElideRight; Layout.fillWidth: true
                                    }
                                    Text {
                                        text: (modelData.strength > 0 ? "+" : "") + modelData.strength.toFixed(2)
                                        font.family: "monospace"; font.pixelSize: 12; font.bold: true
                                        color: modelData.strength > 0.02 ? "#34d399" : (modelData.strength < -0.02 ? "#fbbf24" : textMuted)
                                    }
                                    Rectangle {
                                        readonly property bool armed: win.confirmDeleteSlug === modelData.slug
                                        Layout.preferredHeight: 18
                                        Layout.preferredWidth: armed ? 42 : 20
                                        radius: Math.min(3, theme.radius)
                                        color: armed ? "#450a0a" : "transparent"
                                        border.width: 1
                                        border.color: armed ? "#dc2626" : "#252f3f"
                                        Text {
                                            anchors.centerIn: parent
                                            text: parent.armed ? "DEL?" : "×"
                                            font.family: "monospace"
                                            font.pixelSize: parent.armed ? 9 : 11
                                            font.bold: parent.armed
                                            color: parent.armed ? "#fca5a5" : textMuted
                                        }
                                        MouseArea {
                                            anchors.fill: parent
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: {
                                                if (win.confirmDeleteSlug === modelData.slug) {
                                                    deleteConfirmTimer.stop();
                                                    win.confirmDeleteSlug = "";
                                                    backend.deleteAffect(modelData.slug);
                                                } else {
                                                    win.confirmDeleteSlug = modelData.slug;
                                                    deleteConfirmTimer.restart();
                                                }
                                            }
                                        }
                                    }
                                }
                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 8
                                    Text {
                                        text: "− " + modelData.opposite.split('/')[0].trim()
                                        font.family: "monospace"; font.pixelSize: 9; color: "#d97706"
                                        Layout.preferredWidth: 100; elide: Text.ElideRight
                                    }
                                    Slider {
                                        Layout.fillWidth: true
                                        from: -1.5; to: 1.5; stepSize: 0.05
                                        value: modelData.strength
                                        onMoved: {
                                            win.selectedAffectSlug = modelData.slug;
                                            backend.setAffectStrength(modelData.slug, value);
                                        }
                                    }
                                    Text {
                                        text: "+ " + modelData.label.split('/')[0].trim()
                                        font.family: "monospace"; font.pixelSize: 9; color: "#10b981"
                                        Layout.preferredWidth: 96; horizontalAlignment: Text.AlignRight; elide: Text.ElideRight
                                    }
                                }
                            }
                        }
                    }

                    // Compact Live 3-Way Probe
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 158
                        radius: r
                        color: panelBg
                        border.width: 1
                        border.color: borderCol
                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 8
                            spacing: 6
                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 6
                                TextField {
                                    id: promptInput
                                    Layout.fillWidth: true
                                    font.family: "monospace"; font.pixelSize: 10
                                    placeholderText: "Quick live -1 / 0 / +1 probe prompt..."
                                    text: "Your tea spilled right before a video call. Two sentences."
                                }
                                Rectangle {
                                    height: 28; width: 132; radius: Math.min(4, theme.radius)
                                    color: backend.healthy && !backend.probing ? theme.accent : "#1c2330"
                                    Text {
                                        anchors.centerIn: parent
                                        font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                        color: backend.healthy && !backend.probing ? theme.accentForeground : textMuted
                                        text: backend.probing ? "PROBING..." : ("PROBE " + (win.selectedAffectSlug || "affect").toUpperCase())
                                    }
                                    MouseArea {
                                        anchors.fill: parent
                                        cursorShape: Qt.PointingHandCursor
                                        onClicked: if (backend.healthy && !backend.probing) backend.runProbe(win.selectedAffectSlug, promptInput.text)
                                    }
                                }
                            }
                            RowLayout {
                                Layout.fillWidth: true
                                Layout.fillHeight: true
                                spacing: 6
                                Repeater {
                                    model: [
                                        { t: "−1.0", body: backend.probeLess, col: "#fbbf24" },
                                        { t: "0.0 NEUTRAL", body: backend.probeNeutral, col: "#94a3b8" },
                                        { t: "+1.0", body: backend.probeMore, col: "#34d399" }
                                    ]
                                    delegate: Rectangle {
                                        Layout.fillWidth: true
                                        Layout.fillHeight: true
                                        radius: Math.min(4, theme.radius)
                                        color: cellBg; border.width: 1; border.color: borderCol
                                        ColumnLayout {
                                            anchors.fill: parent; anchors.margins: 6; spacing: 3
                                            Text { text: modelData.t; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: modelData.col }
                                            Text {
                                                Layout.fillWidth: true; Layout.fillHeight: true
                                                text: modelData.body.length > 0 ? modelData.body : "—"
                                                font.family: "monospace"; font.pixelSize: 9; color: textPrimary
                                                wrapMode: Text.WordWrap; elide: Text.ElideRight
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Tab 2: Raw Engine Stdout/Stderr Logs
                ColumnLayout {
                    visible: win.activeTab === 2
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.margins: 10
                    spacing: 6
                    RowLayout {
                        Layout.fillWidth: true
                        Text { text: "INGINE-SERVE STDOUT / STDERR"; font.family: "monospace"; font.pixelSize: 10; color: textMuted }
                        Item { Layout.fillWidth: true }
                        Rectangle {
                            height: 22; width: 56; radius: Math.min(4, theme.radius)
                            color: cellBg; border.width: 1; border.color: borderCol
                            Text { anchors.centerIn: parent; text: "CLEAR"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.clearLogs() }
                        }
                    }
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        radius: r
                        color: "#080b0f"
                        border.width: 1
                        border.color: borderCol
                        ScrollView {
                            anchors.fill: parent
                            anchors.margins: 8
                            TextArea {
                                readOnly: true
                                selectByMouse: true
                                text: backend.logsText.length > 0 ? backend.logsText : "(engine offline — press Space to launch ingine-serve)"
                                font.family: "monospace"
                                font.pixelSize: 10
                                color: "#a5b4c8"
                                background: null
                                wrapMode: TextArea.WrapAnywhere
                            }
                        }
                    }
                }
            }
        }
    }

    // ── Keyboard Shortcuts Overlay (?) ─────────────────────────────────────────────────────────────
    Rectangle {
        visible: win.helpOpen
        anchors.fill: parent
        color: "#aa05070a"
        MouseArea { anchors.fill: parent; onClicked: win.helpOpen = false }
        Rectangle {
            anchors.centerIn: parent
            width: 360; height: 260; radius: r
            color: "#11161f"; border.width: 1; border.color: theme.accent
            ColumnLayout {
                anchors.fill: parent; anchors.margins: 16; spacing: 8
                Text { text: "KEYBOARD SHORTCUTS"; font.family: "monospace"; font.pixelSize: 12; font.bold: true; color: theme.accent }
                Repeater {
                    model: [
                        ["Space", "Launch / Stop ingine-serve"],
                        ["R", "Restart engine with current config"],
                        ["1 / 2 / 3", "Telemetry Scope / Affect / Logs"],
                        ["0", "Reset all Affect sliders to 0.00"],
                        ["C", "Copy CLI command to clipboard"],
                        ["?", "Toggle this overlay"],
                        ["Q", "Quit (stops managed engine)"]
                    ]
                    delegate: RowLayout {
                        Layout.fillWidth: true
                        Text { text: modelData[0]; font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: textPrimary; Layout.preferredWidth: 88 }
                        Text { text: modelData[1]; font.family: "monospace"; font.pixelSize: 11; color: textMuted; Layout.fillWidth: true }
                    }
                }
            }
        }
    }
}
