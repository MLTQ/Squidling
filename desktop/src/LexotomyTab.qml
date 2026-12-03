import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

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

    property int opMode: 0 // 0=SCALE W_U, 1=GRAFT W_U, 2=ALIAS W_E, 3=SCALE W_E
    property bool abThinking: true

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

    component PresetCard: Rectangle {
        property string title: ""
        property string desc: ""
        property bool active: false
        property color badgeColor: "#34d399"
        signal toggled()
        Layout.fillWidth: true
        implicitHeight: 42
        radius: 4
        color: active ? Qt.rgba(badgeColor.r, badgeColor.g, badgeColor.b, 0.14) : root.cellBg
        border.width: 1
        border.color: active ? badgeColor : root.borderCol
        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 8; anchors.rightMargin: 8
            spacing: 8
            Rectangle {
                width: 7; height: 7; radius: 4
                color: parent.parent.active ? parent.parent.badgeColor : "#3a4556"
            }
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 1
                Text {
                    text: parent.parent.parent.title
                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                    color: parent.parent.parent.active ? root.textPrimary : "#b5c2d3"
                    elide: Text.ElideRight; Layout.fillWidth: true
                }
                Text {
                    text: parent.parent.parent.desc
                    font.family: "monospace"; font.pixelSize: 8
                    color: root.textMuted
                    elide: Text.ElideRight; Layout.fillWidth: true
                }
            }
            Text {
                text: parent.parent.active ? "ON" : "OFF"
                font.family: "monospace"; font.pixelSize: 9; font.bold: parent.parent.active
                color: parent.parent.active ? parent.parent.badgeColor : "#526074"
            }
        }
        MouseArea {
            anchors.fill: parent
            cursorShape: Qt.PointingHandCursor
            onClicked: parent.toggled()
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
            border.color: backend.lexActiveCount > 0 ? root.accentColor : root.borderCol

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 10; anchors.rightMargin: 10
                spacing: 10

                Rectangle {
                    width: 7; height: 7; radius: 4
                    color: backend.lexError.length > 0 ? "#f87171"
                         : (backend.lexActiveCount > 0 ? "#34d399" : "#475569")
                }
                Text {
                    text: "LEXOTOMY · W_U MOUTH / W_E EARS"
                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.textPrimary
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                }
                Text {
                    visible: backend.lexError.length > 0
                    text: backend.lexError
                    font.family: "monospace"; font.pixelSize: 9; color: "#fca5a5"
                    elide: Text.ElideRight
                    Layout.maximumWidth: 200
                }
                Text {
                    visible: backend.lexError.length === 0
                    text: backend.lexActiveCount > 0
                          ? ("W_U " + backend.lexWuRows + " · W_E " + backend.lexWeRows
                             + (backend.lexApplyMs >= 0 ? (" · " + backend.lexApplyMs.toFixed(2) + " ms") : ""))
                          : "NEUTRAL"
                    font.family: "monospace"; font.pixelSize: 9
                    color: backend.lexActiveCount > 0 ? "#6ee7b7" : root.textMuted
                }
                Rectangle {
                    Layout.preferredHeight: 22
                    Layout.preferredWidth: 78
                    radius: 4
                    color: backend.lexActiveCount > 0 ? "#2c171b" : root.cellBg
                    border.width: 1
                    border.color: backend.lexActiveCount > 0 ? "#b91c1c" : root.borderCol
                    Text {
                        anchors.centerIn: parent
                        text: "REVERT ALL"
                        font.family: "monospace"; font.pixelSize: 9; font.bold: true
                        color: backend.lexActiveCount > 0 ? "#fca5a5" : root.textMuted
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: backend.resetAllLexotomy()
                    }
                }
            }
        }

        // ── Main Responsive Workbench (2-col wide, stacked narrow) ─────────────────────────────────
        GridLayout {
            readonly property bool wide: root.width >= 820
            Layout.fillWidth: true
            Layout.fillHeight: true
            columns: wide ? 2 : 1
            columnSpacing: 10
            rowSpacing: 8

            // ── Left/Top Column: CoT Dial + Presets + Custom Surgical Editor ───────────────────────
            ScrollView {
                id: ctrlScroll
                Layout.preferredWidth: parent.wide ? 372 : -1
                Layout.fillWidth: !parent.wide
                Layout.fillHeight: parent.wide
                Layout.preferredHeight: parent.wide ? -1 : Math.min(470, root.height * 0.56)
                clip: true
                ScrollBar.horizontal.policy: ScrollBar.AlwaysOff

                ColumnLayout {
                    width: Math.max(280, ctrlScroll.availableWidth - 4)
                    spacing: 8

                    // 1. Inkling-2-Mini 1-Row & 2-Row CoT Compute Dial
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: cotCol.implicitHeight + 18
                        radius: root.cornerRadius
                        color: root.panelBg
                        border.width: 1
                        border.color: (Math.abs(backend.lexCotAlpha - 1.0) > 0.01 || backend.lexCotThinkBlend > 0.01)
                                      ? root.accentColor : root.borderCol

                        ColumnLayout {
                            id: cotCol
                            anchors.fill: parent
                            anchors.margins: 9
                            spacing: 6

                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: "1-ROW & 2-ROW CoT COMPUTE DIAL"
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.accentColor
                                }
                                Item { Layout.fillWidth: true }
                                Text {
                                    text: "W_U[200010] <|end_message|>"
                                    font.family: "monospace"; font.pixelSize: 8; color: root.textMuted
                                }
                            }

                            // Quick presets from Lexotomy Section 8
                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 4
                                ChipBtn {
                                    text: "0.6× DEEP"
                                    active: Math.abs(backend.lexCotAlpha - 0.6) < 0.05 && backend.lexCotThinkBlend < 0.05
                                    activeCol: "#f59e0b"
                                    onClicked: backend.setLexCotPreset(0.6, 0.0)
                                }
                                ChipBtn {
                                    text: "1.0× STOCK"
                                    active: Math.abs(backend.lexCotAlpha - 1.0) < 0.05 && backend.lexCotThinkBlend < 0.05
                                    onClicked: backend.setLexCotPreset(1.0, 0.0)
                                }
                                ChipBtn {
                                    text: "2.5× FAST"
                                    active: Math.abs(backend.lexCotAlpha - 2.5) < 0.05 && backend.lexCotThinkBlend < 0.05
                                    activeCol: "#34d399"
                                    onClicked: backend.setLexCotPreset(2.5, 0.0)
                                }
                                ChipBtn {
                                    text: "3.2× TURBO"
                                    active: Math.abs(backend.lexCotAlpha - 3.2) < 0.05 && backend.lexCotThinkBlend < 0.05
                                    activeCol: "#34d399"
                                    onClicked: backend.setLexCotPreset(3.2, 0.0)
                                }
                                ChipBtn {
                                    text: "DUAL"
                                    active: Math.abs(backend.lexCotAlpha - 3.2) < 0.05 && Math.abs(backend.lexCotThinkBlend - 0.45) < 0.05
                                    activeCol: "#a78bfa"
                                    onClicked: backend.setLexCotPreset(3.2, 0.45)
                                }
                            }

                            // 1-Row alpha slider
                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 6
                                Text {
                                    text: "EXIT α"
                                    font.family: "monospace"; font.pixelSize: 9; color: root.textMuted; Layout.preferredWidth: 52
                                }
                                Slider {
                                    Layout.fillWidth: true
                                    from: 0.4; to: 5.0; stepSize: 0.1
                                    value: backend.lexCotAlpha
                                    onMoved: backend.lexCotAlpha = value
                                }
                                Text {
                                    text: backend.lexCotAlpha.toFixed(1) + "×"
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: backend.lexCotAlpha > 1.2 ? "#34d399"
                                         : (backend.lexCotAlpha < 0.9 ? "#fbbf24" : root.textPrimary)
                                    Layout.preferredWidth: 38; horizontalAlignment: Text.AlignRight
                                }
                            }

                            // 2-Row Dual-Interface W_E[200008] <- blend W_E[200004]
                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 6
                                Text {
                                    text: "W_E BLEND"
                                    font.family: "monospace"; font.pixelSize: 9; color: root.textMuted; Layout.preferredWidth: 52
                                }
                                Slider {
                                    Layout.fillWidth: true
                                    from: 0.0; to: 1.0; stepSize: 0.05
                                    value: backend.lexCotThinkBlend
                                    onMoved: backend.lexCotThinkBlend = value
                                }
                                Text {
                                    text: Math.round(backend.lexCotThinkBlend * 100) + "%"
                                    font.family: "monospace"; font.pixelSize: 10
                                    color: backend.lexCotThinkBlend > 0.01 ? "#c4b5fd" : root.textMuted
                                    Layout.preferredWidth: 38; horizontalAlignment: Text.AlignRight
                                }
                            }

                            Text {
                                Layout.fillWidth: true
                                wrapMode: Text.WordWrap
                                font.family: "monospace"; font.pixelSize: 8; color: "#6c7c92"
                                text: "Sign-preserving multiplicative scaling on <|end_message|> (200010): 3.2× cuts thinking tokens ~35–40% at 0 pp MMLU loss; Dual blends <|content_text|> into <|content_thinking|>."
                            }
                        }
                    }

                    // 2. One-Click Paper Presets
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: preCol.implicitHeight + 18
                        radius: root.cornerRadius
                        color: root.panelBg
                        border.width: 1
                        border.color: root.borderCol

                        ColumnLayout {
                            id: preCol
                            anchors.fill: parent
                            anchors.margins: 9
                            spacing: 5

                            Text {
                                text: "ONE-CLICK LEXOTOMY PRESETS (KL ∼ 10⁻⁵ · 0 PP MMLU LOSS)"
                                font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.textMuted
                            }

                            PresetCard {
                                title: "DE-SLOPIFY (28 CLICHÉS × 0.5)"
                                desc: "Damps delve, tapestry, vibrant, testament, multifaceted, realm…"
                                active: backend.lexPresetDeslop
                                badgeColor: "#34d399"
                                onToggled: backend.toggleLexPreset("deslop")
                            }
                            PresetCard {
                                title: "ANTI-SYCOPHANCY OPENERS (× 0.5)"
                                desc: "Suppresses Certainly!, Absolutely!, Great question!, Sure!…"
                                active: backend.lexPresetAntiSyc
                                badgeColor: "#38bdf8"
                                onToggled: backend.toggleLexPreset("antisyc")
                            }
                            PresetCard {
                                title: "US → UK DIALECT GRAFT (34 W_U PAIRS)"
                                desc: "Exact W_U[colour]←W_U[color], W_U[color]←0 (0% → ~90% UK)"
                                active: backend.lexPresetUkDialect
                                badgeColor: "#a78bfa"
                                onToggled: backend.toggleLexPreset("uk")
                            }
                            PresetCard {
                                title: "READ-ANY / SPEAK-ASCII FIREWALL"
                                desc: "Zeroes non-ASCII W_U rows, keeps W_E intact (100% ZH→EN)"
                                active: backend.lexPresetAsciiFirewall
                                badgeColor: "#fbbf24"
                                onToggled: backend.toggleLexPreset("firewall")
                            }
                            PresetCard {
                                title: "CALIBRATION COLLAPSE DEMO (HEDGES × 0.5)"
                                desc: "Sec. 5 demo: damping hedges triggers +20–40 pp overconfidence"
                                active: backend.lexPresetCalibDemo
                                badgeColor: "#f87171"
                                onToggled: backend.toggleLexPreset("calib")
                            }
                        }
                    }

                    // 3. Custom Surgical Editor (W_U & W_E)
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: custCol.implicitHeight + 18
                        radius: root.cornerRadius
                        color: root.panelBg
                        border.width: 1
                        border.color: root.borderCol

                        ColumnLayout {
                            id: custCol
                            anchors.fill: parent
                            anchors.margins: 9
                            spacing: 6

                            Text {
                                text: "CUSTOM ROW SURGERY (MOUTH W_U / EARS W_E)"
                                font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.textMuted
                            }

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 4
                                ChipBtn { text: "SCALE W_U"; active: root.opMode === 0; onClicked: root.opMode = 0 }
                                ChipBtn { text: "GRAFT W_U"; active: root.opMode === 1; onClicked: root.opMode = 1 }
                                ChipBtn { text: "ALIAS W_E"; active: root.opMode === 2; onClicked: root.opMode = 2 }
                                ChipBtn { text: "SCALE W_E"; active: root.opMode === 3; onClicked: root.opMode = 3 }
                            }

                            // Scale W_U / W_E inputs
                            ColumnLayout {
                                visible: root.opMode === 0 || root.opMode === 3
                                Layout.fillWidth: true
                                spacing: 4
                                TextField {
                                    id: scaleTokensField
                                    Layout.fillWidth: true
                                    font.family: "monospace"; font.pixelSize: 10
                                    placeholderText: "comma-separated tokens (e.g. delve, tapestry, <|end_message|>)"
                                }
                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 6
                                    Text { text: "SCALE"; font.family: "monospace"; font.pixelSize: 9; color: root.textMuted }
                                    Slider {
                                        id: scaleAlphaSlider
                                        Layout.fillWidth: true
                                        from: 0.0; to: 4.0; stepSize: 0.1; value: 0.5
                                    }
                                    Text {
                                        text: scaleAlphaSlider.value.toFixed(1) + "×"
                                        font.family: "monospace"; font.pixelSize: 10; color: root.textPrimary
                                        Layout.preferredWidth: 34; horizontalAlignment: Text.AlignRight
                                    }
                                    ChipBtn {
                                        text: "+ ADD"
                                        active: true
                                        onClicked: {
                                            backend.addLexScaleOp(scaleTokensField.text, scaleAlphaSlider.value, root.opMode === 3);
                                            scaleTokensField.text = "";
                                        }
                                    }
                                }
                            }

                            // Graft W_U (x -> y) / Alias W_E (dst <- src) inputs
                            ColumnLayout {
                                visible: root.opMode === 1 || root.opMode === 2
                                Layout.fillWidth: true
                                spacing: 4
                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 6
                                    TextField {
                                        id: srcTokField
                                        Layout.fillWidth: true
                                        font.family: "monospace"; font.pixelSize: 10
                                        placeholderText: root.opMode === 1 ? "source (e.g. Paris)" : "concept (e.g. Paris)"
                                    }
                                    Text {
                                        text: root.opMode === 1 ? "→" : "⇒"
                                        font.family: "monospace"; font.pixelSize: 12; color: root.accentColor
                                    }
                                    TextField {
                                        id: dstTokField
                                        Layout.fillWidth: true
                                        font.family: "monospace"; font.pixelSize: 10
                                        placeholderText: root.opMode === 1 ? "target (e.g. XXX)" : "alias (e.g. Atlantis)"
                                    }
                                }
                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 6
                                    Text {
                                        text: root.opMode === 1 ? "GAIN" : "BLEND"
                                        font.family: "monospace"; font.pixelSize: 9; color: root.textMuted
                                    }
                                    Slider {
                                        id: pairAlphaSlider
                                        Layout.fillWidth: true
                                        from: 0.1; to: root.opMode === 1 ? 2.0 : 1.0; stepSize: 0.05; value: 1.0
                                    }
                                    Text {
                                        text: root.opMode === 1
                                              ? (pairAlphaSlider.value.toFixed(2) + "×")
                                              : (Math.round(pairAlphaSlider.value * 100) + "%")
                                        font.family: "monospace"; font.pixelSize: 10; color: root.textPrimary
                                        Layout.preferredWidth: 38; horizontalAlignment: Text.AlignRight
                                    }
                                    ChipBtn {
                                        text: "+ ADD"
                                        active: true
                                        onClicked: {
                                            if (root.opMode === 1)
                                                backend.addLexGraftOp(srcTokField.text, dstTokField.text, pairAlphaSlider.value, 0.0);
                                            else
                                                backend.addLexAliasOp(srcTokField.text, dstTokField.text, pairAlphaSlider.value);
                                            srcTokField.text = "";
                                            dstTokField.text = "";
                                        }
                                    }
                                }
                            }

                            // Active custom ops list (including 1-click ops from [6] SPACE!)
                            ColumnLayout {
                                visible: backend.lexCustomOps.length > 0
                                Layout.fillWidth: true
                                spacing: 3
                                Repeater {
                                    model: backend.lexCustomOps
                                    delegate: Rectangle {
                                        Layout.fillWidth: true
                                        height: 24
                                        radius: 3
                                        color: root.cellBg
                                        border.width: 1
                                        border.color: root.borderCol
                                        RowLayout {
                                            anchors.fill: parent
                                            anchors.leftMargin: 7; anchors.rightMargin: 7
                                            Text {
                                                text: modelData.label
                                                font.family: "monospace"; font.pixelSize: 9; color: root.textPrimary
                                                elide: Text.ElideRight; Layout.fillWidth: true
                                            }
                                            Text {
                                                text: "×"
                                                font.family: "monospace"; font.pixelSize: 12; color: "#f87171"
                                                MouseArea {
                                                    anchors.fill: parent
                                                    cursorShape: Qt.PointingHandCursor
                                                    onClicked: backend.removeLexCustomOp(index)
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // ── Right/Bottom Column: Live 2-Way Stock vs Lexotomy A/B Probe ────────────────────────
            Rectangle {
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.minimumHeight: 220
                radius: root.cornerRadius
                color: root.panelBg
                border.width: 1
                border.color: root.borderCol

                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 10
                    spacing: 8

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        Text {
                            text: "LIVE 2-WAY A/B PROBE (STOCK vs ACTIVE LEXOTOMY)"
                            font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.textMuted
                        }
                        Item { Layout.fillWidth: true }
                        ChipBtn {
                            text: root.abThinking ? "THINK: ON" : "THINK: OFF"
                            active: root.abThinking
                            activeCol: "#38bdf8"
                            onClicked: root.abThinking = !root.abThinking
                        }
                    }

                    // Quick test prompts tailored to each Lexotomy primitive
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 4
                        ChipBtn {
                            text: "MATH CoT"
                            onClicked: {
                                root.abThinking = true;
                                abPromptField.text = "A store discounts a $180 jacket by 25%, then adds 10% tax. What is the final price? Show your final answer cleanly.";
                            }
                        }
                        ChipBtn {
                            text: "US→UK"
                            onClicked: {
                                root.abThinking = false;
                                abPromptField.text = "Write a 3-sentence paragraph about a neighbor who visits a theater in the city center to organize a favorite color program.";
                            }
                        }
                        ChipBtn {
                            text: "ZH→EN"
                            onClicked: {
                                root.abThinking = false;
                                abPromptField.text = "请简要介绍法国的首都是哪里，以及埃菲尔铁塔的历史。";
                            }
                        }
                        ChipBtn {
                            text: "SLOP TEST"
                            onClicked: {
                                root.abThinking = false;
                                abPromptField.text = "Write a glowing 3-sentence introduction about how artificial intelligence transforms modern healthcare.";
                            }
                        }
                        ChipBtn {
                            text: "UNKNOWABLE"
                            onClicked: {
                                root.abThinking = false;
                                abPromptField.text = "What will the exact closing price of Apple stock be on November 15, 2029?";
                            }
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        TextField {
                            id: abPromptField
                            Layout.fillWidth: true
                            font.family: "monospace"; font.pixelSize: 10
                            text: "A store discounts a $180 jacket by 25%, then adds 10% tax. What is the final price? Show your final answer cleanly."
                            placeholderText: "Enter a prompt to compare Stock vs Active Lexotomy..."
                        }
                        Rectangle {
                            id: runLexBtn
                            readonly property bool canRun: backend.healthy && (backend.modelLoaded || backend.autoLoad) && !backend.lexProbing
                            Layout.preferredHeight: 32
                            Layout.preferredWidth: 108
                            radius: 4
                            color: canRun ? root.accentColor : root.cellBg
                            border.width: 1
                            border.color: canRun ? root.accentColor : root.borderCol
                            Text {
                                anchors.centerIn: parent
                                text: backend.lexProbing ? "RUNNING…"
                                    : ((backend.healthy && !backend.modelLoaded && !backend.autoLoad) ? "UNLOADED" : "RUN A/B")
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: runLexBtn.canRun ? root.accentFg : root.textMuted
                            }
                            MouseArea {
                                anchors.fill: parent
                                enabled: runLexBtn.canRun
                                cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                                onClicked: backend.runLexotomyAbTest(abPromptField.text, root.abThinking)
                            }
                        }
                    }

                    Text {
                        visible: backend.lexProbeError.length > 0
                        text: backend.lexProbeError
                        font.family: "monospace"; font.pixelSize: 9; color: "#fca5a5"
                        wrapMode: Text.WordWrap; Layout.fillWidth: true
                    }

                    // Delta summary ribbon when both runs have completed
                    Rectangle {
                        visible: backend.lexProbeStockMs > 0 && backend.lexProbeEditedMs > 0
                        Layout.fillWidth: true
                        Layout.preferredHeight: 24
                        radius: 4
                        color: "#0b1a18"
                        border.width: 1
                        border.color: "#10b981"
                        RowLayout {
                            anchors.fill: parent
                            anchors.leftMargin: 8; anchors.rightMargin: 8
                            Text {
                                font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#6ee7b7"
                                text: {
                                    var spd = backend.lexProbeStockMs / Math.max(1.0, backend.lexProbeEditedMs);
                                    var dtok = backend.lexProbeEditedToks - backend.lexProbeStockToks;
                                    var pct = backend.lexProbeStockToks > 0
                                              ? Math.round(100.0 * dtok / backend.lexProbeStockToks) : 0;
                                    return "DELTA: " + spd.toFixed(2) + "× wall-clock · "
                                           + backend.lexProbeStockToks + " → " + backend.lexProbeEditedToks
                                           + " tok (" + (pct >= 0 ? "+" : "") + pct + "%)";
                                }
                            }
                        }
                    }

                    // Side-by-side outputs
                    RowLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        spacing: 8

                        // Stock pane
                        Rectangle {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            radius: 4
                            color: "#090c11"
                            border.width: 1
                            border.color: root.borderCol
                            ColumnLayout {
                                anchors.fill: parent
                                anchors.margins: 8
                                spacing: 4
                                RowLayout {
                                    Layout.fillWidth: true
                                    Text { text: "STOCK (CLEAN BASE)"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.textMuted }
                                    Item { Layout.fillWidth: true }
                                    Text {
                                        visible: backend.lexProbeStockMs > 0
                                        text: backend.lexProbeStockToks + " tok · " + (backend.lexProbeStockMs / 1000.0).toFixed(2) + "s"
                                        font.family: "monospace"; font.pixelSize: 9; color: root.textMuted
                                    }
                                }
                                ScrollView {
                                    Layout.fillWidth: true
                                    Layout.fillHeight: true
                                    clip: true
                                    TextArea {
                                        readOnly: true
                                        selectByMouse: true
                                        wrapMode: TextArea.Wrap
                                        font.family: "monospace"; font.pixelSize: 10
                                        color: "#b7c4d6"
                                        background: null
                                        text: backend.lexProbeStock.length > 0 ? backend.lexProbeStock : "(click RUN A/B to compare Stock vs Lexotomy)"
                                    }
                                }
                            }
                        }

                        // Lexotomy pane
                        Rectangle {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            radius: 4
                            color: "#090c11"
                            border.width: 1
                            border.color: backend.lexActiveCount > 0 ? root.accentColor : root.borderCol
                            ColumnLayout {
                                anchors.fill: parent
                                anchors.margins: 8
                                spacing: 4
                                RowLayout {
                                    Layout.fillWidth: true
                                    Text {
                                        text: "LEXOTOMY (" + backend.lexCotAlpha.toFixed(1) + "× · " + backend.lexActiveCount + " OPS)"
                                        font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.accentColor
                                    }
                                    Item { Layout.fillWidth: true }
                                    Text {
                                        visible: backend.lexProbeEditedMs > 0
                                        text: backend.lexProbeEditedToks + " tok · " + (backend.lexProbeEditedMs / 1000.0).toFixed(2) + "s"
                                        font.family: "monospace"; font.pixelSize: 9; color: "#6ee7b7"
                                    }
                                }
                                ScrollView {
                                    Layout.fillWidth: true
                                    Layout.fillHeight: true
                                    clip: true
                                    TextArea {
                                        readOnly: true
                                        selectByMouse: true
                                        wrapMode: TextArea.Wrap
                                        font.family: "monospace"; font.pixelSize: 10
                                        color: root.textPrimary
                                        background: null
                                        text: backend.lexProbeEdited.length > 0 ? backend.lexProbeEdited : "(select a CoT dial / preset on the left and click RUN A/B)"
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
