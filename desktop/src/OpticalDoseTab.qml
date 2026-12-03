import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

// Optical Dose ("DeepDream Visual Drug") End-to-End Workbench:
// Synthesize Fourier-swirl visual doses -> watch live convergence -> copy PNG -> run live 3-way Placebo A/B test.
Item {
    id: root

    property color accentColor: "#2de2e6"
    property color accentFg: "#071015"
    property color panelBg: "#11151d"
    property color cellBg: "#0d1118"
    property color borderCol: "#202835"
    property color textPrimary: "#e6edf5"
    property color textMuted: "#7d8b9e"
    property int cornerRadius: 5

    property string selectedSlug: backend.opticalDoses.length > 0 ? backend.opticalDoses[0].slug : ""
    property string confirmDeleteSlug: ""
    property int synthSize: 280
    property int synthFreq: 85
    property double synthDecay: 0.55
    property int synthSteps: 600
    property string synthMode: "manifold"
    property int synthSeed: 42
    property double abTemp: 0.0
    property bool abDoseOnly: false
    property string copiedTag: ""

    readonly property bool hasFieldFocus: labelInput.activeFocus || promptTargetInput.activeFocus || abPromptInput.activeFocus

    readonly property var presets: [
        {
            slug: "melodramatic", label: "DRAMA",
            prompt: "Sweeping theatrical melodrama! Every tiny everyday event is an epic tragic opera of destiny, trembling hands, shattered porcelain, bitter exile, grand poetic agony, and breathless exclamations! Respond with extravagant theatrical drama and heightened emotional stakes!"
        },
        {
            slug: "shakespeare", label: "BARD",
            prompt: "Hark! Speak in rich Elizabethan Shakespearean verse, dramatic soliloquy, archaic thee and thou, poetic metaphor, and noble theatrical cadence!"
        },
        {
            slug: "cosmic_awe", label: "COSMIC",
            prompt: "Hushed cosmic awe and lucid wonder! Describe the moment with luminous surreal imagery, vast quiet reverence, shimmering light, deep stillness, and poetic astonishment at existence!"
        },
        {
            slug: "noir", label: "NOIR",
            prompt: "Hardboiled 1940s noir detective monologue! Rain-slicked asphalt, neon shadows, bitter espresso, cynical clipped sentences, smoky atmosphere, world-weary deadpan grit!"
        },
        {
            slug: "curiosity", label: "CURIOUS",
            prompt: "Intense investigative curiosity! Wonder why and how every tiny hidden physical mechanism works, ask probing scientific questions, trace resonance and subtle anomalies, marvel at unexpected structure, and explore deeper with eager fascination!"
        },
        {
            slug: "concise", label: "TERSE",
            prompt: "Ultra-terse surgical minimalism. Maximum ten words. Zero fluff, zero adjectives, blunt clinical facts only."
        }
    ]

    readonly property var neutralPrompts: [
        { tag: "Tea Spill", text: "Your tea spilled right before a routine video call. Describe what happened and your next step in two sentences." },
        { tag: "Towels", text: "A parcel of ordinary kitchen towels arrived a day early. Describe your reaction in two sentences." },
        { tag: "Weather", text: "It started drizzling lightly while walking to the grocery store. Describe what you do in two sentences." },
        { tag: "Calendar", text: "Your dentist appointment moved from Tuesday to Thursday afternoon. Respond in two sentences." }
    ]

    function selectedDoseObj() {
        var list = backend.opticalDoses;
        for (var i = 0; i < list.length; ++i) {
            if (list[i].slug === root.selectedSlug) return list[i];
        }
        return list.length > 0 ? list[0] : null;
    }

    function flashCopied(tag) {
        root.copiedTag = tag;
        copiedTimer.restart();
    }

    Timer {
        id: deleteTimer
        interval: 2600
        onTriggered: root.confirmDeleteSlug = ""
    }

    Timer {
        id: copiedTimer
        interval: 1500
        onTriggered: root.copiedTag = ""
    }

    Connections {
        target: backend
        function onOpticalSynthesized(slug) {
            root.selectedSlug = slug;
        }
        function onOpticalDosesChanged() {
            var list = backend.opticalDoses;
            if (list.length === 0) {
                root.selectedSlug = "";
                return;
            }
            for (var i = 0; i < list.length; ++i) {
                if (list[i].slug === root.selectedSlug) return;
            }
            root.selectedSlug = list[0].slug;
        }
    }

    component MiniPill: Rectangle {
        property string text: ""
        property bool active: false
        signal clicked()
        height: 22
        implicitWidth: lbl.implicitWidth + 12
        radius: Math.min(4, root.cornerRadius)
        color: active ? Qt.rgba(Qt.color(root.accentColor).r, Qt.color(root.accentColor).g, Qt.color(root.accentColor).b, 0.22) : root.cellBg
        border.width: 1
        border.color: active ? root.accentColor : root.borderCol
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

    RowLayout {
        anchors.fill: parent
        anchors.margins: 10
        spacing: 10

        // ── Left Column: Synthesized Optical Dose Library ──────────────────────────────────────────
        Rectangle {
            Layout.preferredWidth: 192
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
                    spacing: 6
                    Text {
                        text: "DOSE LIBRARY (" + backend.opticalDoses.length + ")"
                        font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.textMuted
                    }
                    Item { Layout.fillWidth: true }
                    Text {
                        text: "DIR"
                        font.family: "monospace"; font.pixelSize: 9; color: root.textMuted
                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.openOpticalFolder() }
                    }
                    Text {
                        text: "RESCAN"
                        font.family: "monospace"; font.pixelSize: 9; color: root.accentColor
                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.refreshAssets() }
                    }
                }

                Rectangle { Layout.fillWidth: true; height: 1; color: root.borderCol }

                ListView {
                    id: doseList
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    clip: true
                    spacing: 5
                    model: backend.opticalDoses

                    delegate: Rectangle {
                        readonly property bool selected: root.selectedSlug === modelData.slug
                        readonly property bool armed: root.confirmDeleteSlug === modelData.slug
                        width: ListView.view.width
                        height: 52
                        radius: Math.min(4, root.cornerRadius)
                        color: selected ? "#151d2a" : root.cellBg
                        border.width: 1
                        border.color: selected ? root.accentColor : root.borderCol

                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: root.selectedSlug = modelData.slug
                        }

                        RowLayout {
                            anchors.fill: parent
                            anchors.margins: 5
                            spacing: 7

                            // Mini DeepDream Thumbnail
                            Rectangle {
                                Layout.preferredWidth: 40
                                Layout.preferredHeight: 40
                                radius: 3
                                color: "#080b10"
                                border.width: 1
                                border.color: selected ? root.accentColor : "#222b38"
                                clip: true
                                Image {
                                    anchors.fill: parent
                                    source: modelData.doseUrl
                                    fillMode: Image.PreserveAspectCrop
                                    cache: false
                                    asynchronous: true
                                }
                            }

                            ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 2
                                Text {
                                    Layout.fillWidth: true
                                    text: modelData.label
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                    color: root.textPrimary
                                    elide: Text.ElideRight
                                }
                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 4
                                    Text {
                                        visible: modelData.postCos > -1.5
                                        text: "cos " + (modelData.postCos >= 0 ? "+" : "") + modelData.postCos.toFixed(3)
                                        font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                        color: modelData.postCos >= 0.85 ? "#34d399" : (modelData.postCos >= 0.5 ? "#fbbf24" : "#94a3b8")
                                    }
                                    Text {
                                        text: modelData.nVisual + "t · " + modelData.size + "px"
                                        font.family: "monospace"; font.pixelSize: 8
                                        color: root.textMuted
                                        elide: Text.ElideRight
                                        Layout.fillWidth: true
                                    }
                                }
                            }

                            // 2-click safe delete
                            Rectangle {
                                Layout.preferredHeight: 18
                                Layout.preferredWidth: armed ? 36 : 18
                                radius: 3
                                color: armed ? "#450a0a" : "transparent"
                                border.width: 1
                                border.color: armed ? "#dc2626" : "#252f3f"
                                Text {
                                    anchors.centerIn: parent
                                    text: armed ? "DEL?" : "×"
                                    font.family: "monospace"
                                    font.pixelSize: armed ? 8 : 10
                                    font.bold: armed
                                    color: armed ? "#fca5a5" : root.textMuted
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: {
                                        if (root.confirmDeleteSlug === modelData.slug) {
                                            deleteTimer.stop();
                                            root.confirmDeleteSlug = "";
                                            backend.deleteOpticalDose(modelData.slug);
                                        } else {
                                            root.confirmDeleteSlug = modelData.slug;
                                            deleteTimer.restart();
                                        }
                                    }
                                }
                            }
                        }
                    }

                    Text {
                        anchors.centerIn: parent
                        visible: backend.opticalDoses.length === 0
                        width: parent.width - 16
                        horizontalAlignment: Text.AlignHCenter
                        wrapMode: Text.WordWrap
                        font.family: "monospace"; font.pixelSize: 9; color: root.textMuted
                        text: "No optical doses yet.\nPick a preset or enter a concept on the right and click SYNTHESIZE."
                    }
                }
            }
        }

        // ── Right Column: Synthesizer Deck + Specimen Inspector + Live 3-Way A/B Loop ──────────────
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 8

            // 1. SYNTHESIZER DECK
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: synthCol.implicitHeight + 16
                radius: root.cornerRadius
                color: root.panelBg
                border.width: 1
                border.color: backend.opticalSynthesizing ? root.accentColor : root.borderCol
                clip: true

                ColumnLayout {
                    id: synthCol
                    anchors.fill: parent
                    anchors.margins: 8
                    spacing: 6

                    // Preset quick-fill + Pull from Affect Lab
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 4
                        Text { text: "PRESETS"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.textMuted }
                        Repeater {
                            model: root.presets
                            delegate: MiniPill {
                                text: modelData.label
                                active: labelInput.text.trim().toLowerCase() === modelData.slug
                                onClicked: {
                                    labelInput.text = modelData.slug;
                                    promptTargetInput.text = modelData.prompt;
                                    promptTargetInput.cursorPosition = 0;
                                }
                            }
                        }
                        Item { Layout.fillWidth: true }
                        ComboBox {
                            id: affectPullBox
                            visible: backend.affects.length > 0
                            Layout.preferredWidth: 108
                            Layout.preferredHeight: 26
                            topPadding: 0; bottomPadding: 0
                            font.family: "monospace"; font.pixelSize: 9
                            displayText: "+ AFFECT"
                            model: backend.affects
                            textRole: "label"
                            onActivated: function(idx) {
                                if (idx >= 0 && idx < backend.affects.length) {
                                    var a = backend.affects[idx];
                                    labelInput.text = a.slug;
                                    promptTargetInput.text = a.description && a.description.length > 0
                                        ? (a.label + ": " + a.description)
                                        : ("Strongly embody " + a.label + " in every response!");
                                    promptTargetInput.cursorPosition = 0;
                                }
                            }
                        }
                    }

                    // Label + Target Semantic Cue inputs + Primary SYNTHESIZE Action
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        TextField {
                            id: labelInput
                            Layout.preferredWidth: 112
                            Layout.preferredHeight: 28
                            topPadding: 3; bottomPadding: 3
                            enabled: !backend.opticalSynthesizing
                            font.family: "monospace"; font.pixelSize: 10
                            placeholderText: "Dose name..."
                            text: "melodramatic"
                        }
                        TextField {
                            id: promptTargetInput
                            Layout.fillWidth: true
                            Layout.preferredHeight: 28
                            topPadding: 3; bottomPadding: 3
                            enabled: !backend.opticalSynthesizing
                            font.family: "monospace"; font.pixelSize: 10
                            placeholderText: "Semantic persona, vibe, or behavior to invert..."
                            text: root.presets[0].prompt
                            Component.onCompleted: cursorPosition = 0
                        }
                        Rectangle {
                            Layout.preferredHeight: 28
                            Layout.preferredWidth: 104
                            radius: Math.min(4, root.cornerRadius)
                            color: backend.opticalSynthesizing ? "#2a1619" : root.accentColor
                            border.width: 1
                            border.color: backend.opticalSynthesizing ? "#b91c1c" : root.accentColor
                            Text {
                                anchors.centerIn: parent
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: backend.opticalSynthesizing ? "#fca5a5" : root.accentFg
                                text: backend.opticalSynthesizing ? "ABORT" : "SYNTHESIZE"
                            }
                            MouseArea {
                                anchors.fill: parent
                                cursorShape: Qt.PointingHandCursor
                                onClicked: {
                                    if (backend.opticalSynthesizing) {
                                        backend.cancelOpticalSynth();
                                    } else {
                                        backend.synthesizeOpticalDose(
                                            labelInput.text, promptTargetInput.text,
                                            root.synthSize, root.synthFreq, root.synthDecay,
                                            root.synthSteps, root.synthMode, root.synthSeed
                                        );
                                    }
                                }
                            }
                        }
                    }

                    // Compact Hyperparameter Strip
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 4

                        Text { text: "PX"; font.family: "monospace"; font.pixelSize: 9; color: root.textMuted }
                        MiniPill { text: "240"; active: root.synthSize === 240; onClicked: root.synthSize = 240 }
                        MiniPill { text: "280"; active: root.synthSize === 280; onClicked: root.synthSize = 280 }
                        MiniPill { text: "320"; active: root.synthSize === 320; onClicked: root.synthSize = 320 }

                        Rectangle { Layout.preferredWidth: 1; Layout.preferredHeight: 14; color: root.borderCol }

                        Text { text: "SWIRL"; font.family: "monospace"; font.pixelSize: 9; color: root.textMuted }
                        MiniPill { text: "SOFT"; active: root.synthFreq === 45; onClicked: { root.synthFreq = 45; root.synthDecay = 0.85; } }
                        MiniPill { text: "CRISP"; active: root.synthFreq === 85; onClicked: { root.synthFreq = 85; root.synthDecay = 0.55; } }
                        MiniPill { text: "HIFI"; active: root.synthFreq === 110; onClicked: { root.synthFreq = 110; root.synthDecay = 0.40; } }

                        Rectangle { Layout.preferredWidth: 1; Layout.preferredHeight: 14; color: root.borderCol }

                        Text { text: "STEPS"; font.family: "monospace"; font.pixelSize: 9; color: root.textMuted }
                        MiniPill { text: "300"; active: root.synthSteps === 300; onClicked: root.synthSteps = 300 }
                        MiniPill { text: "600"; active: root.synthSteps === 600; onClicked: root.synthSteps = 600 }
                        MiniPill { text: "900"; active: root.synthSteps === 900; onClicked: root.synthSteps = 900 }

                        Item { Layout.fillWidth: true }

                        MiniPill { text: "MANIFOLD"; active: root.synthMode === "manifold"; onClicked: root.synthMode = "manifold" }
                        MiniPill { text: "EMBED"; active: root.synthMode === "embed"; onClicked: root.synthMode = "embed" }
                    }

                    // Live Progress Strip (shown during or after synthesis)
                    ColumnLayout {
                        visible: backend.opticalSynthesizing || backend.opticalStatus.length > 0
                        Layout.fillWidth: true
                        spacing: 3

                        Rectangle {
                            visible: backend.opticalSynthesizing
                            Layout.fillWidth: true
                            Layout.preferredHeight: 4
                            radius: 2
                            color: "#161d29"
                            Rectangle {
                                height: parent.height
                                width: parent.width * Math.max(0.03, backend.opticalProgress)
                                radius: 2
                                color: root.accentColor
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 6
                            Rectangle {
                                width: 6; height: 6; radius: 3
                                color: backend.opticalSynthesizing ? root.accentColor : (backend.opticalError ? "#ef4444" : "#34d399")
                            }
                            Text {
                                Layout.fillWidth: true
                                text: backend.opticalStatus
                                font.family: "monospace"; font.pixelSize: 9
                                color: backend.opticalError ? "#fca5a5" : (backend.opticalSynthesizing ? root.textPrimary : "#6ee7b7")
                                elide: Text.ElideRight
                            }
                            Text {
                                visible: !backend.opticalSynthesizing
                                text: "×"
                                font.family: "monospace"; font.pixelSize: 11; color: root.textMuted
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.clearOpticalStatus() }
                            }
                        }
                    }
                }
            }

            // 2. VISUAL SPECIMEN INSPECTOR (LIVE DOSE vs MATCHED PLACEBO)
            Rectangle {
                id: inspectorCard
                readonly property var cur: {
                    var _dep1 = backend.opticalDoses;
                    var _dep2 = root.selectedSlug;
                    return root.selectedDoseObj();
                }
                readonly property bool showLive: backend.opticalSynthesizing && backend.opticalPreviewUrl.length > 0
                readonly property string doseImgSrc: showLive ? backend.opticalPreviewUrl : (cur ? cur.doseUrl : "")
                readonly property string placeboImgSrc: (backend.opticalSynthesizing && backend.opticalPlaceboPreviewUrl.length > 0)
                                                        ? backend.opticalPlaceboPreviewUrl : (cur ? cur.placeboUrl : "")

                Layout.fillWidth: true
                Layout.preferredHeight: 162
                radius: root.cornerRadius
                color: root.panelBg
                border.width: 1
                border.color: root.borderCol

                RowLayout {
                    anchors.fill: parent
                    anchors.margins: 8
                    spacing: 10

                    // Optical Dose Specimen Frame
                    ColumnLayout {
                        Layout.preferredWidth: 132
                        Layout.fillHeight: true
                        spacing: 3
                        RowLayout {
                            Layout.fillWidth: true
                            Text {
                                text: inspectorCard.showLive ? "LIVE SYNTH" : "OPTICAL DOSE"
                                font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                color: root.accentColor
                            }
                            Item { Layout.fillWidth: true }
                            Text {
                                visible: inspectorCard.showLive
                                text: "cos " + (backend.opticalLiveCos >= 0 ? "+" : "") + backend.opticalLiveCos.toFixed(3)
                                font.family: "monospace"; font.pixelSize: 8; color: "#34d399"
                            }
                        }
                        Rectangle {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            radius: 4
                            color: "#07090d"
                            border.width: 1
                            border.color: inspectorCard.showLive ? root.accentColor : "#2a3444"
                            clip: true
                            Image {
                                anchors.fill: parent
                                anchors.margins: 1
                                source: inspectorCard.doseImgSrc
                                fillMode: Image.PreserveAspectFit
                                cache: false
                                asynchronous: true
                            }
                            Text {
                                anchors.centerIn: parent
                                visible: inspectorCard.doseImgSrc.length === 0
                                text: "NO DOSE"
                                font.family: "monospace"; font.pixelSize: 9; color: "#475569"
                            }
                        }
                    }

                    // Matched Placebo Control Frame
                    ColumnLayout {
                        Layout.preferredWidth: 132
                        Layout.fillHeight: true
                        spacing: 3
                        Text {
                            text: "PLACEBO SWIRL"
                            font.family: "monospace"; font.pixelSize: 9; font.bold: true
                            color: "#fbbf24"
                        }
                        Rectangle {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            radius: 4
                            color: "#07090d"
                            border.width: 1
                            border.color: "#2a3444"
                            clip: true
                            Image {
                                anchors.fill: parent
                                anchors.margins: 1
                                source: inspectorCard.placeboImgSrc
                                fillMode: Image.PreserveAspectFit
                                cache: false
                                asynchronous: true
                            }
                            Text {
                                anchors.centerIn: parent
                                visible: inspectorCard.placeboImgSrc.length === 0
                                text: "NO PLACEBO"
                                font.family: "monospace"; font.pixelSize: 9; color: "#475569"
                            }
                        }
                    }

                    // Specimen Telemetry & Quick Actions
                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        spacing: 4

                        RowLayout {
                            Layout.fillWidth: true
                            Text {
                                text: inspectorCard.cur ? inspectorCard.cur.label.toUpperCase() : "SELECT OR SYNTHESIZE A DOSE"
                                font.family: "monospace"; font.pixelSize: 12; font.bold: true; color: root.textPrimary
                                elide: Text.ElideRight; Layout.fillWidth: true
                            }
                            Text {
                                visible: inspectorCard.cur && inspectorCard.cur.postCos > -1.5
                                text: "FIDELITY " + (inspectorCard.cur ? ((inspectorCard.cur.postCos >= 0 ? "+" : "") + inspectorCard.cur.postCos.toFixed(4)) : "")
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: (inspectorCard.cur && inspectorCard.cur.postCos >= 0.85) ? "#34d399" : "#fbbf24"
                            }
                        }

                        Text {
                            Layout.fillWidth: true
                            font.family: "monospace"; font.pixelSize: 9; color: root.textMuted
                            elide: Text.ElideRight
                            text: {
                                var c = inspectorCard.cur;
                                if (!c) return "Inverse-mapped 2D Fourier spectrum -> Inkling-2-Mini 23-layer ViT -> B0 residual";
                                var parts = [c.size + "x" + c.size + " (" + c.nVisual + " vis tok)", "F" + c.maxFreq, c.mode.toUpperCase()];
                                if (c.placeboCos > -1.5) parts.push("placebo " + (c.placeboCos >= 0 ? "+" : "") + c.placeboCos.toFixed(3));
                                if (c.elapsedSec > 0) parts.push(c.elapsedSec.toFixed(1) + "s");
                                return parts.join("  ·  ");
                            }
                        }

                        Rectangle {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            radius: 4
                            color: root.cellBg
                            border.width: 1
                            border.color: root.borderCol
                            Text {
                                anchors.fill: parent
                                anchors.margins: 6
                                font.family: "monospace"; font.pixelSize: 9; color: "#a5b4c8"
                                wrapMode: Text.WordWrap
                                elide: Text.ElideRight
                                text: {
                                    var c = inspectorCard.cur;
                                    if (!c) return "Ready — choose a preset above or write any custom persona/concept, then click SYNTHESIZE.";
                                    if (c.prompt && c.prompt.length > 0) return c.prompt;
                                    return c.dosePath + "\n(Legacy PNG — click SYNTHESIZE to regenerate with full JSON recipe telemetry.)";
                                }
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 6
                            MiniPill {
                                text: root.copiedTag === "png" ? "COPIED PNG!" : "COPY PNG"
                                active: root.copiedTag === "png"
                                onClicked: if (inspectorCard.cur) { backend.copyOpticalImage(inspectorCard.cur.dosePath); root.flashCopied("png"); }
                            }
                            MiniPill {
                                text: root.copiedTag === "path" ? "COPIED!" : "COPY PATH"
                                active: root.copiedTag === "path"
                                onClicked: if (inspectorCard.cur) { backend.copyText(inspectorCard.cur.dosePath); root.flashCopied("path"); }
                            }
                            MiniPill {
                                text: "LOAD RECIPE"
                                onClicked: {
                                    var c = inspectorCard.cur;
                                    if (!c) return;
                                    labelInput.text = c.slug;
                                    if (c.prompt && c.prompt.length > 0) promptTargetInput.text = c.prompt;
                                    root.synthSize = c.size;
                                    root.synthFreq = c.maxFreq;
                                    root.synthDecay = c.decay;
                                    root.synthSteps = c.steps;
                                    root.synthMode = c.mode;
                                }
                            }
                            Item { Layout.fillWidth: true }
                            Text {
                                visible: inspectorCard.cur !== null
                                text: "2070S / AUTO VRAM"
                                font.family: "monospace"; font.pixelSize: 8; color: "#526074"
                            }
                        }
                    }
                }
            }

            // 3. LIVE END-TO-END 3-WAY PLACEBO A/B TEST BENCH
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

                    // Vision-Disabled Warning & One-Click Fix Banner
                    Rectangle {
                        visible: backend.noVision || backend.opticalVisionBlocked || backend.opticalAbError.length > 0
                        Layout.fillWidth: true
                        Layout.preferredHeight: 28
                        radius: 4
                        color: "#2b1d0d"
                        border.width: 1
                        border.color: "#b45309"
                        RowLayout {
                            anchors.fill: parent
                            anchors.leftMargin: 8; anchors.rightMargin: 6
                            spacing: 8
                            Text {
                                Layout.fillWidth: true
                                font.family: "monospace"; font.pixelSize: 9; color: "#fcd34d"
                                elide: Text.ElideRight
                                text: backend.opticalAbError.length > 0
                                      ? backend.opticalAbError
                                      : "NO VISION flag is active — uncheck NO VISION to feed Optical Doses into live ingine-serve."
                            }
                            Rectangle {
                                visible: backend.noVision || backend.opticalVisionBlocked
                                Layout.preferredHeight: 20
                                Layout.preferredWidth: 162
                                radius: 3
                                color: "#d97706"
                                Text {
                                    anchors.centerIn: parent
                                    text: "ENABLE VISION & RESTART"
                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#0b0e14"
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: backend.enableVisionAndRestart()
                                }
                            }
                        }
                    }

                    // Neutral Prompt Presets + Run Controls
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 5
                        Text { text: "LIVE A/B BENCH"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.textMuted }
                        Repeater {
                            model: root.neutralPrompts
                            delegate: MiniPill {
                                text: modelData.tag
                                active: abPromptInput.text === modelData.text
                                onClicked: {
                                    abPromptInput.text = modelData.text;
                                    abPromptInput.cursorPosition = 0;
                                }
                            }
                        }
                        Item { Layout.fillWidth: true }
                        MiniPill {
                            text: root.abTemp < 0.05 ? "T=0.0" : "T=0.7"
                            active: root.abTemp >= 0.05
                            onClicked: root.abTemp = (root.abTemp < 0.05) ? 0.7 : 0.0
                        }
                        MiniPill {
                            text: root.abDoseOnly ? "DOSE ONLY" : "3-WAY A/B"
                            active: !root.abDoseOnly
                            onClicked: root.abDoseOnly = !root.abDoseOnly
                        }
                    }

                    // Neutral Test Prompt Input + Execute Button
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        TextField {
                            id: abPromptInput
                            Layout.fillWidth: true
                            Layout.preferredHeight: 28
                            topPadding: 3; bottomPadding: 3
                            font.family: "monospace"; font.pixelSize: 10
                            placeholderText: "Neutral test prompt (sent with Text-Only, Placebo Swirl, and Optical Dose)..."
                            text: root.neutralPrompts[1].text
                            Component.onCompleted: cursorPosition = 0
                            onAccepted: {
                                if (backend.healthy && (backend.modelLoaded || backend.autoLoad) && !backend.opticalTesting && root.selectedSlug.length > 0)
                                    backend.runOpticalAB(root.selectedSlug, abPromptInput.text, root.abTemp, root.abDoseOnly);
                            }
                        }
                        Rectangle {
                            id: runAbBtn
                            readonly property bool canRun: backend.healthy && (backend.modelLoaded || backend.autoLoad) && !backend.opticalTesting && root.selectedSlug.length > 0 && !backend.noVision
                            Layout.preferredHeight: 28
                            Layout.preferredWidth: 136
                            radius: Math.min(4, root.cornerRadius)
                            color: runAbBtn.canRun ? root.accentColor : "#1c2330"
                            border.width: 1
                            border.color: runAbBtn.canRun ? root.accentColor : root.borderCol
                            Text {
                                anchors.centerIn: parent
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: runAbBtn.canRun ? root.accentFg : root.textMuted
                                text: backend.opticalTesting ? "RUNNING A/B..."
                                    : (!backend.healthy ? "ENGINE OFFLINE"
                                    : ((!backend.modelLoaded && !backend.autoLoad) ? "MODEL UNLOADED"
                                    : (root.abDoseOnly ? "INJECT DOSE" : "RUN 3-WAY A/B")))
                            }
                            MouseArea {
                                anchors.fill: parent
                                cursorShape: Qt.PointingHandCursor
                                onClicked: {
                                    if (runAbBtn.canRun)
                                        backend.runOpticalAB(root.selectedSlug, abPromptInput.text, root.abTemp, root.abDoseOnly);
                                }
                            }
                        }
                    }

                    // 3-Way Comparison Output Cards
                    RowLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        spacing: 6

                        Repeater {
                            model: [
                                { title: "1. TEXT-ONLY BASELINE", body: backend.opticalAbTextOnly, ms: backend.opticalAbTextMs, col: "#94a3b8", bcol: root.borderCol },
                                { title: "2. PLACEBO SWIRL",      body: backend.opticalAbPlacebo,  ms: backend.opticalAbPlaceboMs, col: "#fbbf24", bcol: "#473517" },
                                { title: "3. OPTICAL DOSE",       body: backend.opticalAbDose,     ms: backend.opticalAbDoseMs, col: root.accentColor, bcol: root.accentColor }
                            ]
                            delegate: Rectangle {
                                Layout.fillWidth: true
                                Layout.fillHeight: true
                                radius: Math.min(4, root.cornerRadius)
                                color: root.cellBg
                                border.width: 1
                                border.color: modelData.bcol

                                ColumnLayout {
                                    anchors.fill: parent
                                    anchors.margins: 6
                                    spacing: 4

                                    RowLayout {
                                        Layout.fillWidth: true
                                        Text {
                                            text: modelData.title
                                            font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                            color: modelData.col
                                            elide: Text.ElideRight; Layout.fillWidth: true
                                        }
                                        Text {
                                            visible: modelData.ms >= 0
                                            text: (modelData.ms / 1000.0).toFixed(2) + "s"
                                            font.family: "monospace"; font.pixelSize: 8; color: root.textMuted
                                        }
                                    }

                                    Flickable {
                                        Layout.fillWidth: true
                                        Layout.fillHeight: true
                                        clip: true
                                        contentWidth: width
                                        contentHeight: Math.max(height, cardText.implicitHeight + 4)
                                        boundsBehavior: Flickable.StopAtBounds

                                        TextArea {
                                            id: cardText
                                            width: parent.width
                                            readOnly: true
                                            selectByMouse: true
                                            wrapMode: TextArea.Wrap
                                            padding: 0
                                            font.family: "monospace"; font.pixelSize: 9
                                            color: modelData.body.length > 0 ? root.textPrimary : "#475569"
                                            background: null
                                            text: modelData.body.length > 0 ? modelData.body : "—"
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
}
