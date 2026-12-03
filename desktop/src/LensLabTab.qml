import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import Squidling 1.0

// Modular Mechinterp Lens Widget Workspace: load, resize (drag grip or S/M/L/FULL), reorder, and close live Lens views.
Item {
    id: root
    property var tapScopeRef: null
    property color accentColor: "#2de2e6"
    property color panelBg: "#11151d"
    property color cellBg: "#0d1118"
    property color borderCol: "#202835"
    property color textPrimary: "#e6edf5"
    property color textMuted: "#7d8b9e"
    property int cornerRadius: 5

    readonly property var catalog: [
        { type: "word_space",        title: "3D WORD SPACE PATH",  shortName: "WORD SPACE",  dot: "#2de2e6", defW: 460, defH: 300 },
        { type: "flow_volume",       title: "3D FLOW MAP",         shortName: "FLOW MAP",    dot: "#34d399", defW: 460, defH: 300 },
        { type: "logit_race",        title: "4-DEPTH LOGIT RACE",  shortName: "LOGIT RACE",  dot: "#38bdf8", defW: 460, defH: 250 },
        { type: "poincare_disk",     title: "POINCARÉ DISK",       shortName: "POINCARÉ",    dot: "#c084fc", defW: 360, defH: 300 },
        { type: "depth_matrix",      title: "4-DEPTH LOOP MATRIX", shortName: "DEPTH MATRIX",dot: "#10b981", defW: 460, defH: 260 },
        { type: "attractor_monitor", title: "ATTRACTOR & ΔKL",     shortName: "ATTRACTOR",   dot: "#f59e0b", defW: 420, defH: 220 },
        { type: "causal_spectrum",   title: "CAUSAL SPECTRUM DLA", shortName: "SPECTRUM",    dot: "#06b6d4", defW: 440, defH: 220 },
        { type: "phase_portrait",    title: "3D CAUSAL PHASE",     shortName: "3D PHASE",    dot: "#a855f7", defW: 360, defH: 270 },
        { type: "loop_anatomy",      title: "LOOP ANATOMY",        shortName: "ANATOMY",     dot: "#60a5fa", defW: 440, defH: 240 },
        { type: "steering_dla",      title: "STEERING DLA",        shortName: "STEER DLA",   dot: "#f472b6", defW: 440, defH: 240 },
        { type: "residual_flow",     title: "RESIDUAL HEATMAP",    shortName: "RMS MAP",     dot: "#94a3b8", defW: 440, defH: 190 }
    ]

    property int nextUid: 10
    ListModel {
        id: activeWidgets
    }

    function metaFor(type) {
        for (var i = 0; i < catalog.length; ++i) {
            if (catalog[i].type === type) return catalog[i];
        }
        return catalog[0];
    }

    function countOfType(type) {
        var n = 0;
        for (var i = 0; i < activeWidgets.count; ++i) {
            if (activeWidgets.get(i).wtype === type) ++n;
        }
        return n;
    }

    function addWidget(type) {
        var m = metaFor(type);
        var uid = nextUid++;
        activeWidgets.append({
            uid: uid,
            wtype: m.type,
            title: m.title,
            dot: m.dot,
            w: m.defW,
            h: m.defH
        });
    }

    function loadPreset(which) {
        activeWidgets.clear();
        if (which === "default") {
            addWidget("word_space");
            addWidget("flow_volume");
            addWidget("logit_race");
            addWidget("poincare_disk");
        } else if (which === "all") {
            for (var i = 0; i < catalog.length; ++i) addWidget(catalog[i].type);
        } else if (which === "debug") {
            addWidget("attractor_monitor");
            addWidget("depth_matrix");
            addWidget("causal_spectrum");
            addWidget("poincare_disk");
        }
    }

    Component.onCompleted: loadPreset("default")

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // Top Modular Widget Palette & Layout Bar
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: paletteFlow.implicitHeight + 14
            color: "#0e131b"
            Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: borderCol }

            Flow {
                id: paletteFlow
                anchors.fill: parent
                anchors.margins: 7
                spacing: 6

                Text {
                    height: 22
                    verticalAlignment: Text.AlignVCenter
                    text: "+ WIDGET:"
                    font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: textMuted
                }

                Repeater {
                    model: root.catalog
                    delegate: Rectangle {
                        property int cnt: {
                            var _dep = activeWidgets.count;
                            return root.countOfType(modelData.type);
                        }
                        height: 22
                        width: chipRow.implicitWidth + 14
                        radius: Math.min(4, root.cornerRadius)
                        color: cnt > 0 ? Qt.rgba(Qt.color(modelData.dot).r, Qt.color(modelData.dot).g, Qt.color(modelData.dot).b, 0.14) : cellBg
                        border.width: 1
                        border.color: cnt > 0 ? modelData.dot : borderCol

                        Row {
                            id: chipRow
                            anchors.centerIn: parent
                            spacing: 5
                            Rectangle { width: 6; height: 6; radius: 3; anchors.verticalCenter: parent.verticalCenter; color: modelData.dot }
                            Text {
                                text: modelData.shortName + (cnt > 0 ? (" ×" + cnt) : "")
                                font.family: "monospace"; font.pixelSize: 9; font.bold: cnt > 0
                                color: cnt > 0 ? textPrimary : textMuted
                            }
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: root.addWidget(modelData.type)
                        }
                    }
                }

                Rectangle { width: 1; height: 20; color: borderCol }

                // Quick Layout Presets
                Repeater {
                    model: [
                        { id: "default", label: "LENS 4-UP" },
                        { id: "debug",   label: "ATTRACTOR" },
                        { id: "all",     label: "ALL 11" },
                        { id: "clear",   label: "CLEAR" }
                    ]
                    delegate: Rectangle {
                        height: 22
                        width: pLbl.implicitWidth + 12
                        radius: Math.min(4, root.cornerRadius)
                        color: modelData.id === "clear" ? "#1d1216" : "#121822"
                        border.width: 1
                        border.color: modelData.id === "clear" ? "#5c1f29" : borderCol
                        Text {
                            id: pLbl
                            anchors.centerIn: parent
                            text: modelData.label
                            font.family: "monospace"; font.pixelSize: 9
                            color: modelData.id === "clear" ? "#fca5a5" : accentColor
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: {
                                if (modelData.id === "clear") activeWidgets.clear();
                                else root.loadPreset(modelData.id);
                            }
                        }
                    }
                }
            }
        }

        // Scrollable Resizable Widget Workspace
        Flickable {
            id: workspaceFlick
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            contentWidth: width
            contentHeight: Math.max(height, widgetFlow.implicitHeight + 20)
            boundsBehavior: Flickable.StopAtBounds

            ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

            // Empty workspace prompt
            Column {
                visible: activeWidgets.count === 0
                anchors.centerIn: parent
                spacing: 8
                Text {
                    anchors.horizontalCenter: parent.horizontalCenter
                    text: "LENS WORKBENCH EMPTY"
                    font.family: "monospace"; font.pixelSize: 12; font.bold: true; color: textMuted
                }
                Text {
                    anchors.horizontalCenter: parent.horizontalCenter
                    text: "Click any + WIDGET chip above (or 4-UP / ALL 7) to spawn resizable live mechinterp views"
                    font.family: "monospace"; font.pixelSize: 10; color: "#526072"
                }
            }

            Flow {
                id: widgetFlow
                x: 10
                y: 10
                width: Math.max(300, workspaceFlick.width - 20)
                spacing: 10

                Repeater {
                    model: activeWidgets
                    delegate: Rectangle {
                        id: card
                        readonly property real maxW: Math.max(280, widgetFlow.width)
                        width: Math.min(maxW, Math.max(260, model.w))
                        height: Math.max(170, Math.min(680, model.h))
                        radius: Math.min(5, root.cornerRadius)
                        color: panelBg
                        border.width: 1
                        border.color: resizeArea.pressed ? root.accentColor : borderCol

                        ColumnLayout {
                            anchors.fill: parent
                            spacing: 0

                            // Widget Chrome Header (title + S/M/L/FULL + reorder + close)
                            Rectangle {
                                Layout.fillWidth: true
                                Layout.preferredHeight: 24
                                color: "#131924"
                                Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: borderCol }

                                RowLayout {
                                    anchors.fill: parent
                                    anchors.leftMargin: 8
                                    anchors.rightMargin: 6
                                    spacing: 6

                                    Rectangle { width: 7; height: 7; radius: 3.5; color: model.dot }
                                    Text {
                                        text: model.title
                                        font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: textPrimary
                                        elide: Text.ElideRight
                                        Layout.fillWidth: true
                                    }

                                    Text {
                                        text: Math.round(card.width) + "×" + Math.round(card.height)
                                        font.family: "monospace"; font.pixelSize: 8; color: "#526072"
                                    }

                                    // Quick width/size presets: S, M, FULL
                                    Repeater {
                                        model: [
                                            { lbl: "S",    w: 320, h: 210 },
                                            { lbl: "M",    w: 460, h: 260 },
                                            { lbl: "FULL", w: 9999, h: 320 }
                                        ]
                                        delegate: Rectangle {
                                            Layout.preferredHeight: 16
                                            Layout.preferredWidth: szTxt.implicitWidth + 8
                                            radius: 2
                                            color: "#0b0f16"
                                            border.width: 1; border.color: "#222c3c"
                                            Text { id: szTxt; anchors.centerIn: parent; text: modelData.lbl; font.family: "monospace"; font.pixelSize: 8; color: textMuted }
                                            MouseArea {
                                                anchors.fill: parent
                                                cursorShape: Qt.PointingHandCursor
                                                onClicked: {
                                                    var tw = modelData.w > 4000 ? Math.round(widgetFlow.width) : modelData.w;
                                                    activeWidgets.setProperty(index, "w", tw);
                                                    activeWidgets.setProperty(index, "h", modelData.h);
                                                }
                                            }
                                        }
                                    }

                                    // Reorder left / right
                                    Text {
                                        text: "◀"
                                        font.pixelSize: 9
                                        color: index > 0 ? textMuted : "#2a3444"
                                        MouseArea {
                                            anchors.fill: parent
                                            enabled: index > 0
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: activeWidgets.move(index, index - 1, 1)
                                        }
                                    }
                                    Text {
                                        text: "▶"
                                        font.pixelSize: 9
                                        color: index < activeWidgets.count - 1 ? textMuted : "#2a3444"
                                        MouseArea {
                                            anchors.fill: parent
                                            enabled: index < activeWidgets.count - 1
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: activeWidgets.move(index, index + 1, 1)
                                        }
                                    }

                                    // Close widget button
                                    Rectangle {
                                        Layout.preferredWidth: 16; Layout.preferredHeight: 16; radius: 2
                                        color: closeMa.containsMouse ? "#4c1520" : "transparent"
                                        Text { anchors.centerIn: parent; text: "×"; font.family: "monospace"; font.pixelSize: 11; font.bold: true; color: closeMa.containsMouse ? "#fda4af" : textMuted }
                                        MouseArea {
                                            id: closeMa
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: activeWidgets.remove(index)
                                        }
                                    }
                                }
                            }

                            // Live Native QPainter Lens View
                            LensWidgetItem {
                                Layout.fillWidth: true
                                Layout.fillHeight: true
                                Layout.margins: 1
                                source: root.tapScopeRef
                                widgetType: model.wtype
                                accentColor: root.accentColor
                            }
                        }

                        // Interactive Bottom-Right Corner Drag-to-Resize Grip
                        Item {
                            anchors.right: parent.right
                            anchors.bottom: parent.bottom
                            width: 16
                            height: 16
                            z: 10

                            Canvas {
                                anchors.fill: parent
                                onPaint: {
                                    var ctx = getContext("2d");
                                    ctx.clearRect(0, 0, width, height);
                                    ctx.strokeStyle = resizeArea.pressed ? root.accentColor : "#475569";
                                    ctx.lineWidth = 1.2;
                                    for (var o = 4; o <= 12; o += 4) {
                                        ctx.beginPath();
                                        ctx.moveTo(width - o, height - 2);
                                        ctx.lineTo(width - 2, height - o);
                                        ctx.stroke();
                                    }
                                }
                            }

                            MouseArea {
                                id: resizeArea
                                anchors.fill: parent
                                cursorShape: Qt.SizeFDiagCursor
                                property real startX: 0
                                property real startY: 0
                                property real startW: 0
                                property real startH: 0
                                onPressed: (mouse) => {
                                    var gp = mapToGlobal(mouse.x, mouse.y);
                                    startX = gp.x;
                                    startY = gp.y;
                                    startW = card.width;
                                    startH = card.height;
                                }
                                onPositionChanged: (mouse) => {
                                    if (!pressed) return;
                                    var gp = mapToGlobal(mouse.x, mouse.y);
                                    var nw = Math.round(Math.max(260, Math.min(widgetFlow.width, startW + (gp.x - startX))));
                                    var nh = Math.round(Math.max(170, Math.min(680, startH + (gp.y - startY))));
                                    activeWidgets.setProperty(index, "w", nw);
                                    activeWidgets.setProperty(index, "h", nh);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
