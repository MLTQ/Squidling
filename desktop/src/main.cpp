// squidling — Native Qt Quick loader, neural oscilloscope, and live affect steering instrument.
#include <QGuiApplication>
#include <QIcon>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QQuickStyle>
#include <QQuickWindow>
#include <QTimer>
#include <QUrl>

#include "backend.h"
#include "lens_widget.h"
#include "space_viewer.h"
#include "tap_scope.h"
#include "theme.h"

int main(int argc, char *argv[]) {
    QGuiApplication app(argc, argv);
    app.setApplicationName("squidling");
    app.setApplicationVersion("0.2.0");
    app.setDesktopFileName("squidling");
    app.setWindowIcon(QIcon::fromTheme("squidling"));

    QQuickStyle::setStyle("Material");
    qmlRegisterType<TapScopeItem>("Squidling", 1, 0, "TapScopeItem");
    qmlRegisterType<LensWidgetItem>("Squidling", 1, 0, "LensWidgetItem");
    qmlRegisterType<SpaceViewerItem>("Squidling", 1, 0, "SpaceViewerItem");

    Theme theme;
    Backend backend;

    QQmlApplicationEngine engine;
    engine.rootContext()->setContextProperty("theme", &theme);
    engine.rootContext()->setContextProperty("backend", &backend);
    engine.load(QUrl("qrc:/Main.qml"));
    if (engine.rootObjects().isEmpty())
        return 1;

    // Optional offscreen screenshot mode for automated visual checks: squidling --snapshot /path/prefix [delay_ms]
    const QStringList args = app.arguments();
    const int snapIdx = args.indexOf("--snapshot");
    if (snapIdx >= 0 && snapIdx + 1 < args.size()) {
        const QString prefix = args[snapIdx + 1];
        const int delayMs = (snapIdx + 2 < args.size()) ? std::max(500, args[snapIdx + 2].toInt()) : 2200;
        if (auto *win = qobject_cast<QQuickWindow *>(engine.rootObjects().first())) {
            QTimer::singleShot(delayMs, &app, [win, prefix] {
                win->grabWindow().save(prefix + "_telemetry.png");
                win->setProperty("activeTab", 1);
                QTimer::singleShot(350, win, [win, prefix] {
                    win->grabWindow().save(prefix + "_affect.png");
                    win->setProperty("activeTab", 4);
                    QTimer::singleShot(450, win, [win, prefix] {
                        win->grabWindow().save(prefix + "_optical.png");
                        win->setProperty("activeTab", 5);
                        QTimer::singleShot(700, win, [win, prefix] {
                            win->grabWindow().save(prefix + "_space.png");
                            win->setProperty("activeTab", 6);
                            QTimer::singleShot(350, win, [win, prefix] {
                                win->grabWindow().save(prefix + "_lexotomy.png");
                                QCoreApplication::quit();
                            });
                        });
                    });
                });
            });
        }
    }

    return app.exec();
}
