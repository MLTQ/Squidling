QT += core gui qml quick quickcontrols2 network

CONFIG += c++20 release
portable {
    QMAKE_CXXFLAGS_RELEASE += -O3
} else {
    QMAKE_CXXFLAGS_RELEASE += -O3 -march=native
}
TARGET = squidling
TEMPLATE = app

HEADERS += \
    src/backend.h \
    src/lens_widget.h \
    src/space_viewer.h \
    src/tap_scope.h \
    src/theme.h \
    src/token_decoder.h

SOURCES += \
    src/main.cpp \
    src/backend.cpp \
    src/lens_widget.cpp \
    src/space_viewer.cpp \
    src/tap_scope.cpp \
    src/theme.cpp \
    src/token_decoder.cpp

RESOURCES += src/resources.qrc
