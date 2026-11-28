QT += core gui qml quick quickcontrols2 network

CONFIG += c++20 release
TARGET = squidling
TEMPLATE = app

HEADERS += \
    src/backend.h \
    src/tap_scope.h \
    src/theme.h \
    src/token_decoder.h

SOURCES += \
    src/main.cpp \
    src/backend.cpp \
    src/tap_scope.cpp \
    src/theme.cpp \
    src/token_decoder.cpp

RESOURCES += src/resources.qrc
