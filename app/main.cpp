#include <QApplication>
#include <QCoreApplication>
#include <QFont>
#include <QFontDatabase>
#include <QStringList>

#include "MainWindow.h"

int main(int argc, char *argv[])
{
    QApplication app(argc, argv);
    QCoreApplication::setOrganizationName(QStringLiteral("RetinaAssistant"));
    QCoreApplication::setApplicationName(QStringLiteral("RetinaAssistantApp"));
    QCoreApplication::setApplicationVersion(QStringLiteral("1.0"));

    const QString preferredFont = QStringLiteral("Microsoft YaHei UI");
    const QString fallbackFont = QStringLiteral("Microsoft YaHei");
    const QStringList families = QFontDatabase::families();
    QFont appFont(families.contains(preferredFont) ? preferredFont : fallbackFont, 11);
    appFont.setWeight(QFont::Medium);
    appFont.setStyleStrategy(QFont::PreferAntialias);
    qApp->setFont(appFont);

    MainWindow window;
    window.show();

    return app.exec();
}
