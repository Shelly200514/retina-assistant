#ifndef SETTINGSDIALOG_H
#define SETTINGSDIALOG_H

#include <QCheckBox>
#include <QComboBox>
#include <QDialog>
#include <QLineEdit>
#include <QPushButton>
#include <QSpinBox>

struct AppSettings
{
    QString modelPath;
    QString reportOutputDir;
    int inputSize = 384;
    bool useClahe = true;
    int fontSize = 11;
    bool showLog = true;
    QString theme = QStringLiteral("浅色模式");
};

class SettingsDialog : public QDialog
{
    Q_OBJECT

public:
    explicit SettingsDialog(const AppSettings &settings,
                            const AppSettings &defaultSettings,
                            QWidget *parent = nullptr);

    AppSettings settings() const;

signals:
    void settingsApplied(const AppSettings &settings);

private:
    void setupUi();
    void setSettings(const AppSettings &settings);
    void chooseModelFile();
    void chooseReportDirectory();
    void restoreDefaultModelPath();
    void restoreDefaultReportDirectory();
    void restoreDefaults();
    void applyAndNotify();

    AppSettings currentDefaults;

    QLineEdit *modelPathEdit = nullptr;
    QLineEdit *reportDirEdit = nullptr;
    QComboBox *inputSizeComboBox = nullptr;
    QCheckBox *claheCheckBox = nullptr;
    QSpinBox *fontSizeSpinBox = nullptr;
    QCheckBox *showLogCheckBox = nullptr;
    QComboBox *themeComboBox = nullptr;
    QPushButton *okButton = nullptr;
    QPushButton *applyButton = nullptr;
    QPushButton *cancelButton = nullptr;
    QPushButton *defaultsButton = nullptr;
};

#endif // SETTINGSDIALOG_H
