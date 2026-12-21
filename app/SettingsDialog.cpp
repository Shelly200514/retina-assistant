#include "SettingsDialog.h"

#include <QDialogButtonBox>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QVBoxLayout>

SettingsDialog::SettingsDialog(const AppSettings &settings,
                               const AppSettings &defaultSettings,
                               QWidget *parent)
    : QDialog(parent)
    , currentDefaults(defaultSettings)
{
    setupUi();
    setSettings(settings);
}

void SettingsDialog::setupUi()
{
    setWindowTitle(QStringLiteral("软件设置"));
    setModal(true);
    resize(680, 520);

    auto *mainLayout = new QVBoxLayout(this);
    mainLayout->setContentsMargins(14, 14, 14, 12);
    mainLayout->setSpacing(10);

    auto *modelGroup = new QGroupBox(QStringLiteral("模型设置"), this);
    auto *modelLayout = new QFormLayout(modelGroup);
    modelLayout->setLabelAlignment(Qt::AlignRight);
    modelLayout->setFieldGrowthPolicy(QFormLayout::ExpandingFieldsGrow);

    auto *modelNameLabel = new QLabel(QStringLiteral("model.onnx"), modelGroup);
    modelPathEdit = new QLineEdit(modelGroup);
    modelPathEdit->setReadOnly(true);

    auto *modelButtonLayout = new QHBoxLayout();
    auto *chooseModelButton = new QPushButton(QStringLiteral("选择模型文件"), modelGroup);
    auto *restoreModelButton = new QPushButton(QStringLiteral("恢复默认模型路径"), modelGroup);
    modelButtonLayout->addWidget(chooseModelButton);
    modelButtonLayout->addWidget(restoreModelButton);
    modelButtonLayout->addStretch();

    modelLayout->addRow(QStringLiteral("当前模型文件："), modelNameLabel);
    modelLayout->addRow(QStringLiteral("模型路径："), modelPathEdit);
    modelLayout->addRow(QString(), modelButtonLayout);

    auto *reportGroup = new QGroupBox(QStringLiteral("报告设置"), this);
    auto *reportLayout = new QFormLayout(reportGroup);
    reportLayout->setLabelAlignment(Qt::AlignRight);
    reportLayout->setFieldGrowthPolicy(QFormLayout::ExpandingFieldsGrow);

    reportDirEdit = new QLineEdit(reportGroup);
    reportDirEdit->setReadOnly(true);
    auto *reportButtonLayout = new QHBoxLayout();
    auto *chooseReportButton = new QPushButton(QStringLiteral("选择报告保存目录"), reportGroup);
    auto *restoreReportButton = new QPushButton(QStringLiteral("恢复默认报告目录"), reportGroup);
    reportButtonLayout->addWidget(chooseReportButton);
    reportButtonLayout->addWidget(restoreReportButton);
    reportButtonLayout->addStretch();

    reportLayout->addRow(QStringLiteral("当前报告保存目录："), reportDirEdit);
    reportLayout->addRow(QString(), reportButtonLayout);

    auto *imageGroup = new QGroupBox(QStringLiteral("图像处理设置"), this);
    auto *imageLayout = new QFormLayout(imageGroup);
    imageLayout->setLabelAlignment(Qt::AlignRight);
    inputSizeComboBox = new QComboBox(imageGroup);
    inputSizeComboBox->addItems({QStringLiteral("224"), QStringLiteral("384"), QStringLiteral("512")});
    // 模型输入尺寸由已导出的 ONNX 固定为 384，此项仅作展示，禁用以免误导。
    inputSizeComboBox->setEnabled(false);
    inputSizeComboBox->setToolTip(QStringLiteral("当前模型输入尺寸由 ONNX 固定为 384，暂不支持修改。"));
    claheCheckBox = new QCheckBox(QStringLiteral("预处理时启用对比度增强（CLAHE）"), imageGroup);
    imageLayout->addRow(QStringLiteral("模型输入尺寸（固定）："), inputSizeComboBox);
    imageLayout->addRow(QString(), claheCheckBox);

    auto *uiGroup = new QGroupBox(QStringLiteral("界面设置"), this);
    auto *uiLayout = new QFormLayout(uiGroup);
    uiLayout->setLabelAlignment(Qt::AlignRight);
    fontSizeSpinBox = new QSpinBox(uiGroup);
    fontSizeSpinBox->setRange(9, 14);
    fontSizeSpinBox->setSuffix(QStringLiteral(" 号"));
    showLogCheckBox = new QCheckBox(QStringLiteral("显示底部日志"), uiGroup);
    themeComboBox = new QComboBox(uiGroup);
    themeComboBox->addItems({QStringLiteral("浅色模式"), QStringLiteral("深色模式")});
    uiLayout->addRow(QStringLiteral("字体大小："), fontSizeSpinBox);
    uiLayout->addRow(QString(), showLogCheckBox);
    uiLayout->addRow(QStringLiteral("界面主题："), themeComboBox);

    auto *buttonLayout = new QHBoxLayout();
    defaultsButton = new QPushButton(QStringLiteral("恢复默认设置"), this);
    okButton = new QPushButton(QStringLiteral("确定"), this);
    applyButton = new QPushButton(QStringLiteral("应用"), this);
    cancelButton = new QPushButton(QStringLiteral("取消"), this);
    buttonLayout->addWidget(defaultsButton);
    buttonLayout->addStretch();
    buttonLayout->addWidget(okButton);
    buttonLayout->addWidget(applyButton);
    buttonLayout->addWidget(cancelButton);

    mainLayout->addWidget(modelGroup);
    mainLayout->addWidget(reportGroup);
    mainLayout->addWidget(imageGroup);
    mainLayout->addWidget(uiGroup);
    mainLayout->addLayout(buttonLayout);

    connect(chooseModelButton, &QPushButton::clicked, this, &SettingsDialog::chooseModelFile);
    connect(restoreModelButton, &QPushButton::clicked, this, &SettingsDialog::restoreDefaultModelPath);
    connect(chooseReportButton, &QPushButton::clicked, this, &SettingsDialog::chooseReportDirectory);
    connect(restoreReportButton, &QPushButton::clicked, this, &SettingsDialog::restoreDefaultReportDirectory);
    connect(defaultsButton, &QPushButton::clicked, this, &SettingsDialog::restoreDefaults);
    connect(applyButton, &QPushButton::clicked, this, &SettingsDialog::applyAndNotify);
    connect(okButton, &QPushButton::clicked, this, [this]() {
        applyAndNotify();
        accept();
    });
    connect(cancelButton, &QPushButton::clicked, this, &SettingsDialog::reject);
}

AppSettings SettingsDialog::settings() const
{
    AppSettings values;
    values.modelPath = modelPathEdit->text().trimmed();
    values.reportOutputDir = reportDirEdit->text().trimmed();
    values.inputSize = inputSizeComboBox->currentText().toInt();
    values.useClahe = claheCheckBox->isChecked();
    values.fontSize = fontSizeSpinBox->value();
    values.showLog = showLogCheckBox->isChecked();
    values.theme = themeComboBox->currentText();
    return values;
}

void SettingsDialog::setSettings(const AppSettings &settings)
{
    modelPathEdit->setText(settings.modelPath);
    reportDirEdit->setText(settings.reportOutputDir);

    const int inputIndex = inputSizeComboBox->findText(QString::number(settings.inputSize));
    inputSizeComboBox->setCurrentIndex(inputIndex >= 0 ? inputIndex : inputSizeComboBox->findText(QStringLiteral("384")));

    claheCheckBox->setChecked(settings.useClahe);
    fontSizeSpinBox->setValue(settings.fontSize);
    showLogCheckBox->setChecked(settings.showLog);

    const int themeIndex = themeComboBox->findText(settings.theme);
    themeComboBox->setCurrentIndex(themeIndex >= 0 ? themeIndex : 0);
}

void SettingsDialog::chooseModelFile()
{
    const QString startDir = QFileInfo(modelPathEdit->text()).absolutePath();
    const QString filePath = QFileDialog::getOpenFileName(
        this,
        QStringLiteral("选择模型文件"),
        startDir,
        QStringLiteral("ONNX 模型 (*.onnx)"));
    if (!filePath.isEmpty()) {
        modelPathEdit->setText(QDir::toNativeSeparators(filePath));
    }
}

void SettingsDialog::chooseReportDirectory()
{
    const QString dirPath = QFileDialog::getExistingDirectory(
        this,
        QStringLiteral("选择报告保存目录"),
        reportDirEdit->text());
    if (!dirPath.isEmpty()) {
        reportDirEdit->setText(QDir::toNativeSeparators(dirPath));
    }
}

void SettingsDialog::restoreDefaultModelPath()
{
    modelPathEdit->setText(currentDefaults.modelPath);
}

void SettingsDialog::restoreDefaultReportDirectory()
{
    reportDirEdit->setText(currentDefaults.reportOutputDir);
}

void SettingsDialog::restoreDefaults()
{
    setSettings(currentDefaults);
}

void SettingsDialog::applyAndNotify()
{
    emit settingsApplied(settings());
}
