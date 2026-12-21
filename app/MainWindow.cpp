#include "MainWindow.h"

#include <QApplication>
#include <QCloseEvent>
#include <QCoreApplication>
#include <QDateTime>
#include <QDialog>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFont>
#include <QGridLayout>
#include <QKeySequence>
#include <QMenuBar>
#include <QMessageBox>
#include <QResizeEvent>
#include <QScrollBar>
#include <QSettings>
#include <QSizePolicy>
#include <QStatusBar>
#include <QTextEdit>
#include <QVBoxLayout>

#include <algorithm>
#include <vector>

#include "ImageProcessor.h"

namespace
{
constexpr int kModelInputSize = 384;
const QString kThemeLight = QStringLiteral("浅色模式");
const QString kThemeDark = QStringLiteral("深色模式");
const QString kDisclaimer = QStringLiteral("医学安全声明：本软件仅用于眼底图像分析与教学参考，结果不能替代专业医生诊断。");

class AspectImageLabel : public QLabel
{
public:
    explicit AspectImageLabel(const QString &text, QWidget *parent = nullptr)
        : QLabel(text, parent)
    {
        QSizePolicy policy(QSizePolicy::Expanding, QSizePolicy::Preferred);
        policy.setHeightForWidth(true);
        setSizePolicy(policy);
    }

    bool hasHeightForWidth() const override
    {
        return true;
    }

    int heightForWidth(int width) const override
    {
        return std::clamp(width * 3 / 4, 180, 620);
    }

    QSize sizeHint() const override
    {
        return QSize(280, 240);
    }

    QSize minimumSizeHint() const override
    {
        return QSize(150, 140);
    }
};

cv::Mat readImageFromFile(const QString &filePath)
{
    QFile file(filePath);
    if (!file.open(QIODevice::ReadOnly)) {
        return cv::Mat();
    }

    const QByteArray bytes = file.readAll();
    const std::vector<uchar> buffer(bytes.begin(), bytes.end());
    return cv::imdecode(buffer, cv::IMREAD_COLOR);
}

QDir findProjectRoot()
{
    QDir dir(QCoreApplication::applicationDirPath());
    for (int i = 0; i < 8; ++i) {
        if (dir.exists("README.md") && dir.exists("app") && dir.exists("models")) {
            return dir;
        }
        dir.cdUp();
    }
    return QDir::current();
}

QString percentText(double value)
{
    return QStringLiteral("%1%").arg(value * 100.0, 0, 'f', 2);
}

double probabilityAt(const std::vector<float> &probabilities, int classIndex)
{
    if (classIndex < 0 || classIndex >= static_cast<int>(probabilities.size())) {
        return 0.0;
    }
    return std::clamp(static_cast<double>(probabilities[static_cast<size_t>(classIndex)]), 0.0, 1.0);
}

int highestProbabilityClass(const std::vector<float> &probabilities)
{
    int bestClass = -1;
    double bestProbability = -1.0;
    const int count = std::min(5, static_cast<int>(probabilities.size()));
    for (int i = 0; i < count; ++i) {
        const double probability = probabilityAt(probabilities, i);
        if (probability > bestProbability) {
            bestProbability = probability;
            bestClass = i;
        }
    }
    return bestClass;
}

int secondHighestProbabilityClass(const std::vector<float> &probabilities, int topClass)
{
    int secondClass = -1;
    double secondProbability = -1.0;
    const int count = std::min(5, static_cast<int>(probabilities.size()));
    for (int i = 0; i < count; ++i) {
        if (i == topClass) {
            continue;
        }
        const double probability = probabilityAt(probabilities, i);
        if (probability > secondProbability) {
            secondProbability = probability;
            secondClass = i;
        }
    }
    return secondClass;
}

QString normalizedPath(const QString &path)
{
    if (path.trimmed().isEmpty()) {
        return QString();
    }
    return QDir::toNativeSeparators(QFileInfo(path).absoluteFilePath());
}

QString breakableFileName(const QString &fileName)
{
    QString displayName;
    displayName.reserve(fileName.size() + fileName.size() / 16);
    int runLength = 0;
    for (const QChar character : fileName) {
        displayName.append(character);
        ++runLength;
        if (character == QLatin1Char('_') || character == QLatin1Char('-')
            || character == QLatin1Char('.') || runLength >= 18) {
            displayName.append(QChar(0x200B));
            runLength = 0;
        }
    }
    return displayName;
}

// 按糖尿病视网膜病变等级返回语义风险色：绿→琥珀→橙→红→深红。
QString riskColorForGrade(int grade)
{
    switch (grade) {
    case 0:
        return QStringLiteral("#16A34A"); // 无明显病变
    case 1:
        return QStringLiteral("#CA8A04"); // 轻度
    case 2:
        return QStringLiteral("#EA580C"); // 中度
    case 3:
        return QStringLiteral("#DC2626"); // 重度
    case 4:
        return QStringLiteral("#B91C1C"); // 增殖性
    default:
        return QStringLiteral("#94A3B8"); // 未知 / 待识别
    }
}

// 把结果等级标签渲染成带风险色背景的大号徽章。
void applyGradeBadgeStyle(QLabel *label, int grade, int fontSize)
{
    if (label == nullptr) {
        return;
    }
    const QString color = riskColorForGrade(grade);
    label->setAlignment(Qt::AlignCenter);
    label->setWordWrap(false);
    // 固定紧凑高度，避免结果文本换行时挤压其余结果项。
    label->setFixedHeight(fontSize * 2 + 12);
    label->setStyleSheet(QStringLiteral(
                             "QLabel { background-color: %1; color: #FFFFFF; border-radius: 12px;"
                             " padding: 0px 18px; font-size: %2pt; font-weight: 700; }")
                             .arg(color)
                             .arg(fontSize));
}
}

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent)
{
    loadSettings();
    createActions();
    createMenus();
    setupUi();
    createStatusBar();
    applySettings(false);
    initializeClassifier();
    updateRecentFilesMenu();
    setCurrentStatus(QStringLiteral("就绪"));
}

void MainWindow::resizeEvent(QResizeEvent *event)
{
    QMainWindow::resizeEvent(event);
    updateImageDisplay();
}

void MainWindow::closeEvent(QCloseEvent *event)
{
    if (isClosingConfirmed || confirmExit()) {
        isClosingConfirmed = true;
        event->accept();
        return;
    }
    event->ignore();
}

void MainWindow::setupUi()
{
    setWindowTitle(QStringLiteral("视网膜助手——糖尿病视网膜病变辅助分级软件"));
    resize(1280, 720);
    setMinimumSize(1060, 680);

    auto *centralWidget = new QWidget(this);
    auto *mainLayout = new QVBoxLayout(centralWidget);
    mainLayout->setContentsMargins(8, 8, 8, 8);
    mainLayout->setSpacing(8);

    auto *contentLayout = new QHBoxLayout();
    contentLayout->setContentsMargins(0, 0, 0, 0);
    contentLayout->setSpacing(10);

    setupButtonPanel(contentLayout, centralWidget);
    setupImagePanel(contentLayout, centralWidget);
    setupResultPanel(contentLayout, centralWidget);

    logTextEdit = new QPlainTextEdit(centralWidget);
    logTextEdit->setReadOnly(true);
    logTextEdit->setMaximumHeight(90);
    logTextEdit->setMinimumHeight(72);
    logTextEdit->setLineWrapMode(QPlainTextEdit::NoWrap);
    logTextEdit->document()->setMaximumBlockCount(120);
    logTextEdit->setPlainText(kDisclaimer);

    mainLayout->addLayout(contentLayout, 1);
    mainLayout->addWidget(logTextEdit, 0);
    setCentralWidget(centralWidget);
}

void MainWindow::setupButtonPanel(QHBoxLayout *contentLayout, QWidget *parent)
{
    auto *buttonPanel = new QWidget(parent);
    buttonPanel->setFixedWidth(200);
    auto *buttonLayout = new QVBoxLayout(buttonPanel);
    buttonLayout->setContentsMargins(8, 8, 8, 8);
    buttonLayout->setSpacing(7);

    auto *importButton = createActionButton(QStringLiteral("📁  导入眼底图像"), buttonPanel);
    auto *preprocessButton = createActionButton(QStringLiteral("🧪  图像预处理"), buttonPanel);
    auto *classifyButton = createActionButton(QStringLiteral("🔍  开始辅助识别"), buttonPanel);
    auto *reportButton = createActionButton(QStringLiteral("📄  生成分析报告"), buttonPanel);
    auto *settingsButton = createActionButton(QStringLiteral("⚙  设置"), buttonPanel);
    auto *clearButton = createActionButton(QStringLiteral("🧹  清空结果"), buttonPanel);
    auto *exitButton = createActionButton(QStringLiteral("🚪  退出系统"), buttonPanel);

    buttonLayout->addWidget(createSectionTitle(QStringLiteral("图像操作"), buttonPanel));
    buttonLayout->addWidget(importButton);
    buttonLayout->addWidget(preprocessButton);
    buttonLayout->addSpacing(10);
    buttonLayout->addWidget(createSectionTitle(QStringLiteral("模型分析"), buttonPanel));
    buttonLayout->addWidget(classifyButton);
    buttonLayout->addWidget(reportButton);
    buttonLayout->addSpacing(10);
    buttonLayout->addWidget(createSectionTitle(QStringLiteral("系统操作"), buttonPanel));
    buttonLayout->addWidget(settingsButton);
    buttonLayout->addWidget(clearButton);
    buttonLayout->addWidget(exitButton);
    buttonLayout->addStretch();

    connect(importButton, &QPushButton::clicked, this, &MainWindow::importImage);
    connect(preprocessButton, &QPushButton::clicked, this, &MainWindow::preprocessImage);
    connect(classifyButton, &QPushButton::clicked, this, &MainWindow::runClassification);
    connect(reportButton, &QPushButton::clicked, this, &MainWindow::generateReport);
    connect(settingsButton, &QPushButton::clicked, this, &MainWindow::openSettingsDialog);
    connect(clearButton, &QPushButton::clicked, this, &MainWindow::clearResults);
    connect(exitButton, &QPushButton::clicked, this, &MainWindow::requestExit);

    contentLayout->addWidget(buttonPanel, 0);
}

void MainWindow::setupImagePanel(QHBoxLayout *contentLayout, QWidget *parent)
{
    auto *imagePanel = new QWidget(parent);
    imagePanel->setObjectName(QStringLiteral("ImageWorkspace"));
    imagePanel->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    auto *imageLayout = new QVBoxLayout(imagePanel);
    imageLayout->setContentsMargins(10, 8, 10, 10);
    imageLayout->setSpacing(6);

    imageInfoLabel = new QLabel(QStringLiteral("未导入图像"), imagePanel);
    imageInfoLabel->setObjectName(QStringLiteral("ImageInfo"));
    imageInfoLabel->setMinimumHeight(34);
    imageInfoLabel->setWordWrap(true);
    imageLayout->addWidget(imageInfoLabel, 0);

    auto *imageGrid = new QHBoxLayout();
    imageGrid->setContentsMargins(0, 0, 0, 0);
    imageGrid->setSpacing(6);

    auto *originalGroup = new QGroupBox(imagePanel);
    originalGroup->setObjectName(QStringLiteral("ImageCard"));
    auto *originalLayout = new QVBoxLayout(originalGroup);
    originalLayout->setContentsMargins(8, 8, 8, 8);
    originalLayout->setSpacing(6);
    auto *originalTitleLabel = new QLabel(QStringLiteral("原始眼底图像"), originalGroup);
    originalTitleLabel->setObjectName(QStringLiteral("ImageCardTitle"));
    originalImageLabel = createImageLabel(QStringLiteral("尚未导入眼底图像"), originalGroup);
    originalLayout->addWidget(originalTitleLabel, 0);
    originalLayout->addWidget(originalImageLabel, 1);

    auto *processedGroup = new QGroupBox(imagePanel);
    processedGroup->setObjectName(QStringLiteral("ImageCard"));
    auto *processedLayout = new QVBoxLayout(processedGroup);
    processedLayout->setContentsMargins(8, 8, 8, 8);
    processedLayout->setSpacing(6);
    auto *processedTitleLabel = new QLabel(QStringLiteral("预处理展示图像"), processedGroup);
    processedTitleLabel->setObjectName(QStringLiteral("ImageCardTitle"));
    displayPreprocessImageLabel = createImageLabel(QStringLiteral("尚未进行图像预处理"), processedGroup);
    processedLayout->addWidget(processedTitleLabel, 0);
    processedLayout->addWidget(displayPreprocessImageLabel, 1);

    imageGrid->addWidget(originalGroup, 1);
    imageGrid->addWidget(processedGroup, 1);
    imageLayout->addLayout(imageGrid, 1);
    contentLayout->addWidget(imagePanel, 1);
}

void MainWindow::setupResultPanel(QHBoxLayout *contentLayout, QWidget *parent)
{
    auto *resultPanel = new QWidget(parent);
    resultPanel->setObjectName(QStringLiteral("ResultPanel"));
    resultPanel->setFixedWidth(380);
    resultPanel->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Expanding);
    auto *resultLayout = new QVBoxLayout(resultPanel);
    resultLayout->setContentsMargins(0, 0, 0, 0);
    resultLayout->setSpacing(6);

    auto *summaryGroup = new QGroupBox(QStringLiteral("辅助识别结果"), resultPanel);
    summaryGroup->setObjectName(QStringLiteral("SummaryCard"));
    summaryGroup->setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Expanding);
    auto *summaryLayout = new QVBoxLayout(summaryGroup);
    summaryLayout->setContentsMargins(10, 8, 10, 8);
    summaryLayout->setSpacing(4);

    // 预测等级以大号风险色徽章呈现，作为整个结果区的视觉焦点。
    summaryGradeLabel = new QLabel(QStringLiteral("等待识别"), summaryGroup);
    applyGradeBadgeStyle(summaryGradeLabel, -1, 18);

    summaryClassLabel = new QLabel(QStringLiteral("类别名称：-"), summaryGroup);
    summaryConfidenceLabel = new QLabel(QStringLiteral("置信度：--"), summaryGroup);
    summaryReliabilityLabel = new QLabel(QStringLiteral("结果可信度：--"), summaryGroup);

    summaryLayout->addWidget(summaryGradeLabel);
    summaryClassLabel->setWordWrap(true);
    summaryClassLabel->setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Minimum);
    summaryLayout->addWidget(summaryClassLabel);

    auto *confidenceLayout = new QHBoxLayout();
    confidenceLayout->setContentsMargins(0, 0, 0, 0);
    confidenceLayout->setSpacing(8);
    confidenceLayout->addWidget(summaryConfidenceLabel, 1);
    confidenceLayout->addWidget(summaryReliabilityLabel, 1);
    summaryLayout->addLayout(confidenceLayout);

    auto *probabilityGroup = new QGroupBox(QStringLiteral("五分类概率"), resultPanel);
    probabilityGroup->setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Expanding);
    auto *probabilityLayout = new QGridLayout(probabilityGroup);
    probabilityLayout->setContentsMargins(9, 7, 9, 7);
    probabilityLayout->setHorizontalSpacing(8);
    probabilityLayout->setVerticalSpacing(4);
    probabilityLayout->setColumnStretch(2, 1);
    for (int i = 0; i < 5; ++i) {
        auto *nameLabel = new QLabel(shortClassNameForGrade(i), probabilityGroup);
        auto *valueLabel = new QLabel(QStringLiteral("0.00%"), probabilityGroup);
        valueLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
        valueLabel->setMinimumWidth(68);
        auto *bar = new QProgressBar(probabilityGroup);
        bar->setRange(0, 10000);
        bar->setValue(0);
        bar->setTextVisible(false);
        bar->setMinimumHeight(15);
        bar->setMaximumHeight(17);
        probabilityNameLabels.push_back(nameLabel);
        probabilityValueLabels.push_back(valueLabel);
        probabilityBars.push_back(bar);
        probabilityLayout->addWidget(nameLabel, i, 0);
        probabilityLayout->addWidget(valueLabel, i, 1);
        probabilityLayout->addWidget(bar, i, 2);
    }

    auto *tipGroup = new QGroupBox(QStringLiteral("辅助提示"), resultPanel);
    tipGroup->setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Expanding);
    auto *tipLayout = new QVBoxLayout(tipGroup);
    tipLayout->setContentsMargins(9, 7, 9, 7);
    riskTipLabel = new QLabel(QStringLiteral("完成辅助识别后将在此显示风险提示和复核建议。"), tipGroup);
    riskTipLabel->setWordWrap(true);
    riskTipLabel->setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Minimum);
    tipLayout->addWidget(riskTipLabel);

    modelStatusLabel = new QLabel(QStringLiteral("模型状态：初始化中"), resultPanel);
    modelStatusLabel->setObjectName(QStringLiteral("ModelStatus"));
    modelStatusLabel->setAlignment(Qt::AlignCenter);
    modelStatusLabel->setMinimumHeight(28);

    resultLayout->addWidget(summaryGroup, 3);
    resultLayout->addWidget(probabilityGroup, 4);
    resultLayout->addWidget(tipGroup, 3);
    resultLayout->addWidget(modelStatusLabel, 0);
    contentLayout->addWidget(resultPanel, 0);
}

void MainWindow::createActions()
{
    openImageAction = new QAction(QStringLiteral("打开眼底图像"), this);
    openImageAction->setShortcut(QKeySequence(QStringLiteral("Ctrl+O")));
    connect(openImageAction, &QAction::triggered, this, [this]() {
        appendLog(QStringLiteral("快捷键 Ctrl+O：打开图像。"));
        importImage();
    });

    preprocessAction = new QAction(QStringLiteral("图像预处理"), this);
    preprocessAction->setShortcut(QKeySequence(QStringLiteral("Ctrl+P")));
    connect(preprocessAction, &QAction::triggered, this, [this]() {
        appendLog(QStringLiteral("快捷键 Ctrl+P：图像预处理。"));
        preprocessImage();
    });

    classifyAction = new QAction(QStringLiteral("开始辅助识别"), this);
    classifyAction->setShortcut(QKeySequence(QStringLiteral("Ctrl+R")));
    connect(classifyAction, &QAction::triggered, this, [this]() {
        appendLog(QStringLiteral("快捷键 Ctrl+R：开始辅助识别。"));
        runClassification();
    });

    reportAction = new QAction(QStringLiteral("生成分析报告"), this);
    reportAction->setShortcut(QKeySequence(QStringLiteral("Ctrl+S")));
    connect(reportAction, &QAction::triggered, this, [this]() {
        appendLog(QStringLiteral("快捷键 Ctrl+S：生成分析报告。"));
        generateReport();
    });

    clearAction = new QAction(QStringLiteral("清空结果"), this);
    clearAction->setShortcut(QKeySequence(QStringLiteral("Ctrl+L")));
    connect(clearAction, &QAction::triggered, this, [this]() {
        appendLog(QStringLiteral("快捷键 Ctrl+L：清空结果。"));
        clearResults();
    });

    settingsAction = new QAction(QStringLiteral("设置"), this);
    settingsAction->setShortcut(QKeySequence(QStringLiteral("Ctrl+,")));
    connect(settingsAction, &QAction::triggered, this, [this]() {
        appendLog(QStringLiteral("快捷键 Ctrl+,：打开设置。"));
        openSettingsDialog();
    });

    helpAction = new QAction(QStringLiteral("使用帮助"), this);
    helpAction->setShortcut(QKeySequence(Qt::Key_F1));
    connect(helpAction, &QAction::triggered, this, [this]() {
        appendLog(QStringLiteral("快捷键 F1：打开使用帮助。"));
        showHelpDialog();
    });

    shortcutAction = new QAction(QStringLiteral("快捷键说明"), this);
    connect(shortcutAction, &QAction::triggered, this, &MainWindow::showShortcutDialog);

    aboutAction = new QAction(QStringLiteral("关于软件"), this);
    connect(aboutAction, &QAction::triggered, this, &MainWindow::showAboutDialog);

    exitAction = new QAction(QStringLiteral("退出"), this);
    exitAction->setShortcut(QKeySequence(QStringLiteral("Ctrl+Q")));
    connect(exitAction, &QAction::triggered, this, [this]() {
        appendLog(QStringLiteral("快捷键 Ctrl+Q：退出系统。"));
        requestExit();
    });

    for (QAction *action : {openImageAction, preprocessAction, classifyAction, reportAction,
                            clearAction, settingsAction, helpAction, exitAction}) {
        action->setShortcutContext(Qt::WindowShortcut);
        addAction(action);
    }
}

void MainWindow::createMenus()
{
    auto *fileMenu = menuBar()->addMenu(QStringLiteral("文件"));
    fileMenu->addAction(openImageAction);
    fileMenu->addAction(reportAction);
    recentFilesMenu = fileMenu->addMenu(QStringLiteral("最近打开"));
    fileMenu->addSeparator();
    fileMenu->addAction(exitAction);

    auto *imageMenu = menuBar()->addMenu(QStringLiteral("图像"));
    imageMenu->addAction(preprocessAction);
    imageMenu->addAction(clearAction);

    auto *analysisMenu = menuBar()->addMenu(QStringLiteral("分析"));
    analysisMenu->addAction(classifyAction);

    auto *toolsMenu = menuBar()->addMenu(QStringLiteral("工具"));
    toolsMenu->addAction(settingsAction);

    auto *helpMenu = menuBar()->addMenu(QStringLiteral("帮助"));
    helpMenu->addAction(helpAction);
    helpMenu->addAction(shortcutAction);
    helpMenu->addAction(aboutAction);
}

void MainWindow::createStatusBar()
{
    statusBar()->setSizeGripEnabled(false);
    statusBar()->showMessage(QStringLiteral("就绪"));
}

void MainWindow::initializeClassifier()
{
    const QString modelPath = appSettings.modelPath.isEmpty() ? defaultSettings().modelPath : appSettings.modelPath;
    if (classifier.initialize(modelPath, labelsPath())) {
        modelStatusLabel->setText(QStringLiteral("模型状态：已加载"));
        appendLog(QStringLiteral("模型加载成功：%1").arg(QFileInfo(modelPath).fileName()));
        setCurrentStatus(QStringLiteral("模型已加载：%1").arg(QFileInfo(modelPath).fileName()));
    } else {
        modelStatusLabel->setText(QStringLiteral("模型状态：未加载"));
        appendLog(classifier.statusMessage());
        setCurrentStatus(QStringLiteral("模型未加载"));
    }
}

void MainWindow::applyUiStyle()
{
    const int baseSize = std::clamp(appSettings.fontSize, 9, 14);
    const int resultSize = baseSize + 1;
    const bool dark = appSettings.theme == kThemeDark;

    if (dark) {
        setStyleSheet(QStringLiteral(
            "QWidget { background-color: #0F172A; color: #E2E8F0; font-family: \"Microsoft YaHei UI\", \"Microsoft YaHei\"; font-size: %1pt; font-weight: 400; }"
            "QLabel { color: #E2E8F0; background: transparent; font-weight: 400; }"
            "QLabel#SectionTitle { color: #22D3EE; font-weight: 700; padding: 2px; }"
            "QGroupBox { background-color: #1E293B; color: #E2E8F0; border: 1px solid #334155; border-radius: 10px; margin-top: 14px; padding: 12px; font-weight: 600; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 14px; padding: 0 6px; color: #F8FAFC; font-weight: 700; }"
            "QWidget#ResultPanel QGroupBox { margin-top: 12px; padding: 4px; }"
            "QWidget#ResultPanel QGroupBox::title { left: 10px; padding: 0 5px; }"
            "QGroupBox#SummaryCard { background-color: #1E293B; border: 1px solid #22D3EE; }"
            "QWidget#ImageWorkspace { background-color: #172033; border: 1px solid #334155; border-radius: 12px; }"
            "QLabel#ImageInfo { background-color: #0F172A; border: 1px solid #334155; border-radius: 7px; padding: 4px 8px; }"
            "QGroupBox#ImageCard { background-color: #1E293B; border: 1px solid #334155; border-radius: 10px; margin-top: 0; padding: 0; }"
            "QLabel#ImageCardTitle { color: #22D3EE; font-weight: 700; padding: 0 4px; }"
            "QLabel#ModelStatus { background-color: #1E293B; color: #CBD5E1; border: 1px solid #334155; border-radius: 7px; padding: 3px 8px; font-weight: 600; }"
            "QPushButton { background-color: transparent; color: #E2E8F0; border: 1px solid #475569; border-radius: 10px; padding: 9px 14px; font-weight: 600; text-align: left; }"
            "QPushButton:hover { background-color: #334155; border-color: #22D3EE; color: #FFFFFF; }"
            "QPushButton:pressed { background-color: #0E7490; border-color: #67E8F9; }"
            "QMenuBar { background-color: #1E293B; color: #E2E8F0; font-size: %1pt; font-weight: 600; border-bottom: 1px solid #334155; }"
            "QMenuBar::item { background: transparent; padding: 8px 18px; color: #E2E8F0; }"
            "QMenuBar::item:selected { background-color: #334155; color: #FFFFFF; }"
            "QMenu { background-color: #1E293B; color: #E2E8F0; border: 1px solid #334155; padding: 6px; font-size: %1pt; font-weight: 500; }"
            "QMenu::item { padding: 8px 38px 8px 24px; background-color: transparent; color: #E2E8F0; }"
            "QMenu::item:selected { background-color: #0891B2; color: #FFFFFF; }"
            "QMenu::item:disabled { color: #64748B; }"
            "QMenu::separator { height: 1px; background-color: #334155; margin: 5px 8px; }"
            "QLabel#ImageDisplay { background-color: #020617; border: 1px solid #64748B; border-radius: 8px; color: #94A3B8; }"
            "QProgressBar { border: 1px solid #334155; border-radius: 4px; background-color: #0B1220; color: #E2E8F0; text-align: center; font-weight: 600; min-height: 14px; }"
            "QProgressBar::chunk { background-color: #22D3EE; border-radius: 4px; }"
            "QPlainTextEdit, QTextEdit { background-color: #0B1220; color: #CBD5E1; border: 1px solid #334155; border-radius: 8px; font-size: %2pt; font-weight: 400; }"
            "QLineEdit, QComboBox, QSpinBox { background-color: #0B1220; color: #E2E8F0; border: 1px solid #475569; border-radius: 8px; padding: 6px 8px; }"
            "QComboBox:hover, QSpinBox:hover, QLineEdit:hover { border-color: #22D3EE; }"
            "QCheckBox { color: #E2E8F0; }"
            "QStatusBar { background-color: #1E293B; color: #94A3B8; font-weight: 500; border-top: 1px solid #334155; }"
        ).arg(baseSize).arg(std::max(10, baseSize - 1)));
    } else {
        setStyleSheet(QStringLiteral(
            "QWidget { background-color: #F1F5F9; color: #0F172A; font-family: \"Microsoft YaHei UI\", \"Microsoft YaHei\"; font-size: %1pt; font-weight: 400; }"
            "QLabel { color: #0F172A; background: transparent; font-weight: 400; }"
            "QLabel#SectionTitle { color: #0E7490; font-weight: 700; padding: 2px; }"
            "QGroupBox { background-color: #FFFFFF; color: #0F172A; border: 1px solid #E2E8F0; border-radius: 10px; margin-top: 14px; padding: 12px; font-weight: 600; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 14px; padding: 0 6px; color: #0E7490; font-weight: 700; }"
            "QWidget#ResultPanel QGroupBox { margin-top: 12px; padding: 4px; }"
            "QWidget#ResultPanel QGroupBox::title { left: 10px; padding: 0 5px; }"
            "QGroupBox#SummaryCard { background-color: #ECFEFF; border: 1px solid #0891B2; }"
            "QWidget#ImageWorkspace { background-color: #E2E8F0; border: 1px solid #CBD5E1; border-radius: 12px; }"
            "QLabel#ImageInfo { background-color: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 7px; padding: 4px 8px; }"
            "QGroupBox#ImageCard { background-color: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 10px; margin-top: 0; padding: 0; }"
            "QLabel#ImageCardTitle { color: #0E7490; font-weight: 700; padding: 0 4px; }"
            "QLabel#ModelStatus { background-color: #FFFFFF; color: #475569; border: 1px solid #CBD5E1; border-radius: 7px; padding: 3px 8px; font-weight: 600; }"
            "QPushButton { background-color: #FFFFFF; color: #0F172A; border: 1px solid #CBD5E1; border-radius: 10px; padding: 9px 14px; font-weight: 600; text-align: left; }"
            "QPushButton:hover { background-color: #ECFEFF; border-color: #0891B2; }"
            "QPushButton:pressed { background-color: #CFFAFE; border-color: #0E7490; }"
            "QMenuBar { background-color: #FFFFFF; color: #0F172A; font-size: %1pt; font-weight: 600; border-bottom: 1px solid #E2E8F0; }"
            "QMenuBar::item { background: transparent; padding: 8px 18px; color: #0F172A; }"
            "QMenuBar::item:selected { background-color: #ECFEFF; color: #0E7490; }"
            "QMenu { background-color: #FFFFFF; color: #0F172A; border: 1px solid #E2E8F0; padding: 6px; font-size: %1pt; font-weight: 500; }"
            "QMenu::item { padding: 8px 38px 8px 24px; background-color: transparent; color: #0F172A; }"
            "QMenu::item:selected { background-color: #0891B2; color: #FFFFFF; }"
            "QMenu::item:disabled { color: #94A3B8; }"
            "QMenu::separator { height: 1px; background-color: #E2E8F0; margin: 5px 8px; }"
            "QLabel#ImageDisplay { background-color: #F8FAFC; border: 1px solid #94A3B8; border-radius: 8px; color: #64748B; }"
            "QProgressBar { border: 1px solid #CBD5E1; border-radius: 4px; background-color: #E5E7EB; color: #0F172A; text-align: center; font-weight: 600; min-height: 14px; }"
            "QProgressBar::chunk { background-color: #0891B2; border-radius: 4px; }"
            "QPlainTextEdit, QTextEdit { background-color: #FFFFFF; color: #334155; border: 1px solid #E2E8F0; border-radius: 8px; font-size: %2pt; font-weight: 400; }"
            "QLineEdit, QComboBox, QSpinBox { background-color: #FFFFFF; color: #0F172A; border: 1px solid #CBD5E1; border-radius: 8px; padding: 6px 8px; }"
            "QComboBox:hover, QSpinBox:hover, QLineEdit:hover { border-color: #0891B2; }"
            "QCheckBox { color: #0F172A; }"
            "QStatusBar { background-color: #FFFFFF; color: #64748B; font-weight: 500; border-top: 1px solid #E2E8F0; }"
        ).arg(baseSize).arg(std::max(10, baseSize - 1)));
    }

    const QString textColor = dark ? QStringLiteral("#F9FAFB") : QStringLiteral("#111827");
    const QString strongColor = dark ? QStringLiteral("#FFFFFF") : QStringLiteral("#0F172A");
    if (imageInfoLabel != nullptr) {
        imageInfoLabel->setStyleSheet(QStringLiteral("font-size: %1pt; font-weight: 600; color: %2;").arg(baseSize).arg(strongColor));
    }
    if (summaryGradeLabel != nullptr) {
        applyGradeBadgeStyle(summaryGradeLabel, hasPrediction ? lastPrediction.predictedClass : -1, baseSize + 7);
    }
    for (QLabel *label : {summaryClassLabel, summaryConfidenceLabel, summaryReliabilityLabel}) {
        if (label != nullptr) {
            label->setStyleSheet(QStringLiteral("font-size: %1pt; font-weight: 600; color: %2;").arg(resultSize).arg(textColor));
        }
    }
    if (riskTipLabel != nullptr) {
        riskTipLabel->setStyleSheet(QStringLiteral("font-size: %1pt; font-weight: 500; color: %2; line-height: 150%;").arg(baseSize).arg(textColor));
    }
    updateProbabilityBars(hasPrediction ? lastPrediction.probabilities : std::vector<float>(), hasPrediction ? lastPrediction.predictedClass : -1);
}

void MainWindow::loadSettings()
{
    appSettings = defaultSettings();
    QSettings settings(QStringLiteral("RetinaAssistant"), QStringLiteral("RetinaAssistantApp"));
    appSettings.modelPath = settings.value(QStringLiteral("model/path"), appSettings.modelPath).toString();
    appSettings.reportOutputDir = settings.value(QStringLiteral("report/output_dir"), appSettings.reportOutputDir).toString();
    appSettings.inputSize = settings.value(QStringLiteral("image/input_size"), appSettings.inputSize).toInt();
    appSettings.useClahe = settings.value(QStringLiteral("image/use_clahe"), appSettings.useClahe).toBool();
    appSettings.fontSize = settings.value(QStringLiteral("ui/font_size"), appSettings.fontSize).toInt();
    appSettings.showLog = settings.value(QStringLiteral("ui/show_log"), appSettings.showLog).toBool();
    appSettings.theme = settings.value(QStringLiteral("ui/theme"), appSettings.theme).toString();
    recentFiles = settings.value(QStringLiteral("recent/files")).toStringList();

    appSettings.fontSize = std::clamp(appSettings.fontSize, 9, 14);
    if (appSettings.theme != kThemeDark) {
        appSettings.theme = kThemeLight;
    }
    if (appSettings.modelPath.trimmed().isEmpty()) {
        appSettings.modelPath = defaultSettings().modelPath;
    }
    if (appSettings.reportOutputDir.trimmed().isEmpty()) {
        appSettings.reportOutputDir = defaultSettings().reportOutputDir;
    }
    recentFiles.removeDuplicates();
    while (recentFiles.size() > 5) {
        recentFiles.removeLast();
    }
}

void MainWindow::saveSettings()
{
    QSettings settings(QStringLiteral("RetinaAssistant"), QStringLiteral("RetinaAssistantApp"));
    settings.setValue(QStringLiteral("model/path"), appSettings.modelPath);
    settings.setValue(QStringLiteral("report/output_dir"), appSettings.reportOutputDir);
    settings.setValue(QStringLiteral("image/input_size"), appSettings.inputSize);
    settings.setValue(QStringLiteral("image/use_clahe"), appSettings.useClahe);
    settings.setValue(QStringLiteral("ui/font_size"), appSettings.fontSize);
    settings.setValue(QStringLiteral("ui/show_log"), appSettings.showLog);
    settings.setValue(QStringLiteral("ui/theme"), appSettings.theme);
    settings.setValue(QStringLiteral("recent/files"), recentFiles);
    settings.sync();
}

void MainWindow::applySettings(bool reloadModel)
{
    QFont font = qApp->font();
    font.setPointSize(std::clamp(appSettings.fontSize, 9, 14));
    font.setWeight(QFont::Medium);
    font.setStyleStrategy(QFont::PreferAntialias);
    qApp->setFont(font);

    if (logTextEdit != nullptr) {
        logTextEdit->setVisible(appSettings.showLog);
    }
    reportGenerator.setOutputDirectory(appSettings.reportOutputDir);
    applyUiStyle();
    if (reloadModel) {
        initializeClassifier();
    }
}

void MainWindow::applySettingsFromDialog(const AppSettings &newSettings)
{
    const AppSettings oldSettings = appSettings;
    const QString oldModelPath = classifier.modelPath().isEmpty() ? oldSettings.modelPath : classifier.modelPath();
    appSettings = newSettings;
    appSettings.fontSize = std::clamp(appSettings.fontSize, 9, 14);
    if (appSettings.theme != kThemeDark) {
        appSettings.theme = kThemeLight;
    }
    if (appSettings.modelPath.trimmed().isEmpty()) {
        appSettings.modelPath = defaultSettings().modelPath;
    }
    if (appSettings.reportOutputDir.trimmed().isEmpty()) {
        appSettings.reportOutputDir = defaultSettings().reportOutputDir;
    }

    applySettings(false);
    const bool modelChanged = QFileInfo(appSettings.modelPath).absoluteFilePath() != QFileInfo(oldSettings.modelPath).absoluteFilePath();
    if (modelChanged) {
        if (classifier.initialize(appSettings.modelPath, labelsPath())) {
            modelStatusLabel->setText(QStringLiteral("模型状态：已加载"));
            appendLog(QStringLiteral("模型切换成功：%1").arg(appSettings.modelPath));
        } else {
            const QString failureMessage = classifier.statusMessage();
            QMessageBox::warning(this, QStringLiteral("模型加载失败"), QStringLiteral("新模型加载失败，已保留原模型。\n%1").arg(failureMessage));
            appendLog(QStringLiteral("模型切换失败：%1").arg(failureMessage));
            appSettings.modelPath = oldSettings.modelPath;
            classifier.initialize(oldModelPath, labelsPath());
        }
    }
    saveSettings();
    appendLog(QStringLiteral("设置已保存。"));
    setCurrentStatus(QStringLiteral("设置已保存"));
}

QLabel *MainWindow::createImageLabel(const QString &placeholder, QWidget *parent) const
{
    auto *label = new AspectImageLabel(placeholder, parent);
    label->setObjectName(QStringLiteral("ImageDisplay"));
    label->setAlignment(Qt::AlignCenter);
    label->setMinimumSize(150, 140);
    label->setScaledContents(false);
    label->setWordWrap(true);
    label->setMargin(1);
    return label;
}

QPushButton *MainWindow::createActionButton(const QString &text, QWidget *parent) const
{
    auto *button = new QPushButton(text, parent);
    button->setMinimumHeight(42);
    button->setMaximumHeight(46);
    button->setMinimumWidth(180);
    button->setCursor(Qt::PointingHandCursor);
    return button;
}

QLabel *MainWindow::createSectionTitle(const QString &text, QWidget *parent) const
{
    auto *label = new QLabel(text, parent);
    label->setObjectName(QStringLiteral("SectionTitle"));
    return label;
}

void MainWindow::importImage()
{
    const QString filePath = QFileDialog::getOpenFileName(
        this,
        QStringLiteral("选择眼底图像"),
        QString(),
        QStringLiteral("图像文件 (*.jpg *.jpeg *.png *.bmp)"));
    if (filePath.isEmpty()) {
        appendLog(QStringLiteral("已取消导入图像。"));
        return;
    }
    openImageFromPath(filePath, true);
}

bool MainWindow::openImageFromPath(const QString &filePath, bool addToRecent)
{
    if (!QFileInfo::exists(filePath)) {
        QMessageBox::warning(this, QStringLiteral("文件不存在"), QStringLiteral("文件不存在或已被移动：\n%1").arg(filePath));
        removeRecentFile(filePath);
        return false;
    }

    cv::Mat image = readImageFromFile(filePath);
    if (image.empty()) {
        QMessageBox::warning(this, QStringLiteral("读取失败"), QStringLiteral("图像读取失败，请检查文件格式或路径。"));
        appendLog(QStringLiteral("图像读取失败：%1").arg(filePath));
        return false;
    }

    originalImage = image.clone();
    displayPreprocessImage.release();
    modelInputImage = ImageProcessor::prepareModelInputImage(originalImage, kModelInputSize);
    originalDisplayImage = ImageProcessor::cvMatToQImage(originalImage);
    displayPreprocessDisplayImage = QImage();
    originalImagePath = filePath;
    hasPrediction = false;
    lastPrediction = PredictionResult();
    resetResultPanel();

    const QString fileName = QFileInfo(filePath).fileName();
    imageInfoLabel->setText(QStringLiteral("文件：%1").arg(breakableFileName(fileName)));
    imageInfoLabel->setToolTip(fileName);
    updateImageDisplay();
    appendLog(QStringLiteral("成功导入图像：%1").arg(filePath));
    appendLog(QStringLiteral("如需查看增强效果，请点击“图像预处理”。"));
    setCurrentStatus(QStringLiteral("已导入图像：%1").arg(QFileInfo(filePath).fileName()));
    if (addToRecent) {
        addRecentFile(filePath);
    }
    return true;
}

void MainWindow::preprocessImage()
{
    if (originalImage.empty()) {
        QMessageBox::information(this, QStringLiteral("提示"), QStringLiteral("请先导入眼底图像。"));
        appendLog(QStringLiteral("图像预处理失败：未导入图像。"));
        return;
    }

    displayPreprocessImage = ImageProcessor::preprocessForDisplay(originalImage, appSettings.useClahe);
    if (displayPreprocessImage.empty()) {
        QMessageBox::warning(this, QStringLiteral("处理失败"), QStringLiteral("图像预处理失败。"));
        appendLog(QStringLiteral("图像预处理失败：%1").arg(originalImageFileName()));
        return;
    }
    displayPreprocessDisplayImage = ImageProcessor::cvMatToQImage(displayPreprocessImage);
    if (modelInputImage.empty()) {
        modelInputImage = ImageProcessor::prepareModelInputImage(originalImage, kModelInputSize);
    }
    updateImageDisplay();
    appendLog(QStringLiteral("完成图像预处理展示：%1；模型输入保持 384 × 384。").arg(originalImageFileName()));
    setCurrentStatus(QStringLiteral("图像预处理完成"));
}

void MainWindow::runClassification()
{
    if (originalImage.empty()) {
        QMessageBox::information(this, QStringLiteral("提示"), QStringLiteral("请先导入眼底图像。"));
        appendLog(QStringLiteral("辅助识别失败：未导入图像。"));
        return;
    }
    if (!classifier.isModelAvailable()) {
        const QString message = classifier.statusMessage().isEmpty()
            ? QStringLiteral("未检测到模型文件，请检查 models/model.onnx")
            : classifier.statusMessage();
        QMessageBox::warning(this, QStringLiteral("模型未就绪"), message);
        appendLog(message);
        setCurrentStatus(QStringLiteral("模型未加载"));
        return;
    }
    if (modelInputImage.empty()) {
        modelInputImage = ImageProcessor::prepareModelInputImage(originalImage, kModelInputSize);
    }
    if (modelInputImage.empty()) {
        QMessageBox::warning(this, QStringLiteral("模型输入失败"), QStringLiteral("无法生成 384 × 384 模型输入图像。"));
        appendLog(QStringLiteral("模型输入图像生成失败：%1").arg(originalImageFileName()));
        return;
    }

    QElapsedTimer timer;
    timer.start();
    const PredictionResult result = classifier.predictModelInput(modelInputImage);
    const qint64 elapsedMs = timer.elapsed();
    if (!result.success) {
        QMessageBox::warning(this, QStringLiteral("推理失败"), result.message);
        appendLog(result.message);
        return;
    }

    lastPrediction = result;
    hasPrediction = true;
    updateResultPanel(result, elapsedMs);
    appendLog(QStringLiteral("辅助识别完成：%1，耗时 %2 ms，模型输入 384 × 384。").arg(originalImageFileName()).arg(elapsedMs));
    setCurrentStatus(QStringLiteral("辅助识别完成，预测等级：%1级").arg(result.predictedClass));
}

void MainWindow::generateReport()
{
    if (!hasPrediction) {
        QMessageBox::information(this, QStringLiteral("提示"), QStringLiteral("请先完成辅助识别。"));
        appendLog(QStringLiteral("报告生成失败：尚未完成辅助识别。"));
        return;
    }
    QString errorMessage;
    const QString reportPath = reportGenerator.generateTxtReport(buildReportData(), &errorMessage);
    if (reportPath.isEmpty()) {
        QMessageBox::warning(this, QStringLiteral("报告生成失败"), errorMessage);
        appendLog(QStringLiteral("报告生成失败：%1").arg(errorMessage));
        return;
    }
    QMessageBox::information(this, QStringLiteral("报告生成成功"), QStringLiteral("报告已保存到:\n%1").arg(reportPath));
    appendLog(QStringLiteral("报告已生成：%1").arg(reportPath));
    setCurrentStatus(QStringLiteral("报告已生成"));
}

void MainWindow::clearResults()
{
    originalImage.release();
    displayPreprocessImage.release();
    modelInputImage.release();
    originalDisplayImage = QImage();
    displayPreprocessDisplayImage = QImage();
    originalImagePath.clear();
    hasPrediction = false;
    lastPrediction = PredictionResult();

    originalImageLabel->setPixmap(QPixmap());
    originalImageLabel->setText(QStringLiteral("尚未导入眼底图像"));
    displayPreprocessImageLabel->setPixmap(QPixmap());
    displayPreprocessImageLabel->setText(QStringLiteral("尚未进行图像预处理"));
    imageInfoLabel->setText(QStringLiteral("未导入图像"));
    imageInfoLabel->setToolTip(QString());
    resetResultPanel();
    logTextEdit->setPlainText(kDisclaimer);
    appendLog(classifier.isModelAvailable() ? QStringLiteral("模型已就绪。") : classifier.statusMessage());
    setCurrentStatus(QStringLiteral("就绪"));
}

void MainWindow::openSettingsDialog()
{
    auto *dialog = new SettingsDialog(appSettings, defaultSettings(), this);
    dialog->setAttribute(Qt::WA_DeleteOnClose);
    connect(dialog, &SettingsDialog::settingsApplied, this, &MainWindow::applySettingsFromDialog);
    dialog->show();
}

void MainWindow::showHelpDialog()
{
    const QString content = QStringLiteral(
        "软件功能简介\n"
        "本软件用于导入眼底图像、进行图像预处理，并通过 ONNX 模型输出糖尿病视网膜病变五分类辅助分级结果。\n\n"
        "基本使用流程\n"
        "第一步：导入眼底图像；\n"
        "第二步：点击图像预处理；\n"
        "第三步：点击开始辅助识别；\n"
        "第四步：查看预测等级、置信度和五分类概率；\n"
        "第五步：生成分析报告。\n\n"
        "注意：界面中的原图和预处理图均按比例缩放显示；模型输入会单独统一为 384 × 384。");
    showTextDialog(QStringLiteral("使用帮助"), content, QSize(720, 520));
}

void MainWindow::showShortcutDialog()
{
    const QString content = QStringLiteral(
        "Ctrl+O：导入眼底图像\n"
        "Ctrl+P：图像预处理\n"
        "Ctrl+R：开始辅助识别\n"
        "Ctrl+S：生成分析报告\n"
        "Ctrl+L：清空结果\n"
        "Ctrl+,：打开设置\n"
        "F1：使用帮助\n"
        "Ctrl+Q：退出系统");
    showTextDialog(QStringLiteral("快捷键说明"), content, QSize(520, 360));
}

void MainWindow::showAboutDialog()
{
    const QString content = QStringLiteral(
        "软件名称：\n"
        "视网膜助手——糖尿病视网膜病变辅助分级软件\n\n"
        "版本：\n"
        "v1.0\n\n"
        "项目说明：\n"
        "本软件基于 Python 深度学习训练模型，并使用 C++/Qt 开发图形界面，通过 ONNX 模型实现眼底图像糖尿病视网膜病变辅助分级。\n\n"
        "技术路线：\n"
        "Python + PyTorch + ONNX + C++ + Qt + OpenCV + ONNX Runtime\n\n"
        "模型验证集参考指标：\n"
        "Accuracy：77.63%\n"
        "QWK：0.8761\n"
        "macro-F1：0.6387\n\n"
        "医学安全声明：本软件仅用于眼底图像分析与教学参考，结果不能替代专业医生诊断。");
    showTextDialog(QStringLiteral("关于软件"), content, QSize(700, 520));
}

void MainWindow::requestExit()
{
    close();
}

void MainWindow::displayImage(const QImage &image, QLabel *targetLabel, const QString &fallbackText)
{
    if (targetLabel == nullptr) {
        return;
    }
    if (image.isNull()) {
        targetLabel->setPixmap(QPixmap());
        targetLabel->setText(fallbackText);
        return;
    }

    QSize targetSize = targetLabel->contentsRect().size();
    if (targetSize.width() <= 4 || targetSize.height() <= 4) {
        targetSize = targetLabel->size();
    }
    targetSize -= QSize(4, 4);
    if (targetSize.width() <= 0 || targetSize.height() <= 0) {
        return;
    }
    const QPixmap pixmap = QPixmap::fromImage(image);
    targetLabel->setText(QString());
    targetLabel->setPixmap(pixmap.scaled(targetSize, Qt::KeepAspectRatio, Qt::SmoothTransformation));
}

void MainWindow::updateImageDisplay()
{
    if (originalDisplayImage.isNull() && !originalImage.empty()) {
        originalDisplayImage = ImageProcessor::cvMatToQImage(originalImage);
    }
    if (displayPreprocessDisplayImage.isNull() && !displayPreprocessImage.empty()) {
        displayPreprocessDisplayImage = ImageProcessor::cvMatToQImage(displayPreprocessImage);
    }

    if (!originalDisplayImage.isNull()) {
        displayImage(originalDisplayImage, originalImageLabel, QStringLiteral("原始图像显示失败"));
    }
    if (!displayPreprocessDisplayImage.isNull()) {
        displayImage(displayPreprocessDisplayImage, displayPreprocessImageLabel, QStringLiteral("预处理图像显示失败"));
    } else if (displayPreprocessImageLabel != nullptr) {
        displayPreprocessImageLabel->setPixmap(QPixmap());
        displayPreprocessImageLabel->setText(QStringLiteral("尚未进行图像预处理"));
    }
}

void MainWindow::appendLog(const QString &message)
{
    if (logTextEdit == nullptr || message.isEmpty()) {
        return;
    }
    const QString time = QDateTime::currentDateTime().toString(QStringLiteral("HH:mm:ss"));
    logTextEdit->appendPlainText(QStringLiteral("[%1] %2").arg(time, message));
    logTextEdit->verticalScrollBar()->setValue(logTextEdit->verticalScrollBar()->maximum());
}

void MainWindow::setCurrentStatus(const QString &message)
{
    if (statusBar() != nullptr && !message.isEmpty()) {
        statusBar()->showMessage(message);
    }
}

void MainWindow::resetResultPanel()
{
    summaryGradeLabel->setText(QStringLiteral("等待识别"));
    applyGradeBadgeStyle(summaryGradeLabel, -1, std::clamp(appSettings.fontSize, 9, 14) + 7);
    summaryClassLabel->setText(QStringLiteral("类别名称：-"));
    summaryConfidenceLabel->setText(QStringLiteral("置信度：--"));
    summaryReliabilityLabel->setText(QStringLiteral("结果可信度：--"));
    riskTipLabel->setText(QStringLiteral("完成辅助识别后将在此显示风险提示和复核建议。"));
    updateProbabilityBars({});
    modelStatusLabel->setText(classifier.isModelAvailable() ? QStringLiteral("模型状态：已加载") : QStringLiteral("模型状态：未加载"));
}

void MainWindow::updateProbabilityBars(const std::vector<float> &probabilities, int highlightedClass)
{
    const bool dark = appSettings.theme == kThemeDark;
    const QString normalColor = dark ? QStringLiteral("#F9FAFB") : QStringLiteral("#111827");
    const QString highlightColor = dark ? QStringLiteral("#FFFFFF") : QStringLiteral("#0F172A");
    const QString trackColor = dark ? QStringLiteral("#0B1220") : QStringLiteral("#E5E7EB");
    const QString trackBorder = dark ? QStringLiteral("#334155") : QStringLiteral("#CBD5E1");
    const int baseSize = std::clamp(appSettings.fontSize, 9, 14);
    for (int i = 0; i < static_cast<int>(probabilityBars.size()); ++i) {
        const double probability = i < static_cast<int>(probabilities.size())
            ? probabilityAt(probabilities, i)
            : 0.0;
        const bool isHighlighted = i == highlightedClass;
        probabilityNameLabels[static_cast<size_t>(i)]->setText(
            isHighlighted ? QStringLiteral("▶ %1").arg(shortClassNameForGrade(i)) : shortClassNameForGrade(i));
        probabilityNameLabels[static_cast<size_t>(i)]->setStyleSheet(
            QStringLiteral("font-size: %1pt; font-weight: %2; color: %3;")
                .arg(baseSize)
                .arg(isHighlighted ? 700 : 500)
                .arg(isHighlighted ? highlightColor : normalColor));
        probabilityValueLabels[static_cast<size_t>(i)]->setText(percentText(probability));
        probabilityValueLabels[static_cast<size_t>(i)]->setStyleSheet(
            QStringLiteral("font-size: %1pt; font-weight: %2; color: %3;")
                .arg(baseSize)
                .arg(isHighlighted ? 700 : 500)
                .arg(isHighlighted ? riskColorForGrade(i) : normalColor));
        // 每条概率条用对应等级的风险色，未命中行略降透明感以突出预测等级。
        probabilityBars[static_cast<size_t>(i)]->setStyleSheet(
            QStringLiteral("QProgressBar { border: 1px solid %1; border-radius: 4px; background-color: %2;"
                           " min-height: 14px; max-height: 16px; }"
                           "QProgressBar::chunk { background-color: %3; border-radius: 3px; }")
                .arg(trackBorder, trackColor, riskColorForGrade(i)));
        probabilityBars[static_cast<size_t>(i)]->setValue(static_cast<int>(probability * 10000.0));
    }
}

void MainWindow::updateResultPanel(const PredictionResult &result, qint64 elapsedMs)
{
    Q_UNUSED(elapsedMs);
    const QString className = classNameForGrade(result.predictedClass);
    summaryGradeLabel->setText(QStringLiteral("%1 级　%2").arg(result.predictedClass).arg(shortClassNameForGrade(result.predictedClass)));
    applyGradeBadgeStyle(summaryGradeLabel, result.predictedClass, std::clamp(appSettings.fontSize, 9, 14) + 7);
    summaryClassLabel->setText(QStringLiteral("类别名称：%1").arg(className));
    summaryConfidenceLabel->setText(QStringLiteral("置信度：%1").arg(percentText(result.confidence)));
    summaryReliabilityLabel->setText(QStringLiteral("结果可信度：%1").arg(compactConfidenceLevelText(result.confidence)));
    riskTipLabel->setText(compactRiskTipText(result));
    modelStatusLabel->setText(QStringLiteral("模型状态：已加载"));
    updateProbabilityBars(result.probabilities, result.predictedClass);
}

void MainWindow::addRecentFile(const QString &filePath)
{
    const QString path = normalizedPath(filePath);
    if (path.isEmpty()) {
        return;
    }
    recentFiles.removeAll(path);
    recentFiles.prepend(path);
    while (recentFiles.size() > 5) {
        recentFiles.removeLast();
    }
    saveSettings();
    updateRecentFilesMenu();
}

void MainWindow::removeRecentFile(const QString &filePath)
{
    recentFiles.removeAll(normalizedPath(filePath));
    recentFiles.removeAll(filePath);
    saveSettings();
    updateRecentFilesMenu();
}

void MainWindow::updateRecentFilesMenu()
{
    if (recentFilesMenu == nullptr) {
        return;
    }
    recentFilesMenu->clear();
    if (recentFiles.isEmpty()) {
        auto *emptyAction = recentFilesMenu->addAction(QStringLiteral("无最近文件"));
        emptyAction->setEnabled(false);
        return;
    }
    for (const QString &filePath : recentFiles) {
        QString displayText = QFileInfo(filePath).fileName();
        if (displayText.isEmpty()) {
            displayText = filePath;
        }
        auto *action = recentFilesMenu->addAction(displayText);
        action->setData(filePath);
        action->setToolTip(filePath);
        connect(action, &QAction::triggered, this, &MainWindow::openRecentFile);
    }
}

void MainWindow::openRecentFile()
{
    auto *action = qobject_cast<QAction *>(sender());
    if (action == nullptr) {
        return;
    }
    const QString filePath = action->data().toString();
    if (!QFileInfo::exists(filePath)) {
        QMessageBox::warning(this, QStringLiteral("文件不存在"), QStringLiteral("最近文件不存在，已从列表中移除：\n%1").arg(filePath));
        appendLog(QStringLiteral("最近文件不存在，已移除：%1").arg(filePath));
        removeRecentFile(filePath);
        return;
    }
    appendLog(QStringLiteral("从最近打开中加载图像：%1").arg(filePath));
    openImageFromPath(filePath, true);
}

bool MainWindow::confirmExit()
{
    const QMessageBox::StandardButton result = QMessageBox::question(
        this,
        QStringLiteral("退出确认"),
        QStringLiteral("确定要退出视网膜助手吗？"),
        QMessageBox::Ok | QMessageBox::Cancel,
        QMessageBox::Cancel);
    return result == QMessageBox::Ok;
}

void MainWindow::showTextDialog(const QString &title, const QString &content, const QSize &size)
{
    auto *dialog = new QDialog(this);
    dialog->setAttribute(Qt::WA_DeleteOnClose);
    dialog->setWindowTitle(title);
    dialog->resize(size);
    auto *layout = new QVBoxLayout(dialog);
    auto *textEdit = new QTextEdit(dialog);
    textEdit->setReadOnly(true);
    textEdit->setPlainText(content);
    auto *closeButton = new QPushButton(QStringLiteral("关闭"), dialog);
    closeButton->setFixedWidth(96);
    auto *buttonLayout = new QHBoxLayout();
    buttonLayout->addStretch();
    buttonLayout->addWidget(closeButton);
    layout->addWidget(textEdit);
    layout->addLayout(buttonLayout);
    connect(closeButton, &QPushButton::clicked, dialog, &QDialog::close);
    dialog->show();
}

AppSettings MainWindow::defaultSettings() const
{
    const QDir projectRoot = findProjectRoot();
    AppSettings defaults;
    defaults.modelPath = QDir::toNativeSeparators(projectRoot.filePath(QStringLiteral("models/model.onnx")));
    defaults.reportOutputDir = QDir::toNativeSeparators(projectRoot.filePath(QStringLiteral("output/reports")));
    defaults.inputSize = kModelInputSize;
    defaults.useClahe = true;
    defaults.fontSize = 11;
    defaults.showLog = true;
    defaults.theme = kThemeLight;
    return defaults;
}

QString MainWindow::labelsPath() const
{
    return findProjectRoot().filePath(QStringLiteral("models/labels.json"));
}

QString MainWindow::originalImageSizeText() const
{
    if (originalImage.empty()) {
        return QStringLiteral("未导入");
    }
    return QStringLiteral("%1 × %2").arg(originalImage.cols).arg(originalImage.rows);
}

QString MainWindow::originalImageFileName() const
{
    return originalImagePath.isEmpty() ? QStringLiteral("未导入") : QFileInfo(originalImagePath).fileName();
}

QString MainWindow::confidenceLevelText(double confidence) const
{
    if (confidence >= 0.80) {
        return QStringLiteral("较高");
    }
    if (confidence >= 0.50) {
        return QStringLiteral("中等，建议结合人工阅片进一步复核");
    }
    return QStringLiteral("较低，建议检查图像质量或重新导入清晰眼底图像");
}

QString MainWindow::compactConfidenceLevelText(double confidence) const
{
    if (confidence >= 0.80) {
        return QStringLiteral("较高");
    }
    if (confidence >= 0.50) {
        return QStringLiteral("中等");
    }
    return QStringLiteral("较低");
}

QString MainWindow::riskTipText(int predictedClass) const
{
    switch (predictedClass) {
    case 0:
        return QStringLiteral("当前图像未见明显糖尿病视网膜病变特征，建议结合常规眼底检查结果定期复查。");
    case 1:
        return QStringLiteral("当前结果提示存在轻度糖尿病视网膜病变风险，建议结合临床情况和眼科医生阅片结果进一步复核。");
    case 2:
        return QStringLiteral("当前结果提示存在中度糖尿病视网膜病变风险，建议由专业眼科医生进一步评估。");
    case 3:
        return QStringLiteral("当前结果提示存在重度糖尿病视网膜病变风险，建议尽快进行专业眼科检查和人工复核。");
    case 4:
        return QStringLiteral("当前结果提示存在增殖性糖尿病视网膜病变风险，建议尽快由眼科医生进一步复核和处理。");
    default:
        return QStringLiteral("当前辅助识别结果异常，建议重新导入图像并复核。");
    }
}

QString MainWindow::uncertaintyTipText(const PredictionResult &result) const
{
    const int topClass = result.predictedClass;
    const double maxProbability = probabilityAt(result.probabilities, topClass);
    const int secondClass = secondHighestProbabilityClass(result.probabilities, topClass);
    const double secondProbability = probabilityAt(result.probabilities, secondClass);

    QStringList tips;
    if (maxProbability < 0.50) {
        tips << QStringLiteral("当前结果置信度较低，建议检查图像质量或重新导入清晰眼底图像。");
    }
    if (secondProbability >= 0.25) {
        tips << QStringLiteral("模型在相近等级之间存在一定不确定性，建议结合人工阅片进一步复核。");
    }
    return tips.join(QStringLiteral("\n"));
}

QString MainWindow::combinedRiskTipText(const PredictionResult &result) const
{
    const QString baseTip = riskTipText(result.predictedClass);
    const QString uncertaintyTip = uncertaintyTipText(result);
    if (uncertaintyTip.isEmpty()) {
        return baseTip;
    }
    return QStringLiteral("%1\n%2").arg(baseTip, uncertaintyTip);
}

QString MainWindow::compactRiskTipText(const PredictionResult &result) const
{
    QString tip = riskTipText(result.predictedClass);
    const int secondClass = secondHighestProbabilityClass(result.probabilities, result.predictedClass);
    const double secondProbability = probabilityAt(result.probabilities, secondClass);
    if (result.confidence < 0.50) {
        tip += QStringLiteral("\n提示：置信度较低，请检查图像质量并人工复核。");
    } else if (secondProbability >= 0.25) {
        tip += QStringLiteral("\n提示：相邻等级概率接近，建议人工复核。");
    }
    return tip;
}

QString MainWindow::classNameForGrade(int grade) const
{
    const QStringList names = {
        QStringLiteral("无明显糖尿病视网膜病变"),
        QStringLiteral("轻度糖尿病视网膜病变"),
        QStringLiteral("中度糖尿病视网膜病变"),
        QStringLiteral("重度糖尿病视网膜病变"),
        QStringLiteral("增殖性糖尿病视网膜病变"),
    };
    return grade >= 0 && grade < names.size() ? names[grade] : QStringLiteral("未知类别");
}

QString MainWindow::shortClassNameForGrade(int grade) const
{
    const QStringList names = {
        QStringLiteral("无明显DR"),
        QStringLiteral("轻度DR"),
        QStringLiteral("中度DR"),
        QStringLiteral("重度DR"),
        QStringLiteral("增殖性DR"),
    };
    return grade >= 0 && grade < names.size() ? names[grade] : QStringLiteral("未知DR");
}

QString MainWindow::probabilityClassText(int grade, double probability) const
{
    if (grade < 0) {
        return QStringLiteral("--");
    }
    return QStringLiteral("%1级 %2：%3").arg(grade).arg(classNameForGrade(grade)).arg(percentText(probability));
}

QString MainWindow::modelFileName() const
{
    const QString path = classifier.modelPath().isEmpty() ? appSettings.modelPath : classifier.modelPath();
    return path.isEmpty() ? QStringLiteral("model.onnx") : QFileInfo(path).fileName();
}

ReportData MainWindow::buildReportData() const
{
    ReportData data;
    data.imageFileName = originalImageFileName();
    data.imagePath = originalImagePath;
    data.imageSize = originalImageSizeText();
    data.modelFileName = modelFileName();
    data.modelStatus = classifier.isModelAvailable() ? QStringLiteral("已加载") : QStringLiteral("未加载");
    data.modelInputSize = QStringLiteral("%1 × %1").arg(kModelInputSize);
    data.imageSizeNote = QStringLiteral("模型输入图像会被统一缩放到 384 × 384，不代表原始图像尺寸被修改。");
    data.predictedGrade = QStringLiteral("%1级").arg(lastPrediction.predictedClass);
    data.className = classNameForGrade(lastPrediction.predictedClass);
    data.confidence = percentText(lastPrediction.confidence);
    data.confidenceLevel = confidenceLevelText(lastPrediction.confidence);
    const int topClass = highestProbabilityClass(lastPrediction.probabilities);
    const int secondClass = secondHighestProbabilityClass(lastPrediction.probabilities, topClass);
    data.topProbabilityClass = probabilityClassText(topClass, probabilityAt(lastPrediction.probabilities, topClass));
    data.secondProbabilityClass = probabilityClassText(secondClass, probabilityAt(lastPrediction.probabilities, secondClass));
    data.riskTip = combinedRiskTipText(lastPrediction);
    data.probabilities = lastPrediction.probabilities;
    return data;
}
