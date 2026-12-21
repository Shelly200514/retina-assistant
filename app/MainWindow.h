#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include <QAction>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QImage>
#include <QLabel>
#include <QMainWindow>
#include <QMenu>
#include <QPlainTextEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QStringList>

#include <opencv2/opencv.hpp>

#include "DrClassifier.h"
#include "ReportGenerator.h"
#include "SettingsDialog.h"

class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    explicit MainWindow(QWidget *parent = nullptr);

protected:
    void resizeEvent(QResizeEvent *event) override;
    void closeEvent(QCloseEvent *event) override;

private slots:
    void importImage();
    void preprocessImage();
    void runClassification();
    void generateReport();
    void clearResults();
    void openSettingsDialog();
    void showHelpDialog();
    void showShortcutDialog();
    void showAboutDialog();
    void requestExit();

private:
    void setupUi();
    void setupButtonPanel(QHBoxLayout *contentLayout, QWidget *parent);
    void setupImagePanel(QHBoxLayout *contentLayout, QWidget *parent);
    void setupResultPanel(QHBoxLayout *contentLayout, QWidget *parent);
    void createActions();
    void createMenus();
    void createStatusBar();
    void initializeClassifier();
    void applyUiStyle();
    void loadSettings();
    void saveSettings();
    void applySettings(bool reloadModel);
    void applySettingsFromDialog(const AppSettings &newSettings);

    QLabel *createImageLabel(const QString &placeholder, QWidget *parent) const;
    QPushButton *createActionButton(const QString &text, QWidget *parent) const;
    QLabel *createSectionTitle(const QString &text, QWidget *parent) const;

    bool openImageFromPath(const QString &filePath, bool addToRecent);
    void displayImage(const QImage &image, QLabel *targetLabel, const QString &fallbackText);
    void updateImageDisplay();
    void appendLog(const QString &message);
    void setCurrentStatus(const QString &message);
    void resetResultPanel();
    void updateProbabilityBars(const std::vector<float> &probabilities, int highlightedClass = -1);
    void updateResultPanel(const PredictionResult &result, qint64 elapsedMs);
    void addRecentFile(const QString &filePath);
    void removeRecentFile(const QString &filePath);
    void updateRecentFilesMenu();
    void openRecentFile();
    bool confirmExit();
    void showTextDialog(const QString &title, const QString &content, const QSize &size);

    AppSettings defaultSettings() const;
    QString labelsPath() const;
    QString originalImageSizeText() const;
    QString originalImageFileName() const;
    QString confidenceLevelText(double confidence) const;
    QString compactConfidenceLevelText(double confidence) const;
    QString riskTipText(int predictedClass) const;
    QString uncertaintyTipText(const PredictionResult &result) const;
    QString combinedRiskTipText(const PredictionResult &result) const;
    QString compactRiskTipText(const PredictionResult &result) const;
    QString classNameForGrade(int grade) const;
    QString shortClassNameForGrade(int grade) const;
    QString probabilityClassText(int grade, double probability) const;
    QString modelFileName() const;
    ReportData buildReportData() const;

    QAction *openImageAction = nullptr;
    QAction *preprocessAction = nullptr;
    QAction *classifyAction = nullptr;
    QAction *reportAction = nullptr;
    QAction *clearAction = nullptr;
    QAction *settingsAction = nullptr;
    QAction *helpAction = nullptr;
    QAction *shortcutAction = nullptr;
    QAction *aboutAction = nullptr;
    QAction *exitAction = nullptr;
    QMenu *recentFilesMenu = nullptr;

    QLabel *originalImageLabel = nullptr;
    QLabel *displayPreprocessImageLabel = nullptr;
    QLabel *imageInfoLabel = nullptr;
    QLabel *summaryGradeLabel = nullptr;
    QLabel *summaryClassLabel = nullptr;
    QLabel *summaryConfidenceLabel = nullptr;
    QLabel *summaryReliabilityLabel = nullptr;
    QLabel *riskTipLabel = nullptr;
    QLabel *modelStatusLabel = nullptr;
    QPlainTextEdit *logTextEdit = nullptr;
    std::vector<QLabel *> probabilityNameLabels;
    std::vector<QLabel *> probabilityValueLabels;
    std::vector<QProgressBar *> probabilityBars;

    cv::Mat originalImage;
    cv::Mat displayPreprocessImage;
    cv::Mat modelInputImage;
    QImage originalDisplayImage;
    QImage displayPreprocessDisplayImage;
    QString originalImagePath;
    PredictionResult lastPrediction;
    bool hasPrediction = false;

    AppSettings appSettings;
    QStringList recentFiles;
    bool isClosingConfirmed = false;

    DrClassifier classifier;
    ReportGenerator reportGenerator;
};

#endif // MAINWINDOW_H

