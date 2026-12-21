#include "ReportGenerator.h"

#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QStringConverter>
#include <QStringList>
#include <QTextStream>

#include <algorithm>

namespace
{
const QString kDisclaimer = QStringLiteral("医学安全声明：本软件仅用于眼底图像分析与教学参考，结果不能替代专业医生诊断。");

const QStringList kClassNames = {
    QStringLiteral("无明显糖尿病视网膜病变"),
    QStringLiteral("轻度糖尿病视网膜病变"),
    QStringLiteral("中度糖尿病视网膜病变"),
    QStringLiteral("重度糖尿病视网膜病变"),
    QStringLiteral("增殖性糖尿病视网膜病变"),
};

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

QString percentText(float probability)
{
    const double value = std::clamp(static_cast<double>(probability), 0.0, 1.0);
    return QStringLiteral("%1%").arg(value * 100.0, 0, 'f', 2);
}
}

void ReportGenerator::setOutputDirectory(const QString &directory)
{
    outputDirectory = directory;
}

QString ReportGenerator::generateTxtReport(const ReportData &data, QString *errorMessage) const
{
    const QString defaultOutputDir = findProjectRoot().filePath(QStringLiteral("output/reports"));
    const QString targetDirPath = outputDirectory.trimmed().isEmpty() ? defaultOutputDir : outputDirectory;
    QDir targetDir(targetDirPath);
    if (!targetDir.exists() && !targetDir.mkpath(QStringLiteral("."))) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("无法创建报告输出目录：%1").arg(targetDirPath);
        }
        return QString();
    }

    const QDateTime now = QDateTime::currentDateTime();
    const QString timestamp = now.toString(QStringLiteral("yyyyMMdd_HHmmss"));
    const QString filePath = targetDir.filePath(QStringLiteral("report_%1.txt").arg(timestamp));

    QFile file(filePath);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text)) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("无法写入报告文件：%1").arg(filePath);
        }
        return QString();
    }

    QTextStream stream(&file);
    stream.setEncoding(QStringConverter::Utf8);

    stream << QStringLiteral("视网膜助手——糖尿病视网膜病变辅助分级软件\n");
    stream << QStringLiteral("====================================================\n\n");

    stream << QStringLiteral("一、图像信息\n");
    stream << QStringLiteral("图像文件名：") << data.imageFileName << "\n";
    stream << QStringLiteral("图像路径：") << data.imagePath << "\n";
    stream << QStringLiteral("原始图像尺寸：") << data.imageSize << "\n";
    stream << QStringLiteral("模型输入尺寸：") << data.modelInputSize << "\n";
    stream << QStringLiteral("尺寸说明：") << data.imageSizeNote << "\n";
    stream << QStringLiteral("分析时间：") << now.toString(QStringLiteral("yyyy-MM-dd HH:mm:ss")) << "\n\n";

    stream << QStringLiteral("二、模型信息\n");
    stream << QStringLiteral("模型文件：") << data.modelFileName << "\n";
    stream << QStringLiteral("模型状态：") << data.modelStatus << "\n";
    stream << QStringLiteral("模型输入尺寸：") << data.modelInputSize << "\n\n";

    stream << QStringLiteral("三、辅助识别结果\n");
    stream << QStringLiteral("预测等级：") << data.predictedGrade << "\n";
    stream << QStringLiteral("中文类别名称：") << data.className << "\n";
    stream << QStringLiteral("置信度：") << data.confidence << "\n";
    stream << QStringLiteral("结果可信度：") << data.confidenceLevel << "\n";
    stream << QStringLiteral("最高概率类别：") << data.topProbabilityClass << "\n";
    stream << QStringLiteral("第二高概率类别及概率：") << data.secondProbabilityClass << "\n\n";

    stream << QStringLiteral("四、五分类概率\n");
    for (int i = 0; i < kClassNames.size(); ++i) {
        const float probability = i < static_cast<int>(data.probabilities.size())
            ? data.probabilities[static_cast<size_t>(i)]
            : 0.0f;
        stream << i << QStringLiteral("级 ") << kClassNames[i] << QStringLiteral("：") << percentText(probability) << "\n";
    }
    stream << "\n";

    stream << QStringLiteral("五、辅助提示\n");
    stream << data.riskTip << "\n\n";

    stream << QStringLiteral("六、当前模型验证集参考指标\n");
    stream << QStringLiteral("Accuracy：77.63%\n");
    stream << QStringLiteral("QWK：0.8761\n");
    stream << QStringLiteral("macro-F1：0.6387\n");
    stream << QStringLiteral("说明：上述指标为当前模型在验证集上的参考指标，不代表临床准确率。\n\n");

    stream << QStringLiteral("七、医学安全声明\n");
    stream << kDisclaimer << "\n";

    return QDir::toNativeSeparators(filePath);
}
