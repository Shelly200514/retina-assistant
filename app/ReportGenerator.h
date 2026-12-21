#ifndef REPORTGENERATOR_H
#define REPORTGENERATOR_H

#include <QString>

#include <vector>

struct ReportData
{
    QString imageFileName;
    QString imagePath;
    QString imageSize;
    QString modelFileName;
    QString modelStatus;
    QString modelInputSize;
    QString imageSizeNote;
    QString predictedGrade;
    QString className;
    QString confidence;
    QString confidenceLevel;
    QString topProbabilityClass;
    QString secondProbabilityClass;
    QString riskTip;
    std::vector<float> probabilities;
};

class ReportGenerator
{
public:
    void setOutputDirectory(const QString &directory);
    QString generateTxtReport(const ReportData &data, QString *errorMessage = nullptr) const;

private:
    QString outputDirectory;
};

#endif // REPORTGENERATOR_H
