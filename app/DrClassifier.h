#ifndef DRCLASSIFIER_H
#define DRCLASSIFIER_H

#include <QString>

#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>

#include <memory>
#include <string>
#include <vector>

struct PredictionResult
{
    int predictedClass = -1;
    double confidence = 0.0;
    QString className;
    QString message;
    std::vector<float> probabilities;
    bool success = false;
};

class DrClassifier
{
public:
    bool initialize(const QString &modelPath, const QString &labelsPath);
    bool isModelAvailable() const;
    PredictionResult predict(const cv::Mat &image) const;
    PredictionResult predictModelInput(const cv::Mat &modelInputImage) const;
    QString statusMessage() const;
    QString modelPath() const;

private:
    void loadLabels(const QString &labelsPath);
    std::vector<float> softmax(const float *logits, size_t count) const;

    std::unique_ptr<Ort::Env> env;
    std::unique_ptr<Ort::Session> session;
    Ort::SessionOptions sessionOptions;

    std::vector<std::string> inputNameStorage;
    std::vector<std::string> outputNameStorage;
    std::vector<const char *> inputNames;
    std::vector<const char *> outputNames;
    std::vector<QString> classNames;

    QString loadedModelPath;
    QString lastStatusMessage;
    bool modelAvailable = false;
    int inputSize = 384;
    int numClasses = 5;
};

#endif // DRCLASSIFIER_H
