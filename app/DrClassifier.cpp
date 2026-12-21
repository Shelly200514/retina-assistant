#include "DrClassifier.h"

#include <QDir>
#include <QFileInfo>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "ImageProcessor.h"

namespace
{
#ifdef _WIN32
std::wstring toOrtPath(const QString &path)
{
    return path.toStdWString();
}
#else
std::string toOrtPath(const QString &path)
{
    return path.toStdString();
}
#endif
}

bool DrClassifier::initialize(const QString &modelPath, const QString &labelsPath)
{
    modelAvailable = false;
    loadedModelPath.clear();
    lastStatusMessage.clear();
    inputNameStorage.clear();
    outputNameStorage.clear();
    inputNames.clear();
    outputNames.clear();
    session.reset();
    env.reset();

    const QFileInfo modelInfo(modelPath);
    const QFileInfo dataInfo(modelInfo.dir().filePath(modelInfo.fileName() + QStringLiteral(".data")));

    if (!modelInfo.exists()) {
        lastStatusMessage = QStringLiteral("未检测到模型文件，请检查：%1").arg(modelPath);
        return false;
    }

    if (!dataInfo.exists()) {
        lastStatusMessage = QStringLiteral("未检测到 ONNX 外部权重文件，请检查：%1").arg(dataInfo.absoluteFilePath());
        return false;
    }

    try {
        loadLabels(labelsPath);

        env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "RetinaAssistant");
        sessionOptions.SetIntraOpNumThreads(1);
        sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

        const auto ortModelPath = toOrtPath(modelInfo.absoluteFilePath());
        session = std::make_unique<Ort::Session>(*env, ortModelPath.c_str(), sessionOptions);

        Ort::AllocatorWithDefaultOptions allocator;
        const size_t inputCount = session->GetInputCount();
        const size_t outputCount = session->GetOutputCount();
        if (inputCount < 1 || outputCount < 1) {
            throw std::runtime_error("ONNX model must have at least one input and one output");
        }

        for (size_t i = 0; i < inputCount; ++i) {
            auto name = session->GetInputNameAllocated(i, allocator);
            inputNameStorage.emplace_back(name.get());
        }
        for (size_t i = 0; i < outputCount; ++i) {
            auto name = session->GetOutputNameAllocated(i, allocator);
            outputNameStorage.emplace_back(name.get());
        }
        for (const std::string &name : inputNameStorage) {
            inputNames.push_back(name.c_str());
        }
        for (const std::string &name : outputNameStorage) {
            outputNames.push_back(name.c_str());
        }

        loadedModelPath = modelInfo.absoluteFilePath();
        modelAvailable = true;
        lastStatusMessage = QStringLiteral("模型加载成功：%1").arg(loadedModelPath);
        return true;
    } catch (const std::exception &exc) {
        session.reset();
        env.reset();
        lastStatusMessage = QStringLiteral("模型初始化失败：%1").arg(QString::fromLocal8Bit(exc.what()));
        return false;
    }
}

bool DrClassifier::isModelAvailable() const
{
    return modelAvailable && session != nullptr;
}

PredictionResult DrClassifier::predict(const cv::Mat &image) const
{
    PredictionResult result;

    if (!isModelAvailable()) {
        result.message = lastStatusMessage.isEmpty()
            ? QStringLiteral("模型尚未加载，请检查 model.onnx 和 model.onnx.data。")
            : lastStatusMessage;
        return result;
    }

    if (image.empty()) {
        result.message = QStringLiteral("请先导入眼底图像。");
        return result;
    }

    try {
        std::vector<float> inputTensor = ImageProcessor::preprocessForOnnx(image, inputSize);
        std::array<int64_t, 4> inputShape = {1, 3, inputSize, inputSize};
        Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value inputValue = Ort::Value::CreateTensor<float>(
            memoryInfo,
            inputTensor.data(),
            inputTensor.size(),
            inputShape.data(),
            inputShape.size());

        auto outputs = session->Run(
            Ort::RunOptions{nullptr},
            inputNames.data(),
            &inputValue,
            1,
            outputNames.data(),
            1);

        if (outputs.empty() || !outputs[0].IsTensor()) {
            throw std::runtime_error("model output is empty or not a tensor");
        }

        const float *logits = outputs[0].GetTensorData<float>();
        const auto shapeInfo = outputs[0].GetTensorTypeAndShapeInfo();
        const std::vector<int64_t> outputShape = shapeInfo.GetShape();
        size_t outputCount = shapeInfo.GetElementCount();
        if (!outputShape.empty() && outputShape.back() > 0) {
            outputCount = static_cast<size_t>(outputShape.back());
        }
        outputCount = std::min(outputCount, static_cast<size_t>(numClasses));

        result.probabilities = softmax(logits, outputCount);
        const auto maxIt = std::max_element(result.probabilities.begin(), result.probabilities.end());
        result.predictedClass = static_cast<int>(std::distance(result.probabilities.begin(), maxIt));
        result.confidence = maxIt == result.probabilities.end() ? 0.0 : static_cast<double>(*maxIt);
        result.className = result.predictedClass >= 0 && result.predictedClass < static_cast<int>(classNames.size())
            ? classNames[static_cast<size_t>(result.predictedClass)]
            : QStringLiteral("Grade %1").arg(result.predictedClass);
        result.message = QStringLiteral("模型推理完成");
        result.success = true;
    } catch (const std::exception &exc) {
        result.message = QStringLiteral("模型推理失败：%1").arg(QString::fromLocal8Bit(exc.what()));
    }

    return result;
}

PredictionResult DrClassifier::predictModelInput(const cv::Mat &modelInputImage) const
{
    PredictionResult result;

    if (!isModelAvailable()) {
        result.message = lastStatusMessage.isEmpty()
            ? QStringLiteral("模型尚未加载，请检查 model.onnx 和 model.onnx.data。")
            : lastStatusMessage;
        return result;
    }

    if (modelInputImage.empty()) {
        result.message = QStringLiteral("模型输入图像为空，请先导入眼底图像。");
        return result;
    }

    try {
        std::vector<float> inputTensor = ImageProcessor::preprocessModelInputForOnnx(modelInputImage, inputSize);
        std::array<int64_t, 4> inputShape = {1, 3, inputSize, inputSize};
        Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value inputValue = Ort::Value::CreateTensor<float>(
            memoryInfo,
            inputTensor.data(),
            inputTensor.size(),
            inputShape.data(),
            inputShape.size());

        auto outputs = session->Run(
            Ort::RunOptions{nullptr},
            inputNames.data(),
            &inputValue,
            1,
            outputNames.data(),
            1);

        if (outputs.empty() || !outputs[0].IsTensor()) {
            throw std::runtime_error("model output is empty or not a tensor");
        }

        const float *logits = outputs[0].GetTensorData<float>();
        const auto shapeInfo = outputs[0].GetTensorTypeAndShapeInfo();
        const std::vector<int64_t> outputShape = shapeInfo.GetShape();
        size_t outputCount = shapeInfo.GetElementCount();
        if (!outputShape.empty() && outputShape.back() > 0) {
            outputCount = static_cast<size_t>(outputShape.back());
        }
        outputCount = std::min(outputCount, static_cast<size_t>(numClasses));

        result.probabilities = softmax(logits, outputCount);
        const auto maxIt = std::max_element(result.probabilities.begin(), result.probabilities.end());
        result.predictedClass = static_cast<int>(std::distance(result.probabilities.begin(), maxIt));
        result.confidence = maxIt == result.probabilities.end() ? 0.0 : static_cast<double>(*maxIt);
        result.className = result.predictedClass >= 0 && result.predictedClass < static_cast<int>(classNames.size())
            ? classNames[static_cast<size_t>(result.predictedClass)]
            : QStringLiteral("Grade %1").arg(result.predictedClass);
        result.message = QStringLiteral("模型推理完成");
        result.success = true;
    } catch (const std::exception &exc) {
        result.message = QStringLiteral("模型推理失败：%1").arg(QString::fromLocal8Bit(exc.what()));
    }

    return result;
}

QString DrClassifier::statusMessage() const
{
    return lastStatusMessage;
}

QString DrClassifier::modelPath() const
{
    return loadedModelPath;
}

void DrClassifier::loadLabels(const QString &labelsPath)
{
    Q_UNUSED(labelsPath);

    classNames = {
        QStringLiteral("无明显糖尿病视网膜病变"),
        QStringLiteral("轻度糖尿病视网膜病变"),
        QStringLiteral("中度糖尿病视网膜病变"),
        QStringLiteral("重度糖尿病视网膜病变"),
        QStringLiteral("增殖性糖尿病视网膜病变"),
    };
}

std::vector<float> DrClassifier::softmax(const float *logits, size_t count) const
{
    if (logits == nullptr || count == 0) {
        return {};
    }

    float maxLogit = logits[0];
    for (size_t i = 1; i < count; ++i) {
        maxLogit = std::max(maxLogit, logits[i]);
    }

    std::vector<float> probabilities(count);
    double sum = 0.0;
    for (size_t i = 0; i < count; ++i) {
        probabilities[i] = std::exp(logits[i] - maxLogit);
        sum += probabilities[i];
    }

    if (sum <= 0.0) {
        return probabilities;
    }

    for (float &value : probabilities) {
        value = static_cast<float>(value / sum);
    }
    return probabilities;
}
