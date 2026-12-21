#include "ImageProcessor.h"

#include <algorithm>
#include <array>
#include <stdexcept>

QImage ImageProcessor::cvMatToQImage(const cv::Mat &mat)
{
    if (mat.empty()) {
        return QImage();
    }

    if (mat.type() == CV_8UC1) {
        QImage image(mat.data, mat.cols, mat.rows, static_cast<int>(mat.step), QImage::Format_Grayscale8);
        return image.copy();
    }

    if (mat.type() == CV_8UC3) {
        cv::Mat rgb;
        cv::cvtColor(mat, rgb, cv::COLOR_BGR2RGB);
        QImage image(rgb.data, rgb.cols, rgb.rows, static_cast<int>(rgb.step), QImage::Format_RGB888);
        return image.copy();
    }

    if (mat.type() == CV_8UC4) {
        QImage image(mat.data, mat.cols, mat.rows, static_cast<int>(mat.step), QImage::Format_ARGB32);
        return image.copy();
    }

    cv::Mat converted;
    mat.convertTo(converted, CV_8U);
    return cvMatToQImage(converted);
}

cv::Mat ImageProcessor::preprocessForDisplay(const cv::Mat &input, int maxWidth, int maxHeight)
{
    return preprocessForDisplay(input, true, maxWidth, maxHeight);
}

cv::Mat ImageProcessor::preprocessForDisplay(const cv::Mat &input, bool useClahe, int maxWidth, int maxHeight)
{
    if (input.empty()) {
        return cv::Mat();
    }

    cv::Mat cropped = cropFundusRegion(input, 10);
    cv::Mat resized = cropped.clone();
    const double widthScale = static_cast<double>(maxWidth) / std::max(1, cropped.cols);
    const double heightScale = static_cast<double>(maxHeight) / std::max(1, cropped.rows);
    const double scale = std::min({1.0, widthScale, heightScale});

    if (scale < 1.0) {
        cv::resize(cropped, resized, cv::Size(), scale, scale, cv::INTER_AREA);
    }

    if (!useClahe) {
        cv::Mat adjusted;
        resized.convertTo(adjusted, -1, 1.06, 3.0);
        return adjusted;
    }

    cv::Mat lab;
    cv::cvtColor(resized, lab, cv::COLOR_BGR2Lab);

    std::vector<cv::Mat> channels;
    cv::split(lab, channels);

    if (!channels.empty()) {
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.0, cv::Size(8, 8));
        clahe->apply(channels[0], channels[0]);
        cv::merge(channels, lab);

        cv::Mat enhanced;
        cv::cvtColor(lab, enhanced, cv::COLOR_Lab2BGR);
        return enhanced;
    }

    cv::Mat enhanced;
    resized.convertTo(enhanced, -1, 1.08, 4.0);
    return enhanced;
}

cv::Mat ImageProcessor::prepareModelInputImage(const cv::Mat &input, int imageSize)
{
    if (input.empty()) {
        return cv::Mat();
    }

    cv::Mat bgr;
    if (input.channels() == 1) {
        cv::cvtColor(input, bgr, cv::COLOR_GRAY2BGR);
    } else if (input.channels() == 4) {
        cv::cvtColor(input, bgr, cv::COLOR_BGRA2BGR);
    } else {
        bgr = input;
    }

    cv::Mat cropped = cropFundusRegion(bgr, 10);
    cv::Mat modelInput;
    cv::resize(cropped, modelInput, cv::Size(imageSize, imageSize), 0, 0, cv::INTER_LINEAR);
    return modelInput;
}

cv::Mat ImageProcessor::cropFundusRegion(const cv::Mat &input, int threshold)
{
    if (input.empty()) {
        return cv::Mat();
    }

    cv::Mat gray;
    if (input.channels() == 1) {
        gray = input;
    } else {
        cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);
    }

    const int width = gray.cols;
    const int height = gray.rows;

    int y1 = 0;
    while (y1 < height && cv::mean(gray.row(y1))[0] < threshold) {
        ++y1;
    }

    int y2 = height - 1;
    while (y2 > y1 && cv::mean(gray.row(y2))[0] < threshold) {
        --y2;
    }

    int x1 = 0;
    while (x1 < width && cv::mean(gray.col(x1))[0] < threshold) {
        ++x1;
    }

    int x2 = width - 1;
    while (x2 > x1 && cv::mean(gray.col(x2))[0] < threshold) {
        --x2;
    }

    if (x2 <= x1 || y2 <= y1) {
        return input.clone();
    }

    const cv::Rect roi(x1, y1, x2 - x1, y2 - y1);
    return input(roi).clone();
}

std::vector<float> ImageProcessor::preprocessForOnnx(const cv::Mat &input, int imageSize)
{
    if (input.empty()) {
        throw std::runtime_error("input image is empty");
    }

    return preprocessModelInputForOnnx(prepareModelInputImage(input, imageSize), imageSize);
}

std::vector<float> ImageProcessor::preprocessModelInputForOnnx(const cv::Mat &modelInputImage, int imageSize)
{
    if (modelInputImage.empty()) {
        throw std::runtime_error("model input image is empty");
    }

    cv::Mat resized;
    if (modelInputImage.cols == imageSize && modelInputImage.rows == imageSize) {
        resized = modelInputImage;
    } else {
        cv::resize(modelInputImage, resized, cv::Size(imageSize, imageSize), 0, 0, cv::INTER_LINEAR);
    }

    cv::Mat rgb;
    if (resized.channels() == 1) {
        cv::cvtColor(resized, rgb, cv::COLOR_GRAY2RGB);
    } else if (resized.channels() == 4) {
        cv::cvtColor(resized, rgb, cv::COLOR_BGRA2RGB);
    } else {
        cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    }

    cv::Mat normalized;
    rgb.convertTo(normalized, CV_32FC3, 1.0 / 255.0);

    const std::array<float, 3> mean = {0.485f, 0.456f, 0.406f};
    const std::array<float, 3> std = {0.229f, 0.224f, 0.225f};
    std::vector<float> tensor(static_cast<size_t>(3 * imageSize * imageSize));

    for (int y = 0; y < imageSize; ++y) {
        const auto *row = normalized.ptr<cv::Vec3f>(y);
        for (int x = 0; x < imageSize; ++x) {
            for (int c = 0; c < 3; ++c) {
                const size_t index = static_cast<size_t>(c * imageSize * imageSize + y * imageSize + x);
                tensor[index] = (row[x][c] - mean[c]) / std[c];
            }
        }
    }

    return tensor;
}
