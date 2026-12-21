#ifndef IMAGEPROCESSOR_H
#define IMAGEPROCESSOR_H

#include <QImage>

#include <opencv2/opencv.hpp>

#include <vector>

class ImageProcessor
{
public:
    static QImage cvMatToQImage(const cv::Mat &mat);
    static cv::Mat preprocessForDisplay(const cv::Mat &input, int maxWidth = 900, int maxHeight = 700);
    static cv::Mat preprocessForDisplay(const cv::Mat &input, bool useClahe, int maxWidth = 900, int maxHeight = 700);
    static cv::Mat prepareModelInputImage(const cv::Mat &input, int imageSize = 384);
    static cv::Mat cropFundusRegion(const cv::Mat &input, int threshold = 10);
    static std::vector<float> preprocessForOnnx(const cv::Mat &input, int imageSize = 384);
    static std::vector<float> preprocessModelInputForOnnx(const cv::Mat &modelInputImage, int imageSize = 384);
};

#endif // IMAGEPROCESSOR_H
