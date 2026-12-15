#pragma once

#include <memory>
#include <opencv2/core.hpp>
#include <string>

namespace tesseract {
class TessBaseAPI;
}

namespace alpr {

struct OcrConfig {
    std::string tessdataDir = "../tessdata/tessdata";
    std::string language = "tha+eng";
    int pageSegMode = 6; // PSM_SINGLE_BLOCK handles 2-line Thai plates better than single-line.
    int targetWidth = 320;
    int borderPaddingPx = 12;
    bool useOtsuThreshold = true;
    bool tryGrayFallback = true;
    double fallbackConfThreshold = 0.45;
};

struct OcrResult {
    bool ok = false;
    std::string rawText;
    std::string normalizedText;
    double confidence = 0.0; // Normalized [0.0, 1.0].
    cv::Mat preprocessedImage;
    std::string errorMessage;
};

class PlateOcr {
public:
    PlateOcr();
    ~PlateOcr();

    PlateOcr(const PlateOcr&) = delete;
    PlateOcr& operator=(const PlateOcr&) = delete;

    bool init(const OcrConfig& cfg = {});
    bool isInitialized() const;
    std::string version() const;

    // Preprocesses a cropped plate image (grayscale, upscale, denoise, CLAHE, optional Otsu, border).
    static cv::Mat preprocessPlate(const cv::Mat& plateImage,
                                   const OcrConfig& cfg,
                                   bool applyOtsu);

    // Cleans UTF-8 OCR output while preserving Thai multibyte sequences and alphanumeric chars.
    static std::string normalizePlateText(const std::string& utf8Text);

    // Runs OCR on a cropped plate image, optionally retrying without Otsu when confidence is low.
    OcrResult read(const cv::Mat& plateImage);

private:
    OcrResult runSinglePass(const cv::Mat& gray8u) const;

    OcrConfig cfg_;
    std::unique_ptr<tesseract::TessBaseAPI> api_;
    bool initialized_ = false;
};

} // namespace alpr
