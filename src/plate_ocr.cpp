#include "plate_ocr.hpp"

#include <algorithm>
#include <cctype>
#include <opencv2/imgproc.hpp>
#include <tesseract/baseapi.h>

namespace alpr {

PlateOcr::PlateOcr() : api_(std::make_unique<tesseract::TessBaseAPI>()) {}

PlateOcr::~PlateOcr() {
    if (api_ && initialized_) {
        api_->End();
    }
}

bool PlateOcr::init(const OcrConfig& cfg) {
    cfg_ = cfg;
    if (initialized_) {
        api_->End();
        initialized_ = false;
    }

    const char* dataPath = cfg_.tessdataDir.empty() ? nullptr : cfg_.tessdataDir.c_str();
    if (api_->Init(dataPath, cfg_.language.c_str()) != 0) {
        return false;
    }

    api_->SetPageSegMode(static_cast<tesseract::PageSegMode>(cfg_.pageSegMode));
    api_->SetVariable("user_defined_dpi", "300");
    initialized_ = true;
    return true;
}

bool PlateOcr::isInitialized() const {
    return initialized_;
}

std::string PlateOcr::version() const {
    const char* ver = tesseract::TessBaseAPI::Version();
    return ver ? std::string(ver) : std::string("unknown");
}

cv::Mat PlateOcr::preprocessPlate(const cv::Mat& plateImage,
                                  const OcrConfig& cfg,
                                  bool applyOtsu) {
    if (plateImage.empty()) {
        return {};
    }

    cv::Mat gray;
    if (plateImage.channels() == 3) {
        cv::cvtColor(plateImage, gray, cv::COLOR_BGR2GRAY);
    } else if (plateImage.channels() == 4) {
        cv::cvtColor(plateImage, gray, cv::COLOR_BGRA2GRAY);
    } else {
        gray = plateImage.clone();
    }

    if (cfg.targetWidth > 0 && gray.cols < cfg.targetWidth) {
        const double scale = static_cast<double>(cfg.targetWidth) / static_cast<double>(gray.cols);
        const int targetHeight = std::max(1, static_cast<int>(gray.rows * scale));
        cv::resize(gray, gray, cv::Size(cfg.targetWidth, targetHeight), 0.0, 0.0, cv::INTER_CUBIC);
    }

    cv::Mat denoised;
    cv::GaussianBlur(gray, denoised, cv::Size(3, 3), 0.0);

    auto clahe = cv::createCLAHE(2.0, cv::Size(8, 8));
    cv::Mat enhanced;
    clahe->apply(denoised, enhanced);

    cv::Mat prepared = enhanced;
    if (applyOtsu) {
        cv::Mat binary;
        cv::threshold(enhanced, binary, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        prepared = binary;
    }

    if (cfg.borderPaddingPx > 0) {
        cv::Mat bordered;
        cv::copyMakeBorder(prepared, bordered,
                           cfg.borderPaddingPx, cfg.borderPaddingPx,
                           cfg.borderPaddingPx, cfg.borderPaddingPx,
                           cv::BORDER_CONSTANT, cv::Scalar(255));
        return bordered;
    }
    return prepared;
}

std::string PlateOcr::normalizePlateText(const std::string& utf8Text) {
    std::string cleaned;
    cleaned.reserve(utf8Text.size());

    bool lastWasSpace = true;
    for (unsigned char ch : utf8Text) {
        if (ch < 0x80) {
            // Keep ASCII letters, digits, hyphens, and collapse whitespace.
            if (std::isalnum(ch) || ch == '-') {
                cleaned.push_back(static_cast<char>(std::toupper(ch)));
                lastWasSpace = false;
            } else if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
                if (!lastWasSpace) {
                    cleaned.push_back(' ');
                    lastWasSpace = true;
                }
            }
        } else {
            // Preserve UTF-8 multibyte sequences (Thai script).
            cleaned.push_back(static_cast<char>(ch));
            lastWasSpace = false;
        }
    }

    while (!cleaned.empty() && cleaned.back() == ' ') {
        cleaned.pop_back();
    }
    return cleaned;
}

OcrResult PlateOcr::runSinglePass(const cv::Mat& gray8u) const {
    OcrResult res;
    if (!initialized_ || gray8u.empty() || gray8u.type() != CV_8UC1) {
        res.errorMessage = "OCR engine not initialized or invalid grayscale image.";
        return res;
    }

    api_->SetImage(gray8u.data,
                   gray8u.cols,
                   gray8u.rows,
                   1,
                   static_cast<int>(gray8u.step));

    char* rawPtr = api_->GetUTF8Text();
    if (rawPtr != nullptr) {
        res.rawText = rawPtr;
        delete[] rawPtr;
    }

    const int meanConf = api_->MeanTextConf();
    res.confidence = std::clamp(static_cast<double>(meanConf) / 100.0, 0.0, 1.0);
    res.normalizedText = normalizePlateText(res.rawText);
    res.preprocessedImage = gray8u.clone();
    res.ok = true;
    return res;
}

OcrResult PlateOcr::read(const cv::Mat& plateImage) {
    if (!initialized_) {
        OcrResult err;
        err.errorMessage = "PlateOcr is not initialized.";
        return err;
    }
    if (plateImage.empty()) {
        OcrResult err;
        err.errorMessage = "Plate image is empty.";
        return err;
    }

    const cv::Mat primaryPrep = preprocessPlate(plateImage, cfg_, cfg_.useOtsuThreshold);
    OcrResult primary = runSinglePass(primaryPrep);

    if (cfg_.useOtsuThreshold && cfg_.tryGrayFallback &&
        (primary.normalizedText.empty() || primary.confidence < cfg_.fallbackConfThreshold)) {
        const cv::Mat grayPrep = preprocessPlate(plateImage, cfg_, false);
        OcrResult fallback = runSinglePass(grayPrep);
        const bool fallbackBetter =
            (!fallback.normalizedText.empty() && primary.normalizedText.empty()) ||
            (!fallback.normalizedText.empty() && fallback.confidence > primary.confidence);
        if (fallbackBetter) {
            return fallback;
        }
    }

    return primary;
}

} // namespace alpr
