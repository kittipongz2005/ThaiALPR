#include "plate_ocr.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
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
    const size_t n = utf8Text.size();
    for (size_t i = 0; i < n;) {
        const unsigned char b0 = static_cast<unsigned char>(utf8Text[i]);
        if (b0 < 0x80) {
            // Keep ASCII uppercase letters, digits, and collapse whitespace.
            if (std::isalnum(b0)) {
                cleaned.push_back(static_cast<char>(std::toupper(b0)));
                lastWasSpace = false;
            } else if (b0 == ' ' || b0 == '\t' || b0 == '\n' || b0 == '\r' || b0 == '-') {
                if (!lastWasSpace) {
                    cleaned.push_back(' ');
                    lastWasSpace = true;
                }
            }
            ++i;
            continue;
        }

        // Decode UTF-8 sequence length and keep only Thai script (U+0E00..U+0E7F).
        size_t seqLen = 1;
        uint32_t codepoint = 0;
        if ((b0 & 0xE0) == 0xC0 && i + 1 < n) {
            seqLen = 2;
            codepoint = ((b0 & 0x1F) << 6) |
                        (static_cast<unsigned char>(utf8Text[i + 1]) & 0x3F);
        } else if ((b0 & 0xF0) == 0xE0 && i + 2 < n) {
            seqLen = 3;
            codepoint = ((b0 & 0x0F) << 12) |
                        ((static_cast<unsigned char>(utf8Text[i + 1]) & 0x3F) << 6) |
                        (static_cast<unsigned char>(utf8Text[i + 2]) & 0x3F);
        } else if ((b0 & 0xF8) == 0xF0 && i + 3 < n) {
            seqLen = 4;
            codepoint = 0x10000;
        }

        if (codepoint >= 0x0E00 && codepoint <= 0x0E7F) {
            for (size_t k = 0; k < seqLen; ++k) {
                cleaned.push_back(utf8Text[i + k]);
            }
            lastWasSpace = false;
        } else if (!lastWasSpace) {
            cleaned.push_back(' ');
            lastWasSpace = true;
        }
        i += seqLen;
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
