#include "plate_detector.hpp"
#include "plate_ocr.hpp"
#include "plate_tracker.hpp"
#include "reporter.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace fs = std::filesystem;

namespace {

struct CliOptions {
    std::string inputPath;
    std::string cascadePath = "models/plate_cascade.xml";
    std::string tessdataDir = "../tessdata/tessdata";
    std::string lang = "tha+eng";
    std::string outDir = "reports/latest";
    std::string saveVisPath;
    int psm = 6;
    int maxFrames = 0; // 0 = process entire video
    int ocrEvery = 5;
    int frameStep = 1;
    int maxResizeWidth = 1280;
    bool noGui = false;
    bool noOcr = false;
    alpr::DetectorConfig detCfg;
    alpr::TrackerConfig trkCfg;
    CliOptions() {
        detCfg.minNeighbors = 6;
        trkCfg.minHitsToConfirm = 3;
    }
};

void printUsage() {
    std::cout
        << "ThaiALPR v0.2.0\n"
        << "Usage:\n"
        << "  thai_alpr --version\n"
        << "  thai_alpr --help\n\n"
        << "  thai_alpr --image --input <img_path> [options]\n"
        << "  thai_alpr --batch --input <dir_path> [options]\n"
        << "  thai_alpr --video --input <video_path_or_cam_idx> [options]\n\n"
        << "Common options:\n"
        << "  --cascade <xml>       Haar cascade path (default: models/plate_cascade.xml)\n"
        << "  --tessdata <dir>      Tesseract tessdata dir (default: ../tessdata/tessdata)\n"
        << "  --lang <codes>        OCR languages (default: tha+eng)\n"
        << "  --psm <N>             Tesseract page seg mode (default: 6)\n"
        << "  --out-dir <dir>       Output folder for crops, CSV, HTML (default: reports/latest)\n"
        << "  --save-vis <path>     Save annotated visualization image\n"
        << "  --no-gui              Disable OpenCV display windows\n"
        << "  --no-ocr              Run detection/tracking only\n"
        << "  --scale <F>           Cascade scaleFactor (default: 1.1)\n"
        << "  --neighbors <N>       Cascade minNeighbors (default: 6)\n"
        << "  --min-w <N> --min-h <N> --max-w <N> --max-h <N>\n"
        << "  --resize-w <N>        Downscale frames wider than N (default: 1280, 0=off)\n\n"
        << "Video options:\n"
        << "  --max-frames <N>      Stop after N frames (0=all)\n"
        << "  --frame-step <N>      Process every Nth frame (default: 1)\n"
        << "  --ocr-every <N>       Run OCR on each active track every N hits (default: 5)\n"
        << "  --min-hits <N>        Minimum hits to confirm a track (default: 3)\n";
}

bool nextArg(int argc, char** argv, int& idx, std::string& out) {
    if (idx + 1 >= argc) {
        return false;
    }
    out = argv[++idx];
    return true;
}

CliOptions parseOptions(int argc, char** argv) {
    CliOptions opts;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        std::string val;
        if (arg == "--input" && nextArg(argc, argv, i, opts.inputPath)) {
        } else if (arg == "--cascade" && nextArg(argc, argv, i, opts.cascadePath)) {
        } else if (arg == "--tessdata" && nextArg(argc, argv, i, opts.tessdataDir)) {
        } else if (arg == "--lang" && nextArg(argc, argv, i, opts.lang)) {
        } else if (arg == "--out-dir" && nextArg(argc, argv, i, opts.outDir)) {
        } else if (arg == "--save-vis" && nextArg(argc, argv, i, opts.saveVisPath)) {
        } else if (arg == "--psm" && nextArg(argc, argv, i, val)) {
            opts.psm = std::stoi(val);
        } else if (arg == "--max-frames" && nextArg(argc, argv, i, val)) {
            opts.maxFrames = std::stoi(val);
        } else if (arg == "--ocr-every" && nextArg(argc, argv, i, val)) {
            opts.ocrEvery = std::max(1, std::stoi(val));
        } else if (arg == "--frame-step" && nextArg(argc, argv, i, val)) {
            opts.frameStep = std::max(1, std::stoi(val));
        } else if (arg == "--min-hits" && nextArg(argc, argv, i, val)) {
            opts.trkCfg.minHitsToConfirm = std::max(1, std::stoi(val));
        } else if (arg == "--resize-w" && nextArg(argc, argv, i, val)) {
            opts.maxResizeWidth = std::max(0, std::stoi(val));
        } else if (arg == "--scale" && nextArg(argc, argv, i, val)) {
            opts.detCfg.scaleFactor = std::stod(val);
        } else if (arg == "--neighbors" && nextArg(argc, argv, i, val)) {
            opts.detCfg.minNeighbors = std::stoi(val);
        } else if (arg == "--min-w" && nextArg(argc, argv, i, val)) {
            opts.detCfg.minSize.width = std::stoi(val);
        } else if (arg == "--min-h" && nextArg(argc, argv, i, val)) {
            opts.detCfg.minSize.height = std::stoi(val);
        } else if (arg == "--max-w" && nextArg(argc, argv, i, val)) {
            opts.detCfg.maxSize.width = std::stoi(val);
        } else if (arg == "--max-h" && nextArg(argc, argv, i, val)) {
            opts.detCfg.maxSize.height = std::stoi(val);
        } else if (arg == "--no-gui") {
            opts.noGui = true;
        } else if (arg == "--no-ocr") {
            opts.noOcr = true;
        }
    }
    return opts;
}

std::string pathToUtf8(const fs::path& path) {
    const auto u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

// Reads image via std::ifstream + cv::imdecode so Unicode (Thai) filenames work on Windows.
cv::Mat readImageUnicodeSafe(const fs::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        return {};
    }
    const auto size = file.tellg();
    if (size <= 0) {
        return {};
    }
    std::vector<uchar> buffer(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(buffer.data()), size)) {
        return {};
    }
    return cv::imdecode(buffer, cv::IMREAD_COLOR);
}

bool isImageExtension(const fs::path& path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp";
}

cv::Mat maybeDownscale(const cv::Mat& frame, int maxWidth) {
    if (frame.empty() || maxWidth <= 0 || frame.cols <= maxWidth) {
        return frame;
    }
    const double scale = static_cast<double>(maxWidth) / static_cast<double>(frame.cols);
    const int newHeight = std::max(1, static_cast<int>(frame.rows * scale));
    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(maxWidth, newHeight), 0.0, 0.0, cv::INTER_AREA);
    return resized;
}

bool initEngines(const CliOptions& opts, alpr::PlateDetector& detector, alpr::PlateOcr& ocr) {
    if (!detector.load(opts.cascadePath)) {
        std::cerr << "Error: failed to load cascade XML: " << opts.cascadePath << "\n";
        return false;
    }

    if (!opts.noOcr) {
        alpr::OcrConfig ocrCfg;
        ocrCfg.tessdataDir = opts.tessdataDir;
        ocrCfg.language = opts.lang;
        ocrCfg.pageSegMode = opts.psm;
        if (!ocr.init(ocrCfg)) {
            std::cerr << "Error: failed to initialize Tesseract (tessdata="
                      << opts.tessdataDir << ", lang=" << opts.lang << ")\n";
            return false;
        }
    }
    return true;
}

void writeReports(const std::string& outDir,
                  const std::string& title,
                  const std::vector<alpr::ReportRecord>& records) {
    const std::string csvPath = (fs::path(outDir) / "report.csv").string();
    const std::string htmlPath = (fs::path(outDir) / "report.html").string();
    if (alpr::writeCsvReport(csvPath, records)) {
        std::cout << "Saved CSV  : " << csvPath << "\n";
    }
    if (alpr::writeHtmlReport(htmlPath, title, records)) {
        std::cout << "Saved HTML : " << htmlPath << "\n";
    }
}

int runImage(const CliOptions& opts) {
    if (opts.inputPath.empty()) {
        std::cerr << "Error: --image requires --input <path>.\n";
        return 1;
    }

    alpr::PlateDetector detector;
    alpr::PlateOcr ocr;
    if (!initEngines(opts, detector, ocr)) {
        return 1;
    }

    const fs::path inPath = fs::u8path(opts.inputPath);
    cv::Mat raw = readImageUnicodeSafe(inPath);
    if (raw.empty()) {
        std::cerr << "Error: could not read image: " << opts.inputPath << "\n";
        return 1;
    }

    cv::Mat frame = maybeDownscale(raw, opts.maxResizeWidth);
    const auto detections = detector.detect(frame, opts.detCfg);
    std::cout << "Image: " << pathToUtf8(inPath.filename())
              << " (" << frame.cols << "x" << frame.rows << ") -> "
              << detections.size() << " plate candidate(s)\n";

    const fs::path platesDir = fs::path(opts.outDir) / "plates";
    fs::create_directories(platesDir);

    cv::Mat vis = frame.clone();
    std::vector<alpr::ReportRecord> records;

    for (size_t i = 0; i < detections.size(); ++i) {
        const auto& det = detections[i];
        const cv::Mat crop = alpr::PlateDetector::cropPlate(frame, det.bbox, opts.detCfg.cropPaddingPx);
        const std::string cropFile = "plate_" + std::to_string(i + 1) + ".jpg";
        const std::string cropFull = (platesDir / cropFile).string();
        if (!crop.empty()) {
            cv::imwrite(cropFull, crop);
        }

        alpr::ReportRecord rec;
        rec.id = static_cast<int>(i + 1);
        rec.source = pathToUtf8(inPath.filename());
        rec.hitCount = 1;
        rec.cropRelativePath = "plates/" + cropFile;

        if (!opts.noOcr && !crop.empty()) {
            const auto ocrRes = ocr.read(crop);
            rec.plateText = ocrRes.normalizedText;
            rec.confidence = ocrRes.confidence;
            rec.ocrReads = 1;
            std::cout << "  [#" << rec.id << "] bbox=" << det.bbox
                      << " conf=" << std::fixed << std::setprecision(1)
                      << (rec.confidence * 100.0) << "% text=\""
                      << rec.plateText << "\"\n";
        } else {
            std::cout << "  [#" << rec.id << "] bbox=" << det.bbox << "\n";
        }

        records.push_back(std::move(rec));

        cv::rectangle(vis, det.bbox, cv::Scalar(0, 255, 0), 2);
        cv::putText(vis, "Plate #" + std::to_string(i + 1),
                    cv::Point(det.bbox.x, std::max(18, det.bbox.y - 6)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
    }

    if (!opts.saveVisPath.empty()) {
        const fs::path visPath(opts.saveVisPath);
        if (visPath.has_parent_path()) {
            fs::create_directories(visPath.parent_path());
        }
        cv::imwrite(opts.saveVisPath, vis);
        std::cout << "Saved Vis  : " << opts.saveVisPath << "\n";
    }

    writeReports(opts.outDir, "ThaiALPR Image Report - " + pathToUtf8(inPath.filename()), records);

    if (!opts.noGui) {
        cv::imshow("ThaiALPR - Image", vis);
        cv::waitKey(0);
    }
    return 0;
}

int runBatch(const CliOptions& opts) {
    if (opts.inputPath.empty()) {
        std::cerr << "Error: --batch requires --input <dir>.\n";
        return 1;
    }

    const fs::path dirPath = fs::u8path(opts.inputPath);
    if (!fs::exists(dirPath) || !fs::is_directory(dirPath)) {
        std::cerr << "Error: directory not found: " << opts.inputPath << "\n";
        return 1;
    }

    alpr::PlateDetector detector;
    alpr::PlateOcr ocr;
    if (!initEngines(opts, detector, ocr)) {
        return 1;
    }

    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(dirPath)) {
        if (entry.is_regular_file() && isImageExtension(entry.path())) {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());

    if (files.empty()) {
        std::cerr << "Error: no images found in " << opts.inputPath << "\n";
        return 1;
    }

    const fs::path platesDir = fs::path(opts.outDir) / "plates";
    fs::create_directories(platesDir);

    std::vector<alpr::ReportRecord> records;
    int imagesWithPlates = 0;
    int totalDetections = 0;
    int nextId = 1;

    for (const auto& file : files) {
        const std::string name = pathToUtf8(file.filename());
        cv::Mat raw = readImageUnicodeSafe(file);
        if (raw.empty()) {
            std::cerr << "Warning: failed to read " << name << "\n";
            continue;
        }

        cv::Mat frame = maybeDownscale(raw, opts.maxResizeWidth);
        const auto detections = detector.detect(frame, opts.detCfg);
        if (!detections.empty()) {
            ++imagesWithPlates;
        }
        totalDetections += static_cast<int>(detections.size());

        std::cout << name << " -> " << detections.size() << " plate(s)\n";

        for (const auto& det : detections) {
            const cv::Mat crop = alpr::PlateDetector::cropPlate(frame, det.bbox, opts.detCfg.cropPaddingPx);
            const std::string cropFile = "plate_" + std::to_string(nextId) + ".jpg";
            if (!crop.empty()) {
                cv::imwrite((platesDir / cropFile).string(), crop);
            }

            alpr::ReportRecord rec;
            rec.id = nextId++;
            rec.source = name;
            rec.hitCount = 1;
            rec.cropRelativePath = "plates/" + cropFile;

            if (!opts.noOcr && !crop.empty()) {
                const auto ocrRes = ocr.read(crop);
                rec.plateText = ocrRes.normalizedText;
                rec.confidence = ocrRes.confidence;
                rec.ocrReads = 1;
                std::cout << "  [#" << rec.id << "] conf=" << std::fixed << std::setprecision(1)
                          << (rec.confidence * 100.0) << "% \"" << rec.plateText << "\"\n";
            }
            records.push_back(std::move(rec));
        }
    }

    std::cout << "\nBatch summary: " << imagesWithPlates << "/" << files.size()
              << " images had detections (" << totalDetections << " total boxes)\n";
    writeReports(opts.outDir, "ThaiALPR Batch Report", records);
    return 0;
}

int runVideo(const CliOptions& opts) {
    if (opts.inputPath.empty()) {
        std::cerr << "Error: --video requires --input <video_path_or_cam_idx>.\n";
        return 1;
    }

    alpr::PlateDetector detector;
    alpr::PlateOcr ocr;
    if (!initEngines(opts, detector, ocr)) {
        return 1;
    }

    cv::VideoCapture cap;
    bool isCamera = (opts.inputPath.size() == 1 &&
                     std::isdigit(static_cast<unsigned char>(opts.inputPath[0])));
    if (isCamera) {
        cap.open(opts.inputPath[0] - '0');
    } else {
        cap.open(opts.inputPath);
    }

    if (!cap.isOpened()) {
        std::cerr << "Error: could not open video source: " << opts.inputPath << "\n";
        return 1;
    }

    alpr::PlateTracker tracker(opts.trkCfg);
    const std::string sourceName = isCamera ? ("camera:" + opts.inputPath)
                                            : pathToUtf8(fs::u8path(opts.inputPath).filename());

    cv::Mat rawFrame;
    cv::Mat lastVis;
    int frameIdx = 0;
    int processedFrames = 0;
    int totalBoxes = 0;
    bool savedSnapshot = false;

    const auto startTime = std::chrono::steady_clock::now();

    while (cap.read(rawFrame)) {
        ++frameIdx;
        if ((frameIdx - 1) % opts.frameStep != 0) {
            continue;
        }

        ++processedFrames;
        cv::Mat frame = maybeDownscale(rawFrame, opts.maxResizeWidth);
        const auto detections = detector.detect(frame, opts.detCfg);
        totalBoxes += static_cast<int>(detections.size());

        const auto& active = tracker.update(frameIdx, frame, detections);

        if (!opts.noOcr) {
            for (const auto& track : active) {
                const bool shouldRead = (track.missingFrames == 0) &&
                                        (track.hitCount == 1 || (track.hitCount % opts.ocrEvery == 0));
                if (!shouldRead) {
                    continue;
                }
                const cv::Mat crop = alpr::PlateDetector::cropPlate(frame, track.bbox, opts.detCfg.cropPaddingPx);
                if (crop.empty()) {
                    continue;
                }
                const auto ocrRes = ocr.read(crop);
                if (ocrRes.ok && !ocrRes.normalizedText.empty()) {
                    tracker.addOcrObservation(track.id, ocrRes.normalizedText, ocrRes.confidence);
                }
            }
        }

        cv::Mat vis = frame.clone();
        tracker.drawTracks(vis);

        const auto now = std::chrono::steady_clock::now();
        const double elapsedSec = std::max(0.001, std::chrono::duration<double>(now - startTime).count());
        const double fps = static_cast<double>(processedFrames) / elapsedSec;

        std::ostringstream hud;
        hud << "Frame " << frameIdx
            << " | Active: " << active.size()
            << " | Confirmed: " << tracker.allConfirmedTracks().size()
            << " | " << std::fixed << std::setprecision(1) << fps << " FPS";
        cv::rectangle(vis, cv::Point(0, 0), cv::Point(vis.cols, 36), cv::Scalar(15, 23, 42), cv::FILLED);
        cv::putText(vis, hud.str(), cv::Point(12, 24),
                    cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(248, 250, 252), 2, cv::LINE_AA);

        bool hasStrongTrack = false;
        for (const auto& track : active) {
            if (track.confirmed && track.hitCount >= 6 && track.missingFrames == 0) {
                hasStrongTrack = true;
                break;
            }
        }
        if (!opts.saveVisPath.empty() && !savedSnapshot && hasStrongTrack) {
            const fs::path visPath(opts.saveVisPath);
            if (visPath.has_parent_path()) {
                fs::create_directories(visPath.parent_path());
            }
            cv::imwrite(opts.saveVisPath, vis);
            savedSnapshot = true;
        }
        lastVis = vis;

        if (!opts.noGui) {
            cv::imshow("ThaiALPR - Video", vis);
            if (cv::waitKey(1) == 27) {
                break;
            }
        }

        if (opts.maxFrames > 0 && processedFrames >= opts.maxFrames) {
            break;
        }
    }

    if (!opts.saveVisPath.empty() && !savedSnapshot && !lastVis.empty()) {
        const fs::path visPath(opts.saveVisPath);
        if (visPath.has_parent_path()) {
            fs::create_directories(visPath.parent_path());
        }
        cv::imwrite(opts.saveVisPath, lastVis);
    }

    tracker.flushAll();
    const auto confirmed = tracker.allConfirmedTracks();

    const fs::path platesDir = fs::path(opts.outDir) / "plates";
    fs::create_directories(platesDir);

    std::vector<alpr::ReportRecord> records;
    records.reserve(confirmed.size());

    for (const auto& track : confirmed) {
        std::string cropRel;
        if (!track.bestPlateCrop.empty()) {
            const std::string cropFile = "track_" + std::to_string(track.id) + ".jpg";
            cv::imwrite((platesDir / cropFile).string(), track.bestPlateCrop);
            cropRel = "plates/" + cropFile;
        }

        // Run a final OCR pass on the sharpest crop if no confident text was captured yet.
        std::string finalText = track.bestText;
        double finalConf = track.bestConfidence;
        int ocrReads = track.ocrReads;
        if (!opts.noOcr && !track.bestPlateCrop.empty() && (finalText.empty() || finalConf < 0.5)) {
            const auto ocrRes = ocr.read(track.bestPlateCrop);
            if (ocrRes.ok && !ocrRes.normalizedText.empty() &&
                (finalText.empty() || ocrRes.confidence > finalConf)) {
                finalText = ocrRes.normalizedText;
                finalConf = ocrRes.confidence;
                ++ocrReads;
            }
        }

        alpr::ReportRecord rec;
        rec.id = track.id;
        rec.source = sourceName;
        rec.plateText = finalText;
        rec.confidence = finalConf;
        rec.firstFrame = track.firstFrame;
        rec.lastFrame = track.lastFrame;
        rec.hitCount = track.hitCount;
        rec.ocrReads = ocrReads;
        rec.cropRelativePath = cropRel;
        records.push_back(std::move(rec));
    }

    const auto endTime = std::chrono::steady_clock::now();
    const double totalSec = std::max(0.001, std::chrono::duration<double>(endTime - startTime).count());
    std::cout << "\nVideo summary (" << sourceName << "):\n"
              << "  Processed frames : " << processedFrames << " (" << std::fixed << std::setprecision(1)
              << (static_cast<double>(processedFrames) / totalSec) << " FPS avg)\n"
              << "  Total detections : " << totalBoxes << "\n"
              << "  Confirmed tracks : " << records.size() << "\n";

    for (const auto& rec : records) {
        std::cout << "  [ID:" << rec.id << "] frames " << rec.firstFrame << "-" << rec.lastFrame
                  << " hits=" << rec.hitCount
                  << " conf=" << std::fixed << std::setprecision(1) << (rec.confidence * 100.0)
                  << "% text=\"" << rec.plateText << "\"\n";
    }

    writeReports(opts.outDir, "ThaiALPR Video Report - " + sourceName, records);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif

    if (argc < 2) {
        printUsage();
        return 0;
    }

    const std::string cmd = argv[1];
    if (cmd == "--version" || cmd == "-v") {
        alpr::PlateOcr ocr;
        std::cout << "ThaiALPR v0.2.0 | OpenCV " << CV_VERSION
                  << " | Tesseract " << ocr.version() << std::endl;
        return 0;
    }
    if (cmd == "--help" || cmd == "-h") {
        printUsage();
        return 0;
    }

    const CliOptions opts = parseOptions(argc, argv);
    if (cmd == "--image") {
        return runImage(opts);
    }
    if (cmd == "--batch") {
        return runBatch(opts);
    }
    if (cmd == "--video") {
        return runVideo(opts);
    }

    std::cerr << "Unknown command: " << cmd << "\n\n";
    printUsage();
    return 1;
}
