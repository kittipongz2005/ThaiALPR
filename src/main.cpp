#include <iostream>
#include <string>

#include <opencv2/core.hpp>
#include <tesseract/baseapi.h>

namespace {

void printUsage() {
    std::cout << "ThaiALPR v0.1.0\n"
              << "  OpenCV    : " << CV_VERSION << "\n"
              << "  Tesseract : " << tesseract::TessBaseAPI::Version() << "\n"
              << "Usage:\n"
              << "  thai_alpr --help       Show this help message\n"
              << "  thai_alpr --version    Show version information\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2) {
        const std::string arg = argv[1];
        if (arg == "--version" || arg == "-v") {
            std::cout << "ThaiALPR v0.1.0 | OpenCV " << CV_VERSION
                      << " | Tesseract " << tesseract::TessBaseAPI::Version()
                      << std::endl;
            return 0;
        }
    }

    printUsage();
    return 0;
}
