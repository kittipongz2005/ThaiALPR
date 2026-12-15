#pragma once

#include <string>
#include <vector>

namespace alpr {

struct ReportRecord {
    int id = 0;
    std::string source;
    std::string plateText;
    double confidence = 0.0;
    int firstFrame = 0;
    int lastFrame = 0;
    int hitCount = 0;
    int ocrReads = 0;
    std::string cropRelativePath;
};

// Writes a UTF-8 (with BOM for Excel Thai support) CSV report.
bool writeCsvReport(const std::string& csvPath,
                    const std::vector<ReportRecord>& records);

// Writes a standalone UTF-8 HTML dashboard report with Thai text and plate thumbnails.
bool writeHtmlReport(const std::string& htmlPath,
                     const std::string& title,
                     const std::vector<ReportRecord>& records);

} // namespace alpr
