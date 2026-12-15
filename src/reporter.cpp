#include "reporter.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace fs = std::filesystem;

namespace alpr {

namespace {

std::string escapeCsv(const std::string& value) {
    std::string out;
    out.reserve(value.size() + 2);
    out.push_back('"');
    for (char ch : value) {
        if (ch == '"') {
            out.push_back('"');
        }
        out.push_back(ch);
    }
    out.push_back('"');
    return out;
}

std::string escapeHtml(const std::string& value) {
    std::string out;
    out.reserve(value.size());
    for (char ch : value) {
        switch (ch) {
        case '&': out += "&amp;"; break;
        case '<': out += "&lt;"; break;
        case '>': out += "&gt;"; break;
        case '"': out += "&quot;"; break;
        case '\'': out += "&#39;"; break;
        default: out.push_back(ch); break;
        }
    }
    return out;
}

void ensureParentDir(const std::string& filePath) {
    const fs::path path(filePath);
    if (path.has_parent_path()) {
        fs::create_directories(path.parent_path());
    }
}

} // namespace

bool writeCsvReport(const std::string& csvPath,
                    const std::vector<ReportRecord>& records) {
    if (csvPath.empty()) {
        return false;
    }
    ensureParentDir(csvPath);

    std::ofstream out(csvPath, std::ios::binary);
    if (!out.is_open()) {
        return false;
    }

    // UTF-8 BOM ensures Excel opens Thai plate text cleanly on Windows.
    out << "\xEF\xBB\xBF";
    out << "id,source,plate_text,confidence,first_frame,last_frame,hits,ocr_reads,crop_image\n";
    out << std::fixed << std::setprecision(3);

    for (const auto& rec : records) {
        out << rec.id << ","
            << escapeCsv(rec.source) << ","
            << escapeCsv(rec.plateText) << ","
            << rec.confidence << ","
            << rec.firstFrame << ","
            << rec.lastFrame << ","
            << rec.hitCount << ","
            << rec.ocrReads << ","
            << escapeCsv(rec.cropRelativePath) << "\n";
    }
    return true;
}

bool writeHtmlReport(const std::string& htmlPath,
                     const std::string& title,
                     const std::vector<ReportRecord>& records) {
    if (htmlPath.empty()) {
        return false;
    }
    ensureParentDir(htmlPath);

    std::ofstream out(htmlPath, std::ios::binary);
    if (!out.is_open()) {
        return false;
    }

    size_t withText = 0;
    double confSum = 0.0;
    for (const auto& rec : records) {
        if (!rec.plateText.empty()) {
            ++withText;
            confSum += rec.confidence;
        }
    }
    const double avgConf = (withText > 0) ? (confSum / static_cast<double>(withText) * 100.0) : 0.0;

    out << "<!DOCTYPE html>\n<html lang=\"th\">\n<head>\n"
        << "<meta charset=\"UTF-8\">\n"
        << "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n"
        << "<title>" << escapeHtml(title) << "</title>\n"
        << "<style>\n"
        << "  body{margin:0;padding:24px;font-family:'Segoe UI','Noto Sans Thai',sans-serif;background:#111827;color:#f3f4f6;}\n"
        << "  h1{margin:0 0 16px;font-size:24px;}\n"
        << "  .cards{display:flex;gap:16px;flex-wrap:wrap;margin-bottom:24px;}\n"
        << "  .card{background:#1f2937;border:1px solid #374151;border-radius:10px;padding:16px 20px;min-width:180px;}\n"
        << "  .card .label{color:#9ca3af;font-size:13px;}\n"
        << "  .card .val{font-size:26px;font-weight:700;margin-top:4px;color:#60a5fa;}\n"
        << "  table{width:100%;border-collapse:collapse;background:#1f2937;border-radius:10px;overflow:hidden;}\n"
        << "  th,td{padding:10px 14px;border-bottom:1px solid #374151;text-align:left;vertical-align:middle;}\n"
        << "  th{background:#0f172a;color:#cbd5e1;font-size:13px;}\n"
        << "  img.crop{max-height:54px;border-radius:4px;border:1px solid #4b5563;background:#000;}\n"
        << "  .plate{font-size:18px;font-weight:600;color:#fef08a;}\n"
        << "  .muted{color:#9ca3af;}\n"
        << "  .bar{width:100px;height:8px;background:#374151;border-radius:4px;overflow:hidden;display:inline-block;margin-right:8px;}\n"
        << "  .fill{height:100%;background:#22c55e;}\n"
        << "</style>\n</head>\n<body>\n"
        << "<h1>" << escapeHtml(title) << "</h1>\n"
        << "<div class=\"cards\">\n"
        << "  <div class=\"card\"><div class=\"label\">Tracked Plates</div><div class=\"val\">" << records.size() << "</div></div>\n"
        << "  <div class=\"card\"><div class=\"label\">Readable OCR</div><div class=\"val\">" << withText << "</div></div>\n"
        << "  <div class=\"card\"><div class=\"label\">Avg Confidence</div><div class=\"val\">"
        << std::fixed << std::setprecision(1) << avgConf << "%</div></div>\n"
        << "</div>\n"
        << "<table><thead><tr>"
        << "<th>ID</th><th>Source</th><th>Plate Crop</th><th>OCR Text (UTF-8)</th>"
        << "<th>Confidence</th><th>Frames</th><th>Hits / Reads</th>"
        << "</tr></thead><tbody>\n";

    for (const auto& rec : records) {
        const double pct = rec.confidence * 100.0;
        out << "<tr>"
            << "<td>#" << rec.id << "</td>"
            << "<td>" << escapeHtml(rec.source) << "</td>"
            << "<td>";
        if (!rec.cropRelativePath.empty()) {
            out << "<img class=\"crop\" src=\"" << escapeHtml(rec.cropRelativePath) << "\" alt=\"plate\">";
        } else {
            out << "<span class=\"muted\">-</span>";
        }
        out << "</td>"
            << "<td class=\"plate\">"
            << (rec.plateText.empty() ? "<span class=\"muted\">(unreadable)</span>" : escapeHtml(rec.plateText))
            << "</td>"
            << "<td><span class=\"bar\"><span class=\"fill\" style=\"width:"
            << std::fixed << std::setprecision(0) << pct << "%\"></span></span>"
            << std::fixed << std::setprecision(1) << pct << "%</td>"
            << "<td>" << rec.firstFrame << "–" << rec.lastFrame << "</td>"
            << "<td>" << rec.hitCount << " / " << rec.ocrReads << "</td>"
            << "</tr>\n";
    }

    out << "</tbody></table>\n</body>\n</html>\n";
    return true;
}

} // namespace alpr
