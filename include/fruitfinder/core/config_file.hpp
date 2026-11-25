#pragma once

#include <filesystem>

#include <opencv2/core/persistence.hpp>

namespace fruitfinder {

/// Opens a YAML (or JSON/XML) file for reading, like cv::FileStorage::open, but also
/// accepts a leading UTF-8 byte-order mark. OpenCV's parser rejects the BOM with an obscure
/// "Invalid or unsupported syntax" error, and Windows PowerShell 5.1 (Set-Content / Out-File
/// -Encoding utf8) and some editors write one. Returns false if the file cannot be read;
/// throws cv::Exception on a parse error, as cv::FileStorage::open does.
bool openConfigFile(cv::FileStorage& fs, const std::filesystem::path& path);

}  // namespace fruitfinder
