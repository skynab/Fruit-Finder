#include "fruitfinder/core/config_file.hpp"

#include <fstream>
#include <iterator>
#include <string>
#include <string_view>

namespace fruitfinder {

bool openConfigFile(cv::FileStorage& fs, const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (in.bad()) return false;
    constexpr std::string_view kBom = "\xEF\xBB\xBF";
    if (std::string_view(text).substr(0, kBom.size()) == kBom) text.erase(0, kBom.size());
    if (text.empty()) return false;
    return fs.open(text, cv::FileStorage::READ | cv::FileStorage::MEMORY);
}

}  // namespace fruitfinder
