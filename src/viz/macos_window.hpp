#pragma once

#include <string>

namespace fruitfinder::detail {

/// OpenCV's Cocoa backend makes its windows without a close button. This adds one to the
/// HighGUI window called @p title. Clicking it hides the window, which Viewer::isOpen()
/// then reports, so the run loop stops as if q were pressed. Does nothing when no Cocoa
/// window has that title (for example an OpenCV built with the Qt backend).
void enableCloseButton(const std::string& title);

}  // namespace fruitfinder::detail
