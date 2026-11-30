#include "macos_window.hpp"

#import <AppKit/AppKit.h>

namespace fruitfinder::detail {

void enableCloseButton(const std::string& title) {
    @autoreleasepool {
        NSString* wanted = [NSString stringWithUTF8String:title.c_str()];
        for (NSWindow* window in [NSApp windows]) {
            if (![[window title] isEqualToString:wanted]) {
                continue;
            }
            // OpenCV keeps its own reference to the window and releases it in
            // destroyWindow(); if AppKit also released it on close, that would be one
            // release too many. With this off, the button only hides the window.
            [window setReleasedWhenClosed:NO];
            [window setStyleMask:[window styleMask] | NSWindowStyleMaskClosable];
        }
    }
}

}  // namespace fruitfinder::detail
