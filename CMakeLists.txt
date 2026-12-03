cmake_minimum_required(VERSION 3.25)

project(FruitFinder
    VERSION 0.1.0
    DESCRIPTION "Real-time fruit detection and tracking"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(FRUIT_BUILD_TESTS "Build unit tests" ON)
option(FRUIT_WITH_OPTITRACK "Build the OptiTrack Camera SDK frame source (Phase 6)" OFF)
option(FRUIT_WARNINGS_AS_ERRORS "Treat compiler warnings as errors (used by CI)" OFF)

# ---------------------------------------------------------------------------
# Dependencies (vcpkg manifest on Windows/macOS, distro packages on Linux)
# ---------------------------------------------------------------------------
find_package(OpenCV CONFIG REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui dnn)
message(STATUS "OpenCV ${OpenCV_VERSION}")
find_package(Threads REQUIRED)

if(FRUIT_WITH_OPTITRACK AND NOT WIN32)
    message(FATAL_ERROR
        "FRUIT_WITH_OPTITRACK requires Windows: the OptiTrack Camera SDK is Windows-only. "
        "On Linux/macOS, use recordings or a networked frame source instead (see PLAN.md).")
endif()
if(FRUIT_WITH_OPTITRACK)
    # Point OPTITRACK_CAMERASDK_DIR (CMake variable or environment) at the SDK folder that
    # contains include/cameralibrary.h and lib/. If the library has another name in your SDK
    # version, set OPTITRACK_CAMERASDK_LIBRARY to the full path of the .lib directly.
    set(OPTITRACK_CAMERASDK_DIR "$ENV{OPTITRACK_CAMERASDK_DIR}" CACHE PATH "OptiTrack Camera SDK folder")
    find_path(OPTITRACK_CAMERASDK_INCLUDE_DIR cameralibrary.h
        HINTS "${OPTITRACK_CAMERASDK_DIR}/include" "C:/Program Files/OptiTrack/CameraSDK/include")
    find_library(OPTITRACK_CAMERASDK_LIBRARY
        NAMES CameraLibrary2019x64S CameraLibrary2017x64S CameraLibrary2015x64S
              cameralibrary2019x64S cameralibrary2017x64S CameraLibrary
        HINTS "${OPTITRACK_CAMERASDK_DIR}/lib" "C:/Program Files/OptiTrack/CameraSDK/lib")
    if(NOT OPTITRACK_CAMERASDK_INCLUDE_DIR OR NOT OPTITRACK_CAMERASDK_LIBRARY)
        message(FATAL_ERROR
            "OptiTrack Camera SDK not found. Set OPTITRACK_CAMERASDK_DIR to the SDK folder "
            "(with include/cameralibrary.h), or OPTITRACK_CAMERASDK_LIBRARY to its .lib.")
    endif()
    message(STATUS "OptiTrack Camera SDK: ${OPTITRACK_CAMERASDK_LIBRARY}")
endif()

# ---------------------------------------------------------------------------
# Shared compiler settings
# ---------------------------------------------------------------------------
add_library(fruitfinder_options INTERFACE)
if(MSVC)
    target_compile_options(fruitfinder_options INTERFACE /W4 /permissive- /utf-8 /Zc:__cplusplus)
    target_compile_definitions(fruitfinder_options INTERFACE NOMINMAX WIN32_LEAN_AND_MEAN)
    if(FRUIT_WARNINGS_AS_ERRORS)
        target_compile_options(fruitfinder_options INTERFACE /WX)
    endif()
else()
    target_compile_options(fruitfinder_options INTERFACE -Wall -Wextra -Wpedantic)
    if(FRUIT_WARNINGS_AS_ERRORS)
        target_compile_options(fruitfinder_options INTERFACE -Werror)
    endif()
endif()

# ---------------------------------------------------------------------------
# Core library: types, frame sources, recording. No GUI, so tests run headless.
# ---------------------------------------------------------------------------
add_library(fruitfinder_core
    src/core/config_file.cpp
    src/core/fps_counter.cpp
    src/core/frame.cpp
    src/core/frame_pool.cpp
    src/core/log.cpp
    src/core/pacer.cpp
    src/io/frame_stream.cpp
    src/io/label_truth.cpp
    src/io/recording.cpp
    src/platform/thread_util.cpp
    src/platform/tcp_socket.cpp
    src/platform/udp_socket.cpp
    src/sources/network_source.cpp
    src/sources/cutouts.cpp
    src/sources/opencv_sources.cpp
    $<IF:$<BOOL:${FRUIT_WITH_OPTITRACK}>,src/sources/optitrack/optitrack_source.cpp,src/sources/optitrack/optitrack_stub.cpp>
    src/sources/preloaded_source.cpp
    src/sources/replay_source.cpp
    src/sources/source_factory.cpp
    src/sources/synthetic_shading.cpp
    src/sources/synthetic_source.cpp)
target_include_directories(fruitfinder_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(fruitfinder_core
    PUBLIC opencv_core opencv_imgproc opencv_imgcodecs opencv_videoio Threads::Threads
    PRIVATE fruitfinder_options)
if(WIN32)
    target_link_libraries(fruitfinder_core PRIVATE ws2_32)
endif()
if(FRUIT_WITH_OPTITRACK)
    # The SDK header is third-party code: include it as a system header so our warning
    # flags (and warnings-as-errors) do not apply to it.
    target_include_directories(fruitfinder_core SYSTEM PRIVATE "${OPTITRACK_CAMERASDK_INCLUDE_DIR}")
    target_link_libraries(fruitfinder_core PRIVATE "${OPTITRACK_CAMERASDK_LIBRARY}")
endif()

# ---------------------------------------------------------------------------
# Detection (fruit classes, classical + DNN detectors, evaluation)
# ---------------------------------------------------------------------------
add_library(fruitfinder_detection
    src/detection/background_detector.cpp
    src/detection/detection_filter.cpp
    src/detection/classical_detector.cpp
    src/detection/coco_writer.cpp
    src/detection/detection.cpp
    src/detection/detector_factory.cpp
    src/detection/dnn_detector.cpp
    src/detection/eval.cpp
    src/detection/mono_switch_detector.cpp
    src/detection/motion_gated_detector.cpp
    src/detection/fruit.cpp
    src/detection/fruit_shape.cpp
    src/detection/footage_dataset.cpp
    src/detection/oracle_detector.cpp
    src/detection/synthetic_dataset.cpp
    src/detection/tiled_detector.cpp)
target_link_libraries(fruitfinder_detection
    PUBLIC fruitfinder_core opencv_dnn
    PRIVATE fruitfinder_options)

# ---------------------------------------------------------------------------
# Tracking (Kalman filter, assignment, multi-object tracker, metrics)
# ---------------------------------------------------------------------------
add_library(fruitfinder_tracking
    src/tracking/appearance.cpp
    src/tracking/assignment.cpp
    src/tracking/kalman.cpp
    src/tracking/refine.cpp
    src/tracking/track_axes.cpp
    src/tracking/track_eval.cpp
    src/tracking/tracker.cpp)
target_link_libraries(fruitfinder_tracking
    PUBLIC fruitfinder_detection
    PRIVATE fruitfinder_options)

# ---------------------------------------------------------------------------
# High-rate pipeline (capture / tracking / detector threads)
# ---------------------------------------------------------------------------
add_library(fruitfinder_pipeline
    src/pipeline/pipeline.cpp)
target_link_libraries(fruitfinder_pipeline
    PUBLIC fruitfinder_tracking
    PRIVATE fruitfinder_options)

# ---------------------------------------------------------------------------
# Track output (CSV / JSON Lines files, UDP stream)
# ---------------------------------------------------------------------------
add_library(fruitfinder_output
    src/output/track_output.cpp)
target_link_libraries(fruitfinder_output
    PUBLIC fruitfinder_tracking
    PRIVATE fruitfinder_options)

# ---------------------------------------------------------------------------
# Visualisation (HighGUI window, overlays)
# ---------------------------------------------------------------------------
add_library(fruitfinder_viz
    src/viz/overlay.cpp
    src/viz/roi_panel.cpp
    src/viz/viewer.cpp)
target_link_libraries(fruitfinder_viz
    PUBLIC fruitfinder_core fruitfinder_detection fruitfinder_tracking opencv_highgui
    PRIVATE fruitfinder_options)
if(APPLE)
    # OpenCV's Cocoa windows have no close button; this adds one (Objective-C++).
    enable_language(OBJCXX)
    target_sources(fruitfinder_viz PRIVATE src/viz/macos_window.mm)
    target_link_libraries(fruitfinder_viz PRIVATE "-framework AppKit")
endif()

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
add_executable(fruitfinder
    src/app/main.cpp
    src/app/app_config.cpp
    src/app/filter_controls.cpp
    src/app/run_async.cpp)
target_link_libraries(fruitfinder PRIVATE
    fruitfinder_core
    fruitfinder_detection
    fruitfinder_tracking
    fruitfinder_pipeline
    fruitfinder_output
    fruitfinder_viz
    fruitfinder_options)

# ---------------------------------------------------------------------------
# Synthetic training-data generator
# ---------------------------------------------------------------------------
add_executable(fruitfinder_dataset
    src/tools/make_dataset.cpp)
target_link_libraries(fruitfinder_dataset PRIVATE
    fruitfinder_detection
    fruitfinder_options)

# ---------------------------------------------------------------------------
# Track stream receiver (prints what `fruitfinder --udp=...` sends)
# ---------------------------------------------------------------------------
add_executable(fruitfinder_listen
    src/tools/listen_tracks.cpp)
target_link_libraries(fruitfinder_listen PRIVATE
    fruitfinder_output
    fruitfinder_options)

# ---------------------------------------------------------------------------
# Micro-benchmarks
# ---------------------------------------------------------------------------
add_executable(fruitfinder_bench
    bench/bench_main.cpp)
target_link_libraries(fruitfinder_bench PRIVATE
    fruitfinder_pipeline
    fruitfinder_options)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(FRUIT_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
