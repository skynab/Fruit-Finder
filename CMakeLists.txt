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
elseif(FRUIT_WITH_OPTITRACK)
    message(FATAL_ERROR
        "FRUIT_WITH_OPTITRACK is not implemented yet (planned for Phase 6). "
        "Configure with -DFRUIT_WITH_OPTITRACK=OFF.")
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
    src/core/fps_counter.cpp
    src/core/frame.cpp
    src/core/frame_pool.cpp
    src/core/log.cpp
    src/core/pacer.cpp
    src/io/recording.cpp
    src/platform/thread_util.cpp
    src/sources/opencv_sources.cpp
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

# ---------------------------------------------------------------------------
# Detection (fruit classes, classical + DNN detectors, evaluation)
# ---------------------------------------------------------------------------
add_library(fruitfinder_detection
    src/detection/classical_detector.cpp
    src/detection/detection.cpp
    src/detection/detector_factory.cpp
    src/detection/dnn_detector.cpp
    src/detection/eval.cpp
    src/detection/fruit.cpp
    src/detection/oracle_detector.cpp)
target_link_libraries(fruitfinder_detection
    PUBLIC fruitfinder_core opencv_dnn
    PRIVATE fruitfinder_options)

# ---------------------------------------------------------------------------
# Tracking (Kalman filter, assignment, multi-object tracker, metrics)
# ---------------------------------------------------------------------------
add_library(fruitfinder_tracking
    src/tracking/assignment.cpp
    src/tracking/kalman.cpp
    src/tracking/refine.cpp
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
# Visualisation (HighGUI window, overlays)
# ---------------------------------------------------------------------------
add_library(fruitfinder_viz
    src/viz/overlay.cpp
    src/viz/viewer.cpp)
target_link_libraries(fruitfinder_viz
    PUBLIC fruitfinder_core fruitfinder_detection fruitfinder_tracking opencv_highgui
    PRIVATE fruitfinder_options)

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
add_executable(fruitfinder
    src/app/main.cpp
    src/app/app_config.cpp
    src/app/run_async.cpp)
target_link_libraries(fruitfinder PRIVATE
    fruitfinder_core
    fruitfinder_detection
    fruitfinder_tracking
    fruitfinder_pipeline
    fruitfinder_viz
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
