find_package(GTest CONFIG REQUIRED)

add_executable(fruitfinder_tests
    ${PROJECT_SOURCE_DIR}/src/app/app_config.cpp
    test_app_config.cpp
    test_background.cpp
    test_concurrency.cpp
    test_core.cpp
    test_dataset.cpp
    test_detection.cpp
    test_dnn.cpp
    test_fps_counter.cpp
    test_label_truth.cpp
    test_motion_gate.cpp
    test_output.cpp
    test_sources.cpp
    test_stream.cpp
    test_synthetic.cpp
    test_tiled.cpp
    test_pipeline.cpp
    test_shape.cpp
    test_tracking.cpp
    test_viz.cpp)
target_link_libraries(fruitfinder_tests PRIVATE
    fruitfinder_core
    fruitfinder_detection
    fruitfinder_tracking
    fruitfinder_pipeline
    fruitfinder_output
    fruitfinder_viz
    fruitfinder_options
    GTest::gtest
    GTest::gtest_main)
target_include_directories(fruitfinder_tests PRIVATE ${PROJECT_SOURCE_DIR}/src/app)
# Lets tests find config/ and models/ regardless of the working directory.
target_compile_definitions(fruitfinder_tests PRIVATE
    FRUIT_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

include(GoogleTest)
gtest_discover_tests(fruitfinder_tests DISCOVERY_MODE PRE_TEST)
