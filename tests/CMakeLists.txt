find_package(GTest CONFIG REQUIRED)

add_executable(fruitfinder_tests
    test_fps_counter.cpp)
target_link_libraries(fruitfinder_tests PRIVATE
    fruitfinder_core
    fruitfinder_options
    GTest::gtest
    GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(fruitfinder_tests DISCOVERY_MODE PRE_TEST)
