# Downloads the pretrained detector models into models/ and verifies their SHA-256.
#
#   cmake -P tools/download_models.cmake
#
# Works on Windows, Linux and macOS (only CMake is needed). Every model listed here must
# have a permissive license, because Fruit-Finder is intended for commercial use.

cmake_minimum_required(VERSION 3.25)

get_filename_component(ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(MODELS_DIR "${ROOT}/models")
file(MAKE_DIRECTORY "${MODELS_DIR}")

# name | url | sha256 | license
set(MODELS
    "yolox_s.onnx|https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx|c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063|Apache-2.0"
    "yolox_nano.onnx|https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx|c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d|Apache-2.0"
)

foreach(entry IN LISTS MODELS)
    string(REPLACE "|" ";" parts "${entry}")
    list(GET parts 0 name)
    list(GET parts 1 url)
    list(GET parts 2 sha)
    list(GET parts 3 license)
    set(dest "${MODELS_DIR}/${name}")

    if(EXISTS "${dest}")
        file(SHA256 "${dest}" have)
        if(have STREQUAL sha)
            message(STATUS "${name}: already present")
            continue()
        endif()
        message(STATUS "${name}: checksum mismatch, downloading again")
    endif()

    # No SHOW_PROGRESS: it prints a line per percent (100 lines per file).
    message(STATUS "${name}: downloading (${license}) from ${url}")
    file(DOWNLOAD "${url}" "${dest}"
         EXPECTED_HASH SHA256=${sha}
         STATUS status)
    list(GET status 0 code)
    if(NOT code EQUAL 0)
        file(REMOVE "${dest}")
        message(FATAL_ERROR "${name}: download failed: ${status}")
    endif()
    file(SIZE "${dest}" bytes)
    math(EXPR mb "${bytes} / 1048576")
    message(STATUS "${name}: done (${mb} MB, checksum OK)")
endforeach()

message(STATUS "Models are in ${MODELS_DIR}")
