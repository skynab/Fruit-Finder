# Renders every synthetic scene in config/scenes/ into a recording with ground truth:
#
#   data/synthetic/<scene>/recording.yaml, frames.csv, frames/*.png   (replayable)
#   data/synthetic/<scene>/ground_truth.csv                            (exact boxes)
#
# Usage (after building):
#   cmake -P tools/make_synthetic_data.cmake
#   cmake -DFRAMES=0 -P tools/make_synthetic_data.cmake        # full scene length
#   cmake -DSCENES="tracking_crossing;fruit_table" -P tools/make_synthetic_data.cmake
#   cmake -DAPP=path/to/fruitfinder -DOUT=some/folder -P tools/make_synthetic_data.cmake
#
# FRAMES defaults to 300 per scene to keep disk use modest (1280x1024 PNG frames are a
# few hundred KB each). Existing output folders for the selected scenes are replaced.

cmake_minimum_required(VERSION 3.25)

get_filename_component(ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
if(NOT DEFINED FRAMES)
    set(FRAMES 300)
endif()
if(NOT DEFINED OUT)
    set(OUT "${ROOT}/data/synthetic")
endif()

# Find the app: explicit APP, else the first release/debug build that exists.
if(NOT DEFINED APP)
    foreach(preset msvc-release linux-release macos-release msvc-debug linux-debug macos-debug)
        foreach(name fruitfinder.exe fruitfinder)
            if(EXISTS "${ROOT}/build/${preset}/${name}")
                set(APP "${ROOT}/build/${preset}/${name}")
                break()
            endif()
        endforeach()
        if(DEFINED APP)
            break()
        endif()
    endforeach()
endif()
if(NOT DEFINED APP OR NOT EXISTS "${APP}")
    message(FATAL_ERROR "fruitfinder executable not found; build first or pass -DAPP=...")
endif()
message(STATUS "Using ${APP}")

if(NOT DEFINED SCENES)
    file(GLOB scene_files "${ROOT}/config/scenes/*.yaml")
    set(SCENES "")
    foreach(f IN LISTS scene_files)
        get_filename_component(name "${f}" NAME_WE)
        list(APPEND SCENES "${name}")
    endforeach()
endif()

foreach(scene IN LISTS SCENES)
    set(scene_file "${ROOT}/config/scenes/${scene}.yaml")
    if(NOT EXISTS "${scene_file}")
        message(FATAL_ERROR "No such scene: ${scene_file}")
    endif()
    set(dest "${OUT}/${scene}")
    file(REMOVE_RECURSE "${dest}")
    file(MAKE_DIRECTORY "${dest}")
    message(STATUS "Rendering ${scene} -> ${dest}")
    execute_process(
        COMMAND "${APP}" "--source=synthetic:${scene_file}" --headless --speed=0
                "--frames=${FRAMES}" "--record=${dest}" "--ground_truth=${dest}/ground_truth.csv"
        RESULT_VARIABLE rc
        OUTPUT_QUIET)
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "Rendering ${scene} failed (exit code ${rc})")
    endif()
endforeach()

message(STATUS "Synthetic data written to ${OUT}")
