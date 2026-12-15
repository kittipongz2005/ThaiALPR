cmake_minimum_required(VERSION 3.16)
project(ThaiALPR VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc objdetect videoio highgui imgcodecs)

set(TESSERACT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../LabOCRbin/LabOCRbin/x64-windows"
    CACHE PATH "Path to Tesseract/Leptonica x64-windows SDK")

find_path(TESSERACT_INCLUDE_DIR
    NAMES tesseract/baseapi.h
    PATHS "${TESSERACT_ROOT}/include"
    REQUIRED
)

find_library(TESSERACT_LIBRARY
    NAMES tesseract53 tesseract
    PATHS "${TESSERACT_ROOT}/lib"
    REQUIRED
)

find_library(LEPTONICA_LIBRARY
    NAMES leptonica-1.83.1 leptonica
    PATHS "${TESSERACT_ROOT}/lib"
    REQUIRED
)

add_executable(thai_alpr
    src/main.cpp
    src/plate_detector.cpp
    src/plate_tracker.cpp
    src/plate_ocr.cpp
    src/reporter.cpp
)

target_include_directories(thai_alpr PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
    ${TESSERACT_INCLUDE_DIR}
)

target_link_libraries(thai_alpr PRIVATE
    ${OpenCV_LIBS}
    ${TESSERACT_LIBRARY}
    ${LEPTONICA_LIBRARY}
)

if(MSVC)
    target_compile_options(thai_alpr PRIVATE /W4 /utf-8)
    target_compile_definitions(thai_alpr PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(thai_alpr PRIVATE -Wall -Wextra -Wpedantic)
endif()
