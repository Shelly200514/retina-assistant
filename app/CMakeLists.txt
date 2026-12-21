cmake_minimum_required(VERSION 3.16)

project(RetinaAssistantApp VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)

set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime root directory, for example C:/onnxruntime-win-x64-gpu-1.18.0")

find_package(Qt6 REQUIRED COMPONENTS Widgets)
find_package(OpenCV REQUIRED)

if(NOT ONNXRUNTIME_ROOT)
    message(FATAL_ERROR "Please set ONNXRUNTIME_ROOT to the ONNX Runtime C++ package directory.")
endif()

set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_ROOT}/include")
set(ONNXRUNTIME_LIB "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib")
set(ONNXRUNTIME_DLL "${ONNXRUNTIME_ROOT}/lib/onnxruntime.dll")

if(NOT EXISTS "${ONNXRUNTIME_INCLUDE_DIR}/onnxruntime_cxx_api.h")
    message(FATAL_ERROR "ONNX Runtime header not found: ${ONNXRUNTIME_INCLUDE_DIR}/onnxruntime_cxx_api.h")
endif()

if(NOT EXISTS "${ONNXRUNTIME_LIB}")
    message(FATAL_ERROR "ONNX Runtime library not found: ${ONNXRUNTIME_LIB}")
endif()

if(NOT EXISTS "${ONNXRUNTIME_DLL}")
    set(ONNXRUNTIME_DLL "${ONNXRUNTIME_ROOT}/bin/onnxruntime.dll")
endif()

if(WIN32 AND NOT EXISTS "${ONNXRUNTIME_DLL}")
    message(FATAL_ERROR "ONNX Runtime DLL not found in lib/ or bin/: ${ONNXRUNTIME_ROOT}")
endif()

add_executable(RetinaAssistantApp
    main.cpp
    MainWindow.h
    MainWindow.cpp
    SettingsDialog.h
    SettingsDialog.cpp
    ImageProcessor.h
    ImageProcessor.cpp
    DrClassifier.h
    DrClassifier.cpp
    ReportGenerator.h
    ReportGenerator.cpp
)

target_include_directories(RetinaAssistantApp
    PRIVATE
        ${OpenCV_INCLUDE_DIRS}
        ${ONNXRUNTIME_INCLUDE_DIR}
)

target_link_libraries(RetinaAssistantApp
    PRIVATE
        Qt6::Widgets
        ${OpenCV_LIBS}
        ${ONNXRUNTIME_LIB}
)

if(MSVC)
    target_compile_options(RetinaAssistantApp PRIVATE /utf-8)
else()
    target_compile_options(RetinaAssistantApp PRIVATE -finput-charset=UTF-8 -fexec-charset=UTF-8)
endif()

if(WIN32 AND EXISTS "${ONNXRUNTIME_DLL}")
    add_custom_command(TARGET RetinaAssistantApp POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ONNXRUNTIME_DLL}"
            "$<TARGET_FILE_DIR:RetinaAssistantApp>/onnxruntime.dll"
    )
endif()
