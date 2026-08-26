cmake_minimum_required(VERSION 3.16)
project(edge_runtime CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ONNXRUNTIME_ROOT)
    message(FATAL_ERROR "Set ONNXRUNTIME_ROOT to your ONNX Runtime install prefix")
endif()

set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_ROOT}/include")
if(APPLE)
    set(ONNXRUNTIME_LIB "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.dylib")
elseif(WIN32)
    set(ONNXRUNTIME_LIB "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib")
else()
    set(ONNXRUNTIME_LIB "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so")
endif()

if(NOT EXISTS "${ONNXRUNTIME_INCLUDE_DIR}/onnxruntime_cxx_api.h")
    message(FATAL_ERROR "Missing onnxruntime_cxx_api.h under ${ONNXRUNTIME_INCLUDE_DIR}")
endif()

option(EDGE_BUILD_TESTS "Build C++ unit tests" ON)

set(EDGE_RUNTIME_SOURCES
    src/preprocess.cpp
    src/inference_engine.cpp
    src/benchmark.cpp
)

add_library(edge_runtime STATIC ${EDGE_RUNTIME_SOURCES})
target_include_directories(edge_runtime
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
        ${ONNXRUNTIME_INCLUDE_DIR}
)
target_link_libraries(edge_runtime PUBLIC "${ONNXRUNTIME_LIB}")

add_executable(edge_infer src/main.cpp)
target_link_libraries(edge_infer PRIVATE edge_runtime)
set_target_properties(edge_infer PROPERTIES OUTPUT_NAME infer)

if(EDGE_BUILD_TESTS)
    enable_testing()
    add_executable(test_preprocess tests/test_preprocess.cpp)
    target_link_libraries(test_preprocess PRIVATE edge_runtime)
    add_test(NAME preprocess COMMAND test_preprocess)
    set_tests_properties(preprocess PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()

install(TARGETS edge_runtime edge_infer
    RUNTIME DESTINATION bin
    ARCHIVE DESTINATION lib
)

install(DIRECTORY include/edge DESTINATION include)
