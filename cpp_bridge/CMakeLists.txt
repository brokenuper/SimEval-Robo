cmake_minimum_required(VERSION 3.16)
project(simeval_cpp_bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(simeval_cpp_bridge INTERFACE)
target_include_directories(simeval_cpp_bridge INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

add_executable(example_agent src/example_agent.cpp)
target_link_libraries(example_agent PRIVATE simeval_cpp_bridge)
if (WIN32)
    target_link_libraries(example_agent PRIVATE ws2_32)
endif()
