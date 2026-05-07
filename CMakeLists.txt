cmake_minimum_required(VERSION 3.14)
project(llama_server_api C CXX)

add_compile_options(/utf-8)
find_package(Threads REQUIRED)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)


set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON   ON  CACHE BOOL "" FORCE)
set(LLAMA_HTMD           OFF CACHE BOOL "" FORCE)
set(LLAMA_MTMD           OFF CACHE BOOL "" FORCE)
set(LLAMA_EMBED_LICENSE  OFF CACHE BOOL "" FORCE)
set(LLAMA_EMBED_VERSION  OFF CACHE BOOL "" FORCE)
set(LLAMA_CCACHE         OFF CACHE BOOL "" FORCE)
set(GGML_LTO             OFF CACHE BOOL "" FORCE) 


set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)


if(MSVC)
    add_compile_options(/wd4244 /wd4267 /wd4005 /wd4996 /wd4100 /wd4305)
    add_definitions(-D_CRT_SECURE_NO_WARNINGS -D_SCL_SECURE_NO_WARNINGS -DNOMINMAX)
endif()


add_subdirectory(../llama.cpp-master llama-core EXCLUDE_FROM_ALL)


add_library(llama_server_api SHARED
    llama_server_api.h
    llama_server_api.cpp
)

target_include_directories(llama_server_api PRIVATE
    ../llama.cpp-master
    ../llama.cpp-master/include
    ../llama.cpp-master/common
)


target_link_libraries(llama_server_api PRIVATE
    llama-common
    llama
    ggml
    Threads::Threads
    kernel32.lib
)


target_compile_definitions(llama_server_api PRIVATE LLAMA_SERVER_API_EXPORTS)


set_target_properties(llama_server_api PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/bin"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/bin"
    ARCHIVE_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/lib"
)