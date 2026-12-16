if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(cohereasr_bf16 LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_add_plugin(cohereasr_bf16 architectures SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/cohereasr_bf16.cpp)
