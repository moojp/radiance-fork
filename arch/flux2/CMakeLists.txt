if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(flux2 LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_add_plugin(flux2 architectures SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/flux2.cpp)
