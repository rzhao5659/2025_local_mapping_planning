cmake_minimum_required(VERSION 3.8)
project(local_mapping)

# default build to release
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(filters REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(grid_map_cmake_helpers REQUIRED)
find_package(grid_map_core REQUIRED)
find_package(grid_map_msgs REQUIRED)
find_package(grid_map_ros REQUIRED)

# Copied from grid_map_demo
grid_map_package()
set(dependencies
  grid_map_msgs
  grid_map_ros
  rclcpp
  filters
)

# Includes
include_directories(
  include
  SYSTEM
    ${EIGEN3_INCLUDE_DIR}
)

# Executables
add_executable(
  grid_map_filter_chain
  src/grid_map_filter_chain.cpp
)

ament_target_dependencies(
  grid_map_filter_chain SYSTEM
  ${dependencies}
)

# Installations
install(TARGETS
  grid_map_filter_chain
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY config launch rviz data
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
