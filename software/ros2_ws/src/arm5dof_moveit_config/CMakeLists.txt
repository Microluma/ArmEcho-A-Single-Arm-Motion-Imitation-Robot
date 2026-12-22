cmake_minimum_required(VERSION 3.8)
project(arm5dof_moveit_config)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

# Use the same Python POE model and data as the URDF generator.
set(software_root "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
ament_python_install_package(arm5dof PACKAGE_DIR "${software_root}/arm5dof")
install(FILES "${software_root}/robot_geometry.yaml" DESTINATION share/${PROJECT_NAME}/config)

install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/check_self_collisions scripts/plan_simulation DESTINATION lib/${PROJECT_NAME})

ament_package()
