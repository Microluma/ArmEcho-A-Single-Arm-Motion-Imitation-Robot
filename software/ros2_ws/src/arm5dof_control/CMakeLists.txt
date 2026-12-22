cmake_minimum_required(VERSION 3.8)
project(arm5dof_control)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY config launch urdf data
  DESTINATION share/${PROJECT_NAME}
)

install(
  PROGRAMS
    scripts/replay_trajectory.py
    scripts/export_trajectory_archive.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_mock_control_loop test/test_mock_control_loop.py
    TIMEOUT 180
    ENV "ARM5DOF_CONTROL_TEST=1"
  )
endif()

ament_package()
