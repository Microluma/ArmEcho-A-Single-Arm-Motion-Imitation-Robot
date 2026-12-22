cmake_minimum_required(VERSION 3.8)
project(arm5dof_description)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY urdf launch rviz
  DESTINATION share/${PROJECT_NAME}
)

# Install mesh resources from the project archive. Keep the six original
# exports in place and package the separately corrected wrist mesh.
set(mesh_source "${CMAKE_CURRENT_SOURCE_DIR}/../../../../meshes")
install(
  FILES
    "${mesh_source}/base_link.STL"
    "${mesh_source}/link_1.STL"
    "${mesh_source}/link_2.STL"
    "${mesh_source}/link_3.STL"
    "${mesh_source}/link_4.STL"
    "${mesh_source}/derived/link_5_poe_zero.STL"
  DESTINATION share/${PROJECT_NAME}/meshes
)

install(
  DIRECTORY "${mesh_source}/collision"
  DESTINATION share/${PROJECT_NAME}/meshes
  FILES_MATCHING PATTERN "*_collision.STL"
)

ament_package()
