#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <moveit/planning_scene/planning_scene.hpp>
#include <srdfdom/model.h>
#include <rclcpp/rclcpp.hpp>
#include <urdf/model.hpp>

namespace
{
std::string read_file(const char* path)
{
  std::ifstream input(path);
  if (!input)
    throw std::runtime_error(std::string("Cannot read ") + path);
  return { std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>() };
}
}  // namespace

int main(int argc, char** argv)
{
  rclcpp::init(0, nullptr);
  try
  {
    if (argc != 5)
      throw std::runtime_error("Usage: phase8_collision_filter URDF SRDF joints.bin results.bin");
    auto urdf_model = std::make_shared<urdf::Model>();
    if (!urdf_model->initString(read_file(argv[1])))
      throw std::runtime_error("Cannot load the arm URDF");
    auto srdf_model = std::make_shared<srdf::Model>();
    if (!srdf_model->initString(*urdf_model, read_file(argv[2])))
      throw std::runtime_error("Cannot load the active MoveIt SRDF");

    auto model = std::make_shared<moveit::core::RobotModel>(urdf_model, srdf_model);
    const auto* group = model->getJointModelGroup("arm");
    const std::vector<std::string> expected{ "J1", "J2", "J3", "J4", "J5" };
    if (!group || group->getVariableNames() != expected)
      throw std::runtime_error("Unexpected MoveIt group or joint order");
    if (model->getLinkModelsWithCollisionGeometry().size() != 6)
      throw std::runtime_error("Expected collision geometry on six links");

    planning_scene::PlanningScene scene(model);
    moveit::core::RobotState state(model);
    state.setToDefaultValues();
    const collision_detection::CollisionRequest request;
    collision_detection::CollisionResult result;
    std::ifstream input(argv[3], std::ios::binary);
    std::ofstream output(argv[4], std::ios::binary);
    if (!input || !output)
      throw std::runtime_error("Cannot open joint sample file or output file");

    std::array<double, 5> q;
    std::size_t rows = 0, collisions = 0;
    while (input.read(reinterpret_cast<char*>(q.data()), sizeof(q)))
    {
      state.setJointGroupPositions(group, q.data());
      state.update();
      result.clear();
      scene.checkSelfCollision(request, result, state);
      output.put(result.collision ? 1 : 0);
      collisions += result.collision;
      ++rows;
      if (rows % 20000 == 0)
        std::cerr << "Checked " << rows << " poses" << std::endl;
    }
    output.close();
    if (!input.eof() || input.gcount() != 0 || !output || rows == 0)
      throw std::runtime_error("Incomplete collision input or output");
    std::cout << "MoveIt PlanningScene: " << rows << " samples, " << collisions << " in self-collision\n";
    rclcpp::shutdown();
    return 0;
  }
  catch (const std::exception& error)
  {
    std::cerr << error.what() << '\n';
    rclcpp::shutdown();
    return 1;
  }
}
