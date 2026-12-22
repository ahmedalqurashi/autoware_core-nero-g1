// Copyright 2026 Nero
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The lane map of a large area takes seconds to load (13 s on the vehicle). These tests run the node as
// the vehicle does (multi-threaded executor) with a map that takes at least 1 s here, and look only at
// when it publishes:
//  - the first trajectory after the map must not wait for the map,
//  - a map that comes while driving must not stop the output, and it must be taken over.

#include "node.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <autoware/route_handler/route_handler.hpp>
#include <autoware_lanelet2_extension/utility/message_conversion.hpp>
#include <autoware_test_utils/autoware_test_utils.hpp>
#include <rclcpp/rclcpp.hpp>

#include <gtest/gtest.h>
#include <lanelet2_core/LaneletMap.h>
#include <lanelet2_core/primitives/Lanelet.h>
#include <rcutils/logging.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace
{
using autoware_map_msgs::msg::LaneletMapBin;
using std::chrono::steady_clock;

double seconds_since(const steady_clock::time_point & t)
{
  return std::chrono::duration<double>(steady_clock::now() - t).count();
}

// rows of 10 m lanelets, each connected to the next, neighbouring rows share a bound
LaneletMapBin make_large_map(const int n)
{
  std::vector<std::vector<lanelet::LineString3d>> bounds(n + 1);
  std::vector<std::vector<lanelet::Point3d>> points(n + 1);
  for (int row = 0; row <= n; ++row) {
    for (int col = 0; col <= n; ++col) {
      points[row].emplace_back(lanelet::utils::getId(), 10.0 * col, 3.5 * row, 0.0);
    }
    for (int col = 0; col < n; ++col) {
      lanelet::LineString3d bound(
        lanelet::utils::getId(), {points[row][col], points[row][col + 1]});
      bound.attributes()["type"] = "line_thin";
      bound.attributes()["subtype"] = "dashed";
      bounds[row].push_back(bound);
    }
  }
  lanelet::Lanelets lanelets;
  for (int row = 0; row < n; ++row) {
    for (int col = 0; col < n; ++col) {
      lanelet::Lanelet lane(lanelet::utils::getId(), bounds[row + 1][col], bounds[row][col]);
      lane.attributes()["type"] = "lanelet";
      lane.attributes()["subtype"] = "road";
      lane.attributes()["location"] = "urban";
      lane.attributes()["participant:vehicle"] = "yes";
      lane.attributes()["one_way"] = "yes";
      lane.attributes()["speed_limit"] = "30";
      lanelets.push_back(lane);
    }
  }
  const lanelet::LaneletMapPtr map = lanelet::utils::createMap(lanelets);
  LaneletMapBin msg;
  lanelet::utils::conversion::toBinMsg(map, &msg);
  msg.header.frame_id = "map";
  msg.version_map_format = "1";
  return msg;
}

// the map and how long the node's own work on it takes on this machine
struct LargeMap
{
  LaneletMapBin msg;
  double build_time{0.0};
};

const LargeMap & large_map()
{
  static const LargeMap map = [] {
    LargeMap m;
    for (int n = 40; m.build_time < 1.0; n = n * 3 / 2) {
      m.msg = make_large_map(n);
      const auto t0 = steady_clock::now();
      const autoware::route_handler::RouteHandler route_handler(m.msg);
      m.build_time = seconds_since(t0);
    }
    return m;
  }();
  return map;
}

std::atomic<int> g_maps_taken_over{0};
void count_map_logs(
  const rcutils_log_location_t * location, int severity, const char * name,
  rcutils_time_point_value_t timestamp, const char * format, va_list * args)
{
  if (std::strstr(format, "lanelet map is ready") != nullptr) ++g_maps_taken_over;
  rcutils_logging_console_output_handler(location, severity, name, timestamp, format, args);
}

class MapLoading : public ::testing::Test
{
protected:
  using Output = autoware_planning_msgs::msg::Trajectory;

  void SetUp() override
  {
    large_map();  // measured before the node runs
    rclcpp::init(0, nullptr);
    rcutils_logging_set_output_handler(count_map_logs);
    g_maps_taken_over = 0;
    target_ = make_target();
    driver_ = std::make_shared<rclcpp::Node>("driver");
    map_pub_ = driver_->create_publisher<LaneletMapBin>(
      name() + "/input/vector_map", rclcpp::QoS{1}.transient_local());
    output_sub_ = driver_->create_subscription<Output>(
      name() + "/output/trajectory", 1, [this](const Output::ConstSharedPtr) {
        ++outputs_;
      });
    accel_pub_ = driver_->create_publisher<geometry_msgs::msg::AccelWithCovarianceStamped>(
      name() + "/input/accel", 1);
    objects_pub_ = driver_->create_publisher<autoware_perception_msgs::msg::PredictedObjects>(
      name() + "/input/dynamic_objects", 1);
    points_pub_ = driver_->create_publisher<sensor_msgs::msg::PointCloud2>(
      name() + "/input/no_ground_pointcloud", rclcpp::SensorDataQoS());
    odometry_pub_ = driver_->create_publisher<nav_msgs::msg::Odometry>(
      name() + "/input/vehicle_odometry", 1);
    grid_pub_ = driver_->create_publisher<nav_msgs::msg::OccupancyGrid>(
      name() + "/input/occupancy_grid", 1);
    tf_pub_ = driver_->create_publisher<tf2_msgs::msg::TFMessage>("/tf", 1);
    input_pub_ = driver_->create_publisher<Input>(name() + "/input/trajectory", 1);
    input_ = make_trajectory();
    executor_ = std::make_unique<rclcpp::executors::MultiThreadedExecutor>(
      rclcpp::ExecutorOptions(), 4);
    executor_->add_node(target_);
    executor_->add_node(driver_);
    spinner_ = std::thread([this] { executor_->spin(); });
  }

  void TearDown() override
  {
    executor_->cancel();
    spinner_.join();
    executor_.reset();
    target_.reset();
    driver_.reset();
    rclcpp::shutdown();
  }

  // the inputs of a running system at 20 Hz; returns the longest time without an output
  double drive(const double duration)
  {
    const auto start = steady_clock::now();
    auto last = start;
    int seen = outputs_;
    double longest = 0.0;
    while (seconds_since(start) < duration) {
      publish_inputs();
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      if (outputs_ != seen) {
        seen = outputs_;
        last = steady_clock::now();
      }
      longest = std::max(longest, seconds_since(last));
    }
    return longest;
  }

  void wait_for_maps(const int n) const
  {
    const auto start = steady_clock::now();
    while (g_maps_taken_over < n && seconds_since(start) < 5.0 * large_map().build_time) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  }

  using Input = autoware_planning_msgs::msg::Trajectory;

  static std::string name() { return "motion_velocity_planner"; }

  static std::shared_ptr<rclcpp::Node> make_target()
  {
    using ament_index_cpp::get_package_share_directory;
    const auto utils = get_package_share_directory("autoware_test_utils") + "/config/";
    const auto smoother = get_package_share_directory("autoware_velocity_smoother") + "/config/";
    rclcpp::NodeOptions options;
    options.parameter_overrides(
      {rclcpp::Parameter("launch_modules", std::vector<std::string>{}),
       rclcpp::Parameter("is_simulation", false)});
    autoware::test_utils::updateNodeOptions(
      options, {utils + "test_common.param.yaml", utils + "test_nearest_search.param.yaml",
                utils + "test_vehicle_info.param.yaml",
                smoother + "default_velocity_smoother.param.yaml", smoother + "Analytical.param.yaml",
                get_package_share_directory("autoware_motion_velocity_planner") +
                  "/config/motion_velocity_planner.param.yaml"});
    return std::make_shared<autoware::motion_velocity_planner::MotionVelocityPlannerNode>(options);
  }

  static Input make_trajectory()
  {
    const auto path = autoware::test_utils::loadPathWithLaneIdInYaml();
    Input trajectory;
    trajectory.header = path.header;
    for (const auto & p : path.points) {
      autoware_planning_msgs::msg::TrajectoryPoint q;
      q.pose = p.point.pose;
      q.longitudinal_velocity_mps = p.point.longitudinal_velocity_mps;
      trajectory.points.push_back(q);
    }
    return trajectory;
  }

  void publish_inputs()
  {
    const auto now = driver_->now();
    tf_pub_->publish(autoware::test_utils::makeTFMsg(driver_, "base_link", "map"));
    geometry_msgs::msg::AccelWithCovarianceStamped accel;
    accel.header.stamp = now;
    accel_pub_->publish(accel);
    autoware_perception_msgs::msg::PredictedObjects objects;
    objects.header.stamp = now;
    objects.header.frame_id = "map";
    objects_pub_->publish(objects);
    sensor_msgs::msg::PointCloud2 points;
    points.header.frame_id = "base_link";
    points_pub_->publish(points);
    auto odometry = autoware::test_utils::makeOdometry();
    odometry.header.stamp = now;
    odometry_pub_->publish(odometry);
    grid_pub_->publish(autoware::test_utils::makeCostMapMsg());
    input_.header.stamp = now;
    input_pub_->publish(input_);
  }

  std::shared_ptr<rclcpp::Node> target_;
  rclcpp::Publisher<geometry_msgs::msg::AccelWithCovarianceStamped>::SharedPtr accel_pub_;
  rclcpp::Publisher<autoware_perception_msgs::msg::PredictedObjects>::SharedPtr objects_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr points_pub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odometry_pub_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr grid_pub_;
  rclcpp::Publisher<tf2_msgs::msg::TFMessage>::SharedPtr tf_pub_;
  rclcpp::Publisher<Input>::SharedPtr input_pub_;
  Input input_;

  std::unique_ptr<rclcpp::executors::MultiThreadedExecutor> executor_;
  std::thread spinner_;
  std::shared_ptr<rclcpp::Node> driver_;
  rclcpp::Publisher<LaneletMapBin>::SharedPtr map_pub_;
  rclcpp::Subscription<Output>::SharedPtr output_sub_;
  std::atomic<int> outputs_{0};
};
}  // namespace

TEST_F(MapLoading, FirstOutputDoesNotWaitForTheMap)
{
  const double build = large_map().build_time;
  map_pub_->publish(large_map().msg);
  wait_for_maps(1);  // minutes on the vehicle: the map comes at the start, the first route when a trip is ordered
  EXPECT_EQ(outputs_, 0);
  const double longest = drive(1.5 * build);
  EXPECT_GT(outputs_, 0);
  EXPECT_LT(longest, 0.5 * build) << "s without output; the map takes " << build << " s";
}

TEST_F(MapLoading, ANewMapDoesNotStopTheOutput)
{
  const double build = large_map().build_time;
  map_pub_->publish(large_map().msg);
  wait_for_maps(1);
  drive(1.5 * build);
  ASSERT_GT(outputs_, 0);
  auto msg = large_map().msg;
  msg.header.stamp = driver_->now();
  map_pub_->publish(msg);
  const double longest = drive(3.0 * build);
  EXPECT_LT(longest, 0.5 * build) << "s without output; the map takes " << build << " s";
  EXPECT_EQ(g_maps_taken_over, 2);
}

TEST_F(MapLoading, StopsCleanlyWhileTheMapLoads)
{
  map_pub_->publish(large_map().msg);
  std::this_thread::sleep_for(std::chrono::duration<double>(0.3 * large_map().build_time));
  EXPECT_EQ(outputs_, 0);  // TearDown stops the executor, destroys the node and ends the process normally
}
