#ifndef GRID_MAP_FILTERCHAIN_HPP_
#define GRID_MAP_FILTERCHAIN_HPP_

#include <filters/filter_chain.hpp>
#include <grid_map_ros/grid_map_ros.hpp>
#include <nav2_msgs/msg/costmap.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <rclcpp/rclcpp.hpp>
#include <string>

#include "grid_map_ros/GridMapRosConverter.hpp"

namespace local_mapping {

/*!
 * Applies a chain of grid map filters to a topic and
 * republishes the resulting grid map.
 */
class FilterChainNode : public rclcpp::Node {
 public:
  /*!
   * Constructor.
   */
  FilterChainNode();

  /*!
   * Destructor.
   */
  virtual ~FilterChainNode();

  /*!
   * Reads and verifies the ROS parameters.
   * @return true if successful.
   */
  bool readParameters();

  /*!
   * Callback method for the incoming grid map message.
   * @param message the incoming message.
   */
  void callback(const grid_map_msgs::msg::GridMap::SharedPtr message);

 private:
  //! Name of the input grid map topic.
  std::string inputTopic_;

  //! Name of the output grid map topic.
  std::string outputTopic_;

  //! Name of the output nav2_msgs::msg::Costmap.msg topic.
  std::string output_costmap_topic_;

  //! Names of all layers to be published in the output grid map.
  std::vector<std::string> layers_to_publish_;

  //! Grid map subscriber
  rclcpp::Subscription<grid_map_msgs::msg::GridMap>::SharedPtr subscriber_;

  //! Grid map publisher.
  rclcpp::Publisher<grid_map_msgs::msg::GridMap>::SharedPtr publisher_;

  //! nav_msgs::msg::OccupancyGrid.msg publisher
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr costmap_publisher_;

  //! Filter chain.
  filters::FilterChain<grid_map::GridMap> filterChain_;

  //! Filter chain parameters name.
  std::string filterChainParametersName_;
};

}  // namespace local_mapping
#endif  // GRID_MAP_FILTERCHAIN_HPP_
