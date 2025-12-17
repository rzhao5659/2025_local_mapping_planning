// Mostly copied from FilterDemo.cpp from grid_map_demo

#include "local_mapping/grid_map_filter_chain.hpp"

#include <memory>
#include <string>
#include <utility>

namespace local_mapping {

FilterChainNode::FilterChainNode()
    : Node("grid_map_filter_chain"), filterChain_("grid_map::GridMap") {
  if (!readParameters()) {
    return;
  }

  subscriber_ = this->create_subscription<grid_map_msgs::msg::GridMap>(
      inputTopic_, 1, std::bind(&FilterChainNode::callback, this, std::placeholders::_1));

  publisher_ = this->create_publisher<grid_map_msgs::msg::GridMap>(
      outputTopic_, rclcpp::QoS(1).transient_local());

  costmap_publisher_ = this->create_publisher<nav_msgs::msg::OccupancyGrid>(
      output_costmap_topic_, rclcpp::QoS(1).transient_local());

  // Setup filter chain.
  if (filterChain_.configure(filterChainParametersName_, this->get_node_logging_interface(),
                             this->get_node_parameters_interface())) {
    RCLCPP_INFO(this->get_logger(), "Filter chain configured.");
  } else {
    RCLCPP_ERROR(this->get_logger(), "Could not configure the filter chain!");
    rclcpp::shutdown();
    return;
  }
}

FilterChainNode::~FilterChainNode() {}

bool FilterChainNode::readParameters() {
  this->declare_parameter<std::string>("input_topic");
  this->declare_parameter("output_topic", std::string("output"));
  this->declare_parameter("output_costmap_topic", std::string("costmap"));
  this->declare_parameter("filter_chain_parameter_name", std::string("filters"));
  this->declare_parameter("layers_to_publish", std::vector<std::string>());
  this->declare_parameter("cost_threshold", 0.85);

  if (!this->get_parameter("input_topic", inputTopic_)) {
    RCLCPP_ERROR(this->get_logger(), "Could not read parameter `input_topic`.");
    return false;
  }

  this->get_parameter("output_topic", outputTopic_);
  this->get_parameter("filter_chain_parameter_name", filterChainParametersName_);
  this->get_parameter("layers_to_publish", layers_to_publish_);
  this->get_parameter("output_costmap_topic", output_costmap_topic_);

  std::ostringstream message_stream;
  message_stream << "Setting to Configuration::\n"
                 << "  input_topic: " << inputTopic_ << "\n"
                 << "  output_topic: " << outputTopic_ << "\n";
  std::string message = message_stream.str();
  RCLCPP_INFO(this->get_logger(), "%s", message.c_str());
  return true;
}

void FilterChainNode::callback(const grid_map_msgs::msg::GridMap::SharedPtr message) {
  // Convert message to map.
  grid_map::GridMap inputMap;
  grid_map::GridMapRosConverter::fromMessage(*message, inputMap);

  // Apply filters sequentially.
  grid_map::GridMap outputMap;
  if (!filterChain_.update(inputMap, outputMap)) {
    RCLCPP_ERROR(this->get_logger(), "Could not update the grid map filter chain!");
    return;
  }

  // Publish output grid map.
  if (layers_to_publish_.size() != 0) {
    size_t idx = 0;
    std::vector<std::string> output_layers = outputMap.getLayers();
    for (const std::string& layer : output_layers) {
      // Assuming layers_to_publish is ordered.
      if (idx < layers_to_publish_.size() && layer == layers_to_publish_[idx]) {
        idx++;
      } else {
        outputMap.erase(layer);
      }
    }
  }

  std::unique_ptr<grid_map_msgs::msg::GridMap> outputMessage;
  outputMessage = grid_map::GridMapRosConverter::toMessage(outputMap);
  publisher_->publish(std::move(outputMessage));

  // Publish costmap.
  nav_msgs::msg::OccupancyGrid costmap_msg;
  grid_map::GridMapRosConverter::toOccupancyGrid(outputMap, "inflated_aggregate_risk", 0.0, 1.0,
                                                 costmap_msg);
  costmap_publisher_->publish(costmap_msg);
}

}  // namespace local_mapping

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<local_mapping::FilterChainNode>());
  rclcpp::shutdown();
  return 0;
}
