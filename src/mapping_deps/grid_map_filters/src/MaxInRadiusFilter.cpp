#include "grid_map_filters/MaxInRadiusFilter.hpp"

#include <grid_map_core/grid_map_core.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <string>

#include "grid_map_cv/utilities.hpp"

namespace grid_map {

template <typename T>
MaxInRadiusFilter<T>::MaxInRadiusFilter() : radius_(0.0) {}

template <typename T>
MaxInRadiusFilter<T>::~MaxInRadiusFilter() {}

template <typename T>
bool MaxInRadiusFilter<T>::configure() {
  ParameterReader param_reader(this->param_prefix_, this->params_interface_);

  if (!param_reader.get(std::string("radius"), radius_)) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "MaxInRadius filter did not find parameter `radius`.");
    return false;
  }

  if (radius_ < 0.0) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "MaxInRadius filter: Radius must be greater than zero.");
    return false;
  }
  RCLCPP_DEBUG(this->logging_interface_->get_logger(), "Radius = %f.", radius_);

  if (!param_reader.get(std::string("input_layer"), inputLayer_)) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "MaxInRadius filter did not find parameter `input_layer`.");
    return false;
  }

  RCLCPP_DEBUG(this->logging_interface_->get_logger(), "MaxInRadius input layer is = %s.",
               inputLayer_.c_str());

  if (!param_reader.get(std::string("output_layer"), outputLayer_)) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "MaxInRadius did not find parameter `output_layer`.");
    return false;
  }

  RCLCPP_DEBUG(this->logging_interface_->get_logger(), "MaxInRadius output_layer = %s.",
               outputLayer_.c_str());
  return true;
}

template <typename T>
bool MaxInRadiusFilter<T>::update(const T& mapIn, T& mapOut) {
  // Add new layer to the elevation map.
  mapOut = mapIn;
  mapOut.add(outputLayer_);

  // First iteration through the elevation map.
  for (grid_map::GridMapIterator iterator(mapOut); !iterator.isPastEnd(); ++iterator) {
    if (!mapOut.isValid(*iterator, inputLayer_)) {
      continue;
    }
    double valueMax = mapOut.at(inputLayer_, *iterator);

    // Requested position (center) of circle in map.
    Eigen::Vector2d center;
    mapOut.getPosition(*iterator, center);

    // Get max value in the circular window.
    for (grid_map::CircleIterator submapIterator(mapOut, center, radius_);
         !submapIterator.isPastEnd(); ++submapIterator) {
      if (!mapOut.isValid(*submapIterator, inputLayer_)) {
        continue;
      }
      double valueAdj = mapOut.at(inputLayer_, *submapIterator);
      if (valueAdj > valueMax) {
        valueMax = valueAdj;
      }
    }
    mapOut.at(outputLayer_, *iterator) = valueMax;
  }

  return true;
}

}  // namespace grid_map

PLUGINLIB_EXPORT_CLASS(grid_map::MaxInRadiusFilter<grid_map::GridMap>,
                       filters::FilterBase<grid_map::GridMap>)
