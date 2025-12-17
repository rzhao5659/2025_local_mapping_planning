#include "grid_map_filters/InpaintWithAvgFilter.hpp"

#include <grid_map_core/grid_map_core.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <string>

#include "grid_map_cv/utilities.hpp"

namespace grid_map {

template <typename T>
InpaintWithAvgFilter<T>::InpaintWithAvgFilter() : radius_(0.0) {}

template <typename T>
InpaintWithAvgFilter<T>::~InpaintWithAvgFilter() {}

template <typename T>
bool InpaintWithAvgFilter<T>::configure() {
  ParameterReader param_reader(this->param_prefix_, this->params_interface_);
  if (!param_reader.get(std::string("radius"), radius_)) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "InpaintWithAvgFilter filter did not find parameter `radius`.");
    return false;
  }

  if (radius_ < 0.0) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "InpaintWithAvgFilter filter: Radius must be greater than zero.");
    return false;
  }

  if (!param_reader.get(std::string("input_layer"), inputLayer_)) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "InpaintWithAvgFilter filter did not find parameter `input_layer`.");
    return false;
  }

  if (!param_reader.get(std::string("output_layer"), outputLayer_)) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "Step filter did not find parameter `output_layer`.");
    return false;
  }

  RCLCPP_INFO(this->logging_interface_->get_logger(), "Radius = %f.", radius_);
  RCLCPP_INFO(this->logging_interface_->get_logger(), "InpaintWithAvgFilter input layer is = %s.",
              inputLayer_.c_str());
  RCLCPP_INFO(this->logging_interface_->get_logger(), "InpaintWithAvgFilter output_layer = %s.",
              outputLayer_.c_str());

  return true;
}

template <typename T>
bool InpaintWithAvgFilter<T>::update(const T& mapIn, T& mapOut) {
  // Add new layer to the elevation map.
  mapOut = mapIn;
  mapOut.add(outputLayer_);
  // Copy elevation layer
  mapOut[outputLayer_] = mapIn[inputLayer_];

  for (grid_map::GridMapIterator iterator(mapOut); !iterator.isPastEnd(); ++iterator) {
    if (mapOut.isValid(*iterator, inputLayer_)) {
      continue;
    }

    double adjAvgValue = 0.0;
    int numValidNeighbors = 0;

    // Get this cell's position
    Eigen::Vector2d center;
    mapOut.getPosition(*iterator, center);

    // Get average height in the circular window.
    for (grid_map::CircleIterator submapIterator(mapOut, center, radius_);
         !submapIterator.isPastEnd(); ++submapIterator) {
      if (!mapOut.isValid(*submapIterator, inputLayer_)) {
        continue;
      }

      numValidNeighbors++;
      double adjValue = mapOut.at(inputLayer_, *submapIterator);
      adjAvgValue += adjValue;
    }

    // Fill this unknown/invalid cell with average if value exist.
    if (numValidNeighbors > 0) {
      adjAvgValue /= numValidNeighbors;
      mapOut.at(outputLayer_, *iterator) = adjAvgValue;
    }
  }

  return true;
}

}  // namespace grid_map

PLUGINLIB_EXPORT_CLASS(grid_map::InpaintWithAvgFilter<grid_map::GridMap>,
                       filters::FilterBase<grid_map::GridMap>)
