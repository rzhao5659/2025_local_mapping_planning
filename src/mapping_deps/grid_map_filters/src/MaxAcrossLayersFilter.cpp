#include "grid_map_filters/MaxAcrossLayersFilter.hpp"

#include <Eigen/Dense>
#include <cmath>
#include <grid_map_core/grid_map_core.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <string>

#include "grid_map_cv/utilities.hpp"

namespace grid_map {

template <class T>
MaxAcrossLayersFilter<T>::MaxAcrossLayersFilter() {}

template <class T>
MaxAcrossLayersFilter<T>::~MaxAcrossLayersFilter() {}

template <class T>
bool MaxAcrossLayersFilter<T>::configure() {
  ParameterReader param_reader(this->param_prefix_, this->params_interface_);

  if (!param_reader.get(std::string("input_layers"), inputLayers_)) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "MaxInRadius filter did not find parameter `input_layers`.");
    return false;
  }

  if (!param_reader.get(std::string("output_layer"), outputLayer_)) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "MaxInRadius filter did not find parameter `output_layer`.");
    return false;
  }

  RCLCPP_INFO(this->logging_interface_->get_logger(), "MaxAcrossLayersFilter: Initialized");
  return true;
}

template <class T>
bool MaxAcrossLayersFilter<T>::update(const T& mapIn, T& mapOut) {
  // Validate existence of layers
  for (const auto& layer : inputLayers_) {
    if (!mapIn.exists(layer)) {
      RCLCPP_ERROR(this->logging_interface_->get_logger(),
                   "MaxAcrossLayersFilter failed: Layer %s does not exist.", layer.c_str());
      return false;
    }
  }

  // Make a copy of mapIn and add new layers to the elevation map.
  mapOut = mapIn;
  mapOut.add(outputLayer_);

  for (grid_map::GridMapIterator iterator(mapOut); !iterator.isPastEnd(); ++iterator) {
    // Skip cells with unknown value
    bool unknown_cell = false;
    for (const auto& layer : inputLayers_) {
      if (!mapOut.isValid(*iterator, layer)) {
        mapOut.at(outputLayer_, *iterator) = NAN;
        unknown_cell = true;
        break;
      }
    }

    if (!unknown_cell) {
      // Pointwise max
      double max_val = std::numeric_limits<double>::min();
      for (const auto& layer : inputLayers_) {
        double val_i = mapOut.at(layer, *iterator);
        if (val_i > max_val) {
          max_val = val_i;
        }
      }

      mapOut.at(outputLayer_, *iterator) = max_val;
    }
  }

  return true;
}

}  // namespace grid_map

PLUGINLIB_EXPORT_CLASS(grid_map::MaxAcrossLayersFilter<grid_map::GridMap>,
                       filters::FilterBase<grid_map::GridMap>)
