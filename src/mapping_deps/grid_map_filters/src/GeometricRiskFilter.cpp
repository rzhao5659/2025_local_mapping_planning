#include "grid_map_filters/GeometricRiskFilter.hpp"

#include <Eigen/Dense>
#include <cmath>
#include <grid_map_core/GridMapMath.hpp>
#include <grid_map_core/grid_map_core.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <string>

#include "grid_map_cv/utilities.hpp"

namespace grid_map {

template <class T>
GeometricRiskFilter<T>::GeometricRiskFilter() {}

template <class T>
GeometricRiskFilter<T>::~GeometricRiskFilter() {}

template <class T>
bool GeometricRiskFilter<T>::configure() {
  ParameterReader param_reader(this->param_prefix_, this->params_interface_);
  // step_window_size_
  if (!param_reader.get(std::string("step_window_size"), step_window_size_)) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "GeometricRiskFilter filter did not find parameter "
                 "`step_window_size`.");
    return false;
  }
  if (step_window_size_ <= 0.0) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(), "`step_window_size` must be positive.");
    return false;
  }

  // plane_fit_window_size_
  if (!param_reader.get(std::string("plane_fit_window_size"), plane_fit_window_size_)) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "GeometricRiskFilter filter did not find parameter "
                 "`plane_fit_window_size`.");
    return false;
  }
  if (plane_fit_window_size_ <= 0.0) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "`plane_fit_window_size` must be positive.");
    return false;
  }

  // min_inclination_
  if (!param_reader.get(std::string("min_inclination"), min_inclination_)) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "GeometricRiskFilter filter did not find parameter "
                 "`min_inclination`.");
    return false;
  }
  if (min_inclination_ < 0.0) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "GeometricRiskFilter filter: min_inclination must be "
                 "greater than zero.");
    return false;
  }

  // max_inclination_
  if (!param_reader.get(std::string("max_inclination"), max_inclination_)) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "GeometricRiskFilter filter did not find parameter "
                 "`max_inclination`.");
    return false;
  }
  if (max_inclination_ > 90.0) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "GeometricRiskFilter filter: max_inclination must be "
                 "less than 90.0.");
    return false;
  }

  // min_roughness_
  if (!param_reader.get(std::string("min_roughness"), min_roughness_)) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "GeometricRiskFilter filter did not find parameter "
                 "`min_roughness`.");
    return false;
  }
  if (min_roughness_ < 0.0) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "GeometricRiskFilter filter: min_roughness must be "
                 "greater than zero.");
    return false;
  }

  // max_roughness_
  if (!param_reader.get(std::string("max_roughness"), max_roughness_)) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "GeometricRiskFilter filter did not find parameter "
                 "`max_roughness`.");
    return false;
  }

  // min_step_
  if (!param_reader.get(std::string("min_step"), min_step_)) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "GeometricRiskFilter filter did not find parameter "
                 "`min_step`.");
    return false;
  }
  if (min_step_ < 0.0) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "GeometricRiskFilter filter: min_step must be "
                 "greater than zero.");
    return false;
  }

  // max_step_
  if (!param_reader.get(std::string("max_step"), max_step_)) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "GeometricRiskFilter filter did not find parameter "
                 "`max_step`.");
    return false;
  }

  // elevation layer
  if (!param_reader.get(std::string("elevation_layer"), elevation_layer_)) {
    RCLCPP_ERROR(this->logging_interface_->get_logger(),
                 "InpaintWithMinFilter filter did not find parameter "
                 "`elevation_layer`.");
    return false;
  }

  // Logging parameter values
  RCLCPP_INFO(this->logging_interface_->get_logger(), "GeometricRiskFilter: elevation_layer = %s.",
              elevation_layer_.c_str());
  RCLCPP_INFO(this->logging_interface_->get_logger(), "GeometricRiskFilter: step_window_size = %f.",
              step_window_size_);
  RCLCPP_INFO(this->logging_interface_->get_logger(),
              "GeometricRiskFilter: plane_fit_window_size = %f.", plane_fit_window_size_);
  RCLCPP_INFO(this->logging_interface_->get_logger(), "GeometricRiskFilter: min_inclination = %f.",
              min_inclination_);
  RCLCPP_INFO(this->logging_interface_->get_logger(), "GeometricRiskFilter: max_inclination = %f.",
              max_inclination_);
  RCLCPP_INFO(this->logging_interface_->get_logger(), "GeometricRiskFilter: min_roughness = %f.",
              min_roughness_);
  RCLCPP_INFO(this->logging_interface_->get_logger(), "GeometricRiskFilter: max_roughness = %f.",
              max_roughness_);
  RCLCPP_INFO(this->logging_interface_->get_logger(), "GeometricRiskFilter: min_step = %f.",
              min_step_);
  RCLCPP_INFO(this->logging_interface_->get_logger(), "GeometricRiskFilter: max_step = %f.",
              max_step_);
  return true;
}

template <class T>
bool GeometricRiskFilter<T>::update(const T& mapIn, T& mapOut) {
  // Make a copy of mapIn and add new layers to the elevation map.
  mapOut = mapIn;
  mapOut.add("slope_risk");
  mapOut.add("roughness_risk");
  mapOut.add("step_risk");

  // Preallocate auxiliary arrays
  int window_grid_size = this->plane_fit_window_size_ / mapOut.getResolution();
  Eigen::Array2i window(window_grid_size, window_grid_size);
  Eigen::VectorXd heights(window_grid_size * window_grid_size);
  Eigen::MatrixXd positions(window_grid_size * window_grid_size, 3);
  positions.col(2).setOnes();  // positions[:, 2] = 1 to include bias for plane estimation.

  int step_window_grid_size = this->step_window_size_ / mapOut.getResolution();
  Eigen::VectorXd step_heights(step_window_grid_size * step_window_grid_size);
  Eigen::Array2i step_window(step_window_grid_size, step_window_grid_size);

  for (grid_map::GridMapIterator iterator(mapOut); !iterator.isPastEnd(); ++iterator) {
    // Skip cells with unknown heights (NAN values)
    if (!mapOut.isValid(*iterator, this->elevation_layer_)) {
      mapOut.at("slope_risk", *iterator) = this->UNKNOWN_COST;
      mapOut.at("roughness_risk", *iterator) = this->UNKNOWN_COST;
      mapOut.at("step_risk", *iterator) = this->UNKNOWN_COST;
      continue;
    }

    // Extract only valid cells (heights and positions) from the window
    int end_idx = 0;
    Eigen::Array2i top_left_cell_idx = *iterator - window_grid_size / 2;
    for (grid_map::SubmapIterator window_iter(mapOut, top_left_cell_idx, window);
         !window_iter.isPastEnd(); ++window_iter) {
      if (!checkIfIndexInRange(*window_iter, mapOut.getSize()) ||
          !mapOut.isValid(*window_iter, this->elevation_layer_)) {
        continue;
      }

      // Store its height
      heights(end_idx) = mapOut.at(this->elevation_layer_, *window_iter);

      // Store its position.
      Eigen::Vector2d cell_position;
      mapOut.getPosition(*window_iter, cell_position);
      positions.block<1, 2>(end_idx, 0) = cell_position;  // X[end_idx, 0:2]

      end_idx++;
    }

    auto h = heights.topRows(end_idx);
    auto X = positions.topRows(end_idx);

    // Fit a plane h = Xw on these heights -> w_opt = pinv(X)h
    Eigen::MatrixXd pinv_X = X.completeOrthogonalDecomposition().pseudoInverse();
    Eigen::Vector3d w_opt = pinv_X * h;

    // Update slope risk:
    // The normal vector of the plane h - w_opt^Tx = 0 is (-w_opt[0:2], 1).
    // -w_opt[2] is the intercept. Compute the angle between the normal
    // vector and the map's z axis.
    Eigen::Vector3d plane_normal(-w_opt(0), -w_opt(1), 1);
    plane_normal = plane_normal / plane_normal.norm();
    double angle = (180 / M_PI) * acos(plane_normal(2));
    double slope_risk = this->lin_interp_x_to_y_(
        angle, this->min_inclination_, this->max_inclination_, this->MIN_COST, this->MAX_COST);
    mapOut.at("slope_risk", *iterator) = slope_risk;

    // Update roughness risk
    // Roughness is simply height standard deviation from the
    // estimated plane. h - h_plane  = h - Xw_opt
    Eigen::VectorXd height_diff = h - X * w_opt;
    double roughness = std::sqrt((height_diff.dot(height_diff)) / end_idx);
    double roughness_risk = this->lin_interp_x_to_y_(
        roughness, this->min_roughness_, this->max_roughness_, this->MIN_COST, this->MAX_COST);
    mapOut.at("roughness_risk", *iterator) = roughness_risk;

    // Update step risk:
    // step risk is computed as current height - minimum adjacent heights in
    // step window.
    end_idx = 0;
    top_left_cell_idx = *iterator - step_window_grid_size / 2;
    for (grid_map::SubmapIterator window_iter(mapOut, top_left_cell_idx, step_window);
         !window_iter.isPastEnd(); ++window_iter) {
      if (!checkIfIndexInRange(*window_iter, mapOut.getSize()) ||
          !mapOut.isValid(*window_iter, this->elevation_layer_)) {
        continue;
      }
      step_heights(end_idx) = mapOut.at(this->elevation_layer_, *window_iter);
      end_idx++;
    }
    auto valid_step_heights = step_heights.topRows(end_idx);
    Eigen::Vector2d curr_position;
    double curr_height = mapOut.at(this->elevation_layer_, *iterator);
    double min_height = valid_step_heights.minCoeff();
    double step_risk = lin_interp_x_to_y_(curr_height - min_height, this->min_step_,
                                          this->max_step_, this->MIN_COST, this->MAX_COST);
    mapOut.at("step_risk", *iterator) = step_risk;
  }

  return true;
}

template <class T>
double GeometricRiskFilter<T>::lin_interp_x_to_y_(double x,
                                                  double min_x,
                                                  double max_x,
                                                  double min_y,
                                                  double max_y) {
  double y = 0.0;
  if (x < min_x) {
    y = min_y;
  } else if (x > max_x) {
    y = max_y;
  } else {
    y = min_y + (max_y - min_y) / (max_x - min_x) * (x - min_x);
  }
  return y;
}

}  // namespace grid_map

PLUGINLIB_EXPORT_CLASS(grid_map::GeometricRiskFilter<grid_map::GridMap>,
                       filters::FilterBase<grid_map::GridMap>)
