#ifndef GRID_MAP_FILTERS__GEOMETRIC_RISK_FILTER_HPP_
#define GRID_MAP_FILTERS__GEOMETRIC_RISK_FILTER_HPP_

#include <Eigen/Dense>
#include <filters/filter_base.hpp>
#include <string>

namespace grid_map {

template <class T>
class GeometricRiskFilter : public filters::FilterBase<T> {
 public:
  GeometricRiskFilter();
  virtual ~GeometricRiskFilter();

  /*!
   * Configures the filter from parameters on the Parameter Server
   */
  bool configure() override;

  /*!
   * Computes and adds `risks` layer.
   * @param mapIn grid map containing the input layer.
   * @param mapOut grid map containing the original layers and the new
   * 'slope_risk' layer.
   */
  bool update(const T& mapIn, T& mapOut) override;

 private:
  const double MIN_COST = 0.0;
  const double MAX_COST = 1.0;
  const double UNKNOWN_COST = NAN;
  std::string elevation_layer_;  // elevation layer name
  double plane_fit_window_size_;
  double step_window_size_;
  double min_inclination_;
  double max_inclination_;
  double min_roughness_;
  double max_roughness_;
  double min_step_;
  double max_step_;

  double lin_interp_x_to_y_(double x, double min_x, double max_x, double min_y, double max_y);
};

}  // namespace grid_map
#endif
