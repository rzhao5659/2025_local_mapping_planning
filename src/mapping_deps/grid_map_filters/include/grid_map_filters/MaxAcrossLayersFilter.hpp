#ifndef GRID_MAP_FILTERS__MAX_ACROSS_LAYERS_FILTER_HPP_
#define GRID_MAP_FILTERS__MAX_ACROSS_LAYERS_FILTER_HPP_

#include <Eigen/Dense>
#include <filters/filter_base.hpp>
#include <string>
#include <vector>

namespace grid_map {

template <class T>
class MaxAcrossLayersFilter : public filters::FilterBase<T> {
 private:
  std::vector<std::string> inputLayers_;
  std::string outputLayer_;

 public:
  MaxAcrossLayersFilter();
  virtual ~MaxAcrossLayersFilter();

  /*!
   * Configures the filter from parameters on the Parameter Server
   */
  bool configure() override;

  /*!
   * Pointwise maximum across layers specified and output this as a new layer.
   * @param mapIn grid map with input layers.
   * @param mapOut grid map containing with input layers and the new layers.
   */
  bool update(const T& mapIn, T& mapOut) override;
};

}  // namespace grid_map
#endif
