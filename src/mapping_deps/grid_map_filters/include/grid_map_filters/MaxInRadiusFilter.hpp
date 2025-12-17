#ifndef GRID_MAP_FILTERS__MAXINRADIUSFILTER_HPP_
#define GRID_MAP_FILTERS__MAXINRADIUSFILTER_HPP_

#include <filters/filter_base.hpp>
#include <string>

namespace grid_map {

/*!
 * Filter class to compute the Maximal value inside a radius.
 */
template <typename T>
class MaxInRadiusFilter : public filters::FilterBase<T> {
 public:
  /*!
   * Constructor.
   */
  MaxInRadiusFilter();

  /*!
   * Destructor.
   */
  virtual ~MaxInRadiusFilter();

  /*!
   * Configures the filter from parameters on the Parameter Server
   */
  bool configure() override;

  /*!
   * Computes for each value in the input layer the Maximum of all values in a
   * radius around it. Saves this Maximal value in an additional output layer.
   * @param mapIn grid map containing the input layer.
   * @param mapOut grid map containing the original layers and the new layer
   * with the Maximal values.
   */
  bool update(const T& mapIn, T& mapOut) override;

 private:
  //! Radius to take the Maximum in.
  double radius_;

  //! Input layer name.
  std::string inputLayer_;

  //! Output layer name.
  std::string outputLayer_;
};

}  // namespace grid_map
#endif  // GRID_MAP_FILTERS__MAXINRADIUSFILTER_HPP_
