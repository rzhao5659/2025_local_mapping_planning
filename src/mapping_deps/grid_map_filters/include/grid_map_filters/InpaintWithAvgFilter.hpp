#ifndef GRID_MAP_FILTERS__INPAINTWITHAVGFILTER_HPP_
#define GRID_MAP_FILTERS__INPAINTWITHAVGFILTER_HPP_

#include <filters/filter_base.hpp>
#include <string>

namespace grid_map {

/*!
 * Filter class that does inpainting by filling unknown cells that has
 * neighboring valid cells with the avg adj value. It's essentially a
 * modification of AvgInRadiusFilter that operates only on unknown/invalid
 * cells.
 */
template <typename T>
class InpaintWithAvgFilter : public filters::FilterBase<T> {
 public:
  /*!
   * Constructor.
   */
  InpaintWithAvgFilter();

  /*!
   * Destructor.
   */
  virtual ~InpaintWithAvgFilter();

  /*!
   * Configures the filter from parameters on the Parameter Server
   */
  bool configure() override;

  /*!
   * Computes for each INVALID/UNKNOWN value in the input layer the averageof
   * all values in a radius around it. Saves this average value in an additional
   * output layer.
   * @param mapIn grid map containing the input layer.
   * @param mapOut grid map containing the original layers and the new layer
   */
  bool update(const T& mapIn, T& mapOut) override;

 private:
  //! Radius to take the average in.
  double radius_;

  //! Input layer name.
  std::string inputLayer_;

  //! Output layer name.
  std::string outputLayer_;
};

}  // namespace grid_map
#endif  // GRID_MAP_FILTERS__INPAINTWITHAVGFILTER_HPP_
