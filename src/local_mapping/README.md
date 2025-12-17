##  Overview

`local_mapping` creates a 2D traversability costmap.

It depends on external ros2 packages `elevation_mapping` and `grid_map`.
- `elevation_mapping` provides a 2.5D height map at `/elevation_map`. Configured by `elevation_mapping_parameters.yaml` in `local_mapping`.
- `grid_map_filter_chain.cpp` node in `local_mapping` filters this map using a chain of filters and produce `/filtered_map`. Configured by `grid_map_filter_chain.yaml` in `local_mapping`.

  The filter chain applies these in order:
  - InpaintWithAvgFilter: For each cell with unknown height, fill it with average height in a circular window.
  - GeometricRiskFilter: For each cell with valid height, fit a local plane, and compute three risks (risk is just cost 0 to 1):
    - step risk: max height - min height.
    - slope risk: angle between normal vector of local plane and map's z axis.
    - roughness risk: height stdev.
  - MaxAcrossLayersFilter:  Aggregates geometric risks by max(step,slope,rough). This gives a single 2D costmap.
  - MaxInRadiusFilter:  Maxpool to inflate costs. 

The `/filtered_map` is a `GridMap` message, containing two layers: `/elevation_inpainted` and `/aggregate_risk`.  You can see the intermediate computations as a layer (configure in `layers_to_publish` inside `grid_map_filter_chain.yaml`)

As final output, `grid_map_filter_chain.cpp` node publishes filtered map's aggregate risk layer as a `nav_msgs/msg/OccupancyGrid` message in `/costmap` topic, to be used as a 2D traversability costmap for our local planners.

## Dependencies

Dependencies that must be colcon built are in `mapping_deps`.

Notes:

- elevation_mapping is a modified clone of https://github.com/Muhammad540/elevation_mapping/tree/main (you don't need to clone it). Deleted unnecessary things from it, fixed some issue that raises error during rosdep install, moved configs and launchs in a cleaner form to this `local_mapping` package. Implementation logic is untouched.

  This node is ran as provided, which publishes a 2.5D height map at `/elevation_map`

- elevation_mapping use `grid_map`, `kindr`, and `kindr_ros` as dependencies.

- `local_mapping` is our own package. Anything you need for launching or configuring is in here.

- `grid_map/grid_map_filters/src` contains provided and custom filters we've implemented.

## Usage

``` bash
ros2 launch local_mapping local_mapping.launch.py rviz:=false
```

One can test filters on a given elevation map (computed from an image in the `local_mapping/data` folder). Need to manually change input_topic to /grid_map in grid_map_filter_chain.yaml.
```bash
ros2 launch local_mapping test_filter_chain.launch.py img:=generated_terrain.png
```