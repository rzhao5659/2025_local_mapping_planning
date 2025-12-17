## Overview

This repository contains two ros2 packages (see their internal README):
- `local_mapping`
- `planning`

External ROS 2 package dependencies are located in `mapping_deps/`.  
These are mostly forked from third-party with minor changes, except for a few custom filters in `grid_map_filters`. 


## Build
```
rosdep install -y --ignore-src --from-paths src
colcon build
source install/setup.bash 
```

