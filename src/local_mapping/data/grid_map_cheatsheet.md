```C++
#include <grid_map_ros/grid_map_ros.hpp>
#include <grid_map_msgs/msg/grid_map.hpp>

// Initialize node and publisher.
rclcpp::init(argc, argv);
rclcpp::Node::SharedPtr node = std::make_shared<rclcpp::Node>("grid_map_simple_demo");
auto publisher = node->create_publisher<grid_map_msgs::msg::GridMap>(
"grid_map", rclcpp::QoS(1).transient_local());

// Create grid map.
grid_map::GridMap map({"elevation"});  // One layer
map.setFrameId("map"); //The position of the map is specified as the center of the map relative the its frame
map.setGeometry(grid_map::Length(1.2, 2.0), 0.03);  // 1.2m x 2.0 (width x height) with 0.03m/cell.  [3rd argument is optional, for position of center of the map ]
map.getLength().x()  // Map's width [m]
map.getLength().y()  // Map's height [m]
map.getSize()(0)  // Map's width [number of cells]
map.getSize()(1)  // Map's height [number of cells]
map.getResolution()

// How to read/modify map
for (grid_map::GridMapIterator it(map); !it.isPastEnd(); ++it) {
    grid_map::Position position;

    map.isValid(*it, "elevation") // Validate value is not NAN nor INFINITE by std::isfinite(value)

    map.getPosition(*it, position);  // *it is the cell idx, and returns the position of this cell at `position`
    // map.getIndex(..) retrieve cell index at position.

    // Access cell with at or atPosition:
    // float& at(const std::string& layer, const grid_map::Index& index)
    // float& atPosition(const std::string& layer, const grid_map::Position& position).`
    map.at(
    "elevation",
    *it) = -0.04 + 0.2 * std::sin(3.0 * time.seconds() + 5.0 * position.y()) * position.x();  // Compute the elevation based on `position` and `time` and store it.
}

//Publish grid map object (grid_map::GridMap) to a ROS grid map message (grid_map_msgs::GridMap)
map.setTimestamp(time.nanoseconds());
std::unique_ptr<grid_map_msgs::msg::GridMap> message;
message = grid_map::GridMapRosConverter::toMessage(map);
publisher->publish(std::move(message));

// Layers manipulation
// Adding layers  (Matrix::Random is from Eigen library)
map.add("noise", grid_map::Matrix::Random(map.getSize()(0), map.getSize()(1)));
map.add("constant", 60.0);
map.add("elevation_noisy", map.get("elevation") + map["noise"]);

// Reading layers
map.get("elevation");
map["noise"];

// Extra stuffs: they use these typedefs.
typedef Eigen::Array2i grid_map::Size;
```

Notes:
- You will mostly need to check their API interface directly: https://github.com/ANYbotics/grid_map/blob/humble/grid_map_core/include/grid_map_core/GridMap.hpp

- Grid map's coordinate frame: x (up), y (left), z (follow right hand rule). Origin at center.

- Helper method isInside(...) can be used to ensure that the requested
position is within the bounds of the map. (map.isInside(randomPosition))

- `void move(const grid_map::Position& position)`:  The argument position specifies the new absolute position of the grid map w.r.t.
the grid map frame. This moves map frame not data.

