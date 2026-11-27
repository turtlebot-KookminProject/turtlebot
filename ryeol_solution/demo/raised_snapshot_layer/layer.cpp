#include <algorithm>
#include <limits>
#include "nav2_costmap_2d/obstacle_layer.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace tb4_raised_snapshot {
class Layer : public nav2_costmap_2d::ObstacleLayer {
  static constexpr double inf = std::numeric_limits<double>::infinity();
  double prev_x0=inf, prev_y0=inf, prev_x1=-inf, prev_y1=-inf;
public:
  void updateBounds(double x, double y, double yaw, double *xmin, double *ymin,
                    double *xmax, double *ymax) override {
    std::lock_guard<mutex_t> guard(*getMutex());
    // Reset ONLY this plugin. Recompute master + inflation over old AND new bounds.
    default_value_ = nav2_costmap_2d::NO_INFORMATION;
    resetMaps();
    double x0=inf, y0=inf, x1=-inf, y1=-inf;
    ObstacleLayer::updateBounds(x,y,yaw,&x0,&y0,&x1,&y1);
    *xmin=std::min({*xmin,x0,prev_x0}); *ymin=std::min({*ymin,y0,prev_y0});
    *xmax=std::max({*xmax,x1,prev_x1}); *ymax=std::max({*ymax,y1,prev_y1});
    prev_x0=x0; prev_y0=y0; prev_x1=x1; prev_y1=y1;
    auto node=node_.lock();
    if (node) {
      RCLCPP_INFO_THROTTLE(logger_, *node->get_clock(), 30000,
        "raised_snapshot_cells=%zu", static_cast<size_t>(std::count(getCharMap(),
        getCharMap()+getSizeInCellsX()*getSizeInCellsY(),nav2_costmap_2d::LETHAL_OBSTACLE)));
    }
  }
};
}
PLUGINLIB_EXPORT_CLASS(tb4_raised_snapshot::Layer, nav2_costmap_2d::Layer)
