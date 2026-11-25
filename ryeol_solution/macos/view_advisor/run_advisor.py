"""Run both sensors-only Mac viewpoint nodes with the woo_solution mission clock."""

import argparse

import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor

from mac_viewpoint import ViewAdvisor
from mission_clock import bind_mission_status
from object_advisor import ObjectAdvisor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", default="/oakd/stereo/image_raw")
    parser.add_argument("--info", default="/oakd/rgb/camera_info")
    parser.add_argument("--scan", default="/scan")
    args, ros = parser.parse_known_args()
    rclpy.init(args=ros)
    center = ObjectAdvisor(args.depth, args.info)
    views = ViewAdvisor(args.depth, args.info, args.scan)
    bind_mission_status(views)
    executor = SingleThreadedExecutor()
    executor.add_node(center)
    executor.add_node(views)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        views.destroy_node()
        center.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
