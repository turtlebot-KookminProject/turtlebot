import math
import rclpy
from rclpy.executors import ExternalShutdownException
from .core import transform_point


def apply_tf(point, tf):
    t=tf.transform.translation;q=tf.transform.rotation
    return transform_point(point,(t.x,t.y,t.z),(q.x,q.y,q.z,q.w))


def yaw_of(q):
    return math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))


def main_node(cls):
    rclpy.init();node=cls()
    try:rclpy.spin(node)
    except (KeyboardInterrupt,ExternalShutdownException):pass
    finally:
        if hasattr(node,'close'):
            try:node.close()
            except Exception as exc:node.get_logger().error(f'Shutdown cleanup: {exc}')
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
