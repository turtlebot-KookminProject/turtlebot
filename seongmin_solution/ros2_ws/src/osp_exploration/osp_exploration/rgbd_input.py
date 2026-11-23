"""Pixel-grid checks for RGB and already registered depth."""


def compatible_depth_grid(rgb_size, depth_size, info_size, allow_scaled_depth):
    """Accept the same grid or a full-frame, same-aspect depth grid."""
    if rgb_size != info_size or min(*rgb_size, *depth_size) <= 0:
        return False
    if rgb_size == depth_size:
        return True
    rgb_width, rgb_height = rgb_size
    depth_width, depth_height = depth_size
    return allow_scaled_depth and rgb_width * depth_height == depth_width * rgb_height


def registered_camera_frame(rgb_frame, depth_frame, info_frame):
    """Use the shared image frame when the OAK-D omits it from CameraInfo."""
    if rgb_frame and rgb_frame == depth_frame and info_frame in ('', rgb_frame):
        return rgb_frame
    return ''
