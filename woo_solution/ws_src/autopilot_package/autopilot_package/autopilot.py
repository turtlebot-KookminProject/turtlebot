"""Jazzy / TurtleBot4 adaptation of LuigiVan01/Exploration_TargetLocalisation.

MODIFIED 2026-11-02: replaces random, blocking waypoint/BT-log handling with
reachable frontiers, Nav2 actions, depth observations and bounded mission lifecycle.
The original packages and Apache-2.0 notices are retained in third_party/.
"""
import csv
import json
import math
import os
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from rclpy.qos import qos_profile_sensor_data
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid
from nav2_msgs.action import NavigateToPose, Spin
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener, TransformException
from visualization_msgs.msg import Marker, MarkerArray
from osp_tb4.core import (frontier_goals, approach_goal, corners_in_frame_mask, occupancy_to_pgm, transform_point,
                          coverage_goals, VisibilityPlanner, safe_grid, set_safe_grid_main_component_guard,
                          geodesic_field, world_to_cell, cells_to_world, line_of_sight,
                          snap_target_to_surface, MIN_CONFIRM_EDGE_PX, observation_standoff,
                          needs_inspection, structure_viewpoints, cauchy_irls_point, weighted_unit_normal)
from osp_tb4.readiness import LifecycleReadiness


def _finite_marker_number(value):
    # Check before float(), median or a transform can coerce bools and strings.
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _valid_marker_xyz(point):
    return (isinstance(point, (tuple, list, np.ndarray)) and
            (not isinstance(point, np.ndarray) or point.shape == (3,)) and
            len(point) == 3 and all(_finite_marker_number(v) for v in point))


def _boolean_odom_sample(node, raw):
    """Preserve the live estimate but remember this input only while its sample exists."""
    from weakref import WeakValueDictionary

    point = np.asarray(raw, dtype=float)
    if not hasattr(node, '_boolean_odom_samples'):
        node._boolean_odom_samples = WeakValueDictionary()
    node._boolean_odom_samples[id(point)] = point
    return point


def _final_track_issue(tr, boolean_odom):
    if not _finite_marker_number(tr.get('closest')) or tr['closest'] < 0:
        return 'closest_m'
    # Check every buffer used by point_estimate and by map<-odom re-anchoring.
    for prefix in ('', 'odom_'):
        for name in ('points', 'quality_points', 'clean_quality_points', 'close_points', 'still_close_points'):
            key = prefix + name
            points = tr.get(key, ())
            if not isinstance(points, (list, tuple, deque, np.ndarray)) or any(
                    not _valid_marker_xyz(p) for p in points):
                return key
            if prefix and any(id(p) in boolean_odom for p in points):
                return 'obs_odom_xyz'
    stamps = tr.get('stamps')
    if not stamps or not all(_finite_marker_number(v) for v in (stamps[0], stamps[-1])):
        return 'stamps'
    return None


def _confirmed_report_inputs(mid, tr, diagnostics, boolean_odom):
    """Keep raw map samples, but never re-anchor with a bool coerced to 0 or 1."""
    first = dict(tr)
    clean = dict(tr)
    changed = False
    has_sample = False
    for prefix in ('', 'quality_', 'clean_quality_', 'close_', 'still_close_'):
        key = prefix + 'points'
        points = tr.get(key, ())
        odom = tr.get('odom_' + key, ())
        bad = [i for i, p in enumerate(points) if not _valid_marker_xyz(p)]
        has_sample = has_sample or len(bad) < len(points)
        if bad:
            changed = True
            diagnostics.append({'id': mid, 'field': key, 'bad_indices': bad})
            # Keep associated weights and odom samples aligned with the remaining points.
            weights = prefix or 'point_'
            for k in (key, 'odom_' + key, weights + 'ranges', weights + 'reproj'):
                if k in tr and len(tr[k]) == len(points):
                    clean[k] = [p for i, p in enumerate(tr[k]) if i not in bad]
        if len(odom):
            if any(id(p) in boolean_odom for p in odom):
                # Missing alignment selects the stored map estimate without truncating its buffers.
                first['odom_' + key] = []
            invalid = [i for i, p in enumerate(odom)
                       if i not in bad and (not _valid_marker_xyz(p) or id(p) in boolean_odom)]
            if invalid:
                changed = True
                diagnostics.append({'id': mid, 'field': 'odom_' + key, 'bad_indices': invalid})
                # Fall back to the stored map estimate instead of a corrupted transform.
                clean['odom_' + key] = []
    yield first
    if not changed or not has_sample:
        return
    if not len(clean['points']) and len(clean['quality_points']):
        clean['points'] = clean['quality_points']
        clean['odom_points'] = clean.get('odom_quality_points', ())
        clean['point_ranges'] = clean.get('quality_ranges', ())
        clean['point_reproj'] = clean.get('quality_reproj', ())
    yield clean


def _aligned_odom_retry(tr, boolean_odom):
    """Keep finite odometry even when the paired raw map history has rolled over to NaNs."""
    source = dict(tr)
    for prefix in ('', 'quality_', 'clean_quality_', 'close_', 'still_close_'):
        key = prefix + 'points'
        odom = tr.get('odom_' + key, ())
        points = tr.get(key, ())
        if len(odom) != len(points):
            return None  # no reliable association between observations and their weights
        keep = [i for i, p in enumerate(odom) if id(p) not in boolean_odom and _valid_marker_xyz(p)]
        if len(keep) != len(odom):
            weights = prefix or 'point_'
            for field in (key, 'odom_' + key, weights + 'ranges', weights + 'reproj'):
                if field in tr and len(tr[field]) == len(odom):
                    source[field] = [tr[field][i] for i in keep]
    return source


def _confirmed_report_estimate(node, mid, tr, diagnostics, reanchor_on, reanchor_tf):
    """Current-hypothesis rays survive a rollover of the ordinary observation buffers."""
    if reanchor_tf is not None and getattr(node, 'report_depth_inv_bias_k', 0.0):
        corrected = node._report_depth_estimates(tr, reanchor_tf)
        if corrected is not None:
            return corrected[0], corrected[1], 'latest_map_to_odom'
    boolean_odom = getattr(node, '_boolean_odom_samples', ())
    for source in _confirmed_report_inputs(mid, tr, diagnostics, boolean_odom):
        try:
            pair = node._reanchored_estimates(source, reanchor_tf) if reanchor_tf is not None else None
            if pair is not None and _valid_marker_xyz(pair[0]):
                return pair[0], pair[1], 'latest_map_to_odom'
            # A broken odom estimate must not hide a usable stored map estimate.
            estimate = node.point_estimate(source)
            if not _valid_marker_xyz(estimate):
                continue
            p = node.tf_point(estimate)
            if not _valid_marker_xyz(p):
                continue
        except TransformException:
            break
        except (TypeError, ValueError, ArithmeticError):
            continue
        # Optional odometry metadata cannot veto an already valid map position.
        try:
            odom = node._odom_point_estimate(source) if reanchor_on else None
        except (TypeError, ValueError, ArithmeticError):
            diagnostics.append({'id': mid, 'field': 'odom_xyz'})
            odom = None
        if odom is not None:
            return p, odom, 'stored_map_fallback'
        return p, estimate, 'tf_point'
    # Only after the live and cleaned map estimates failed, retry odometry on
    # its own merits. Never feed these paired raw placeholders to point_estimate.
    if reanchor_tf is not None:
        try:
            retry = _aligned_odom_retry(tr, boolean_odom)
            pair = node._reanchored_estimates(retry, reanchor_tf) if retry is not None else None
        except (TypeError, ValueError, ArithmeticError):
            pair = None
        if pair is not None and all(_valid_marker_xyz(p) for p in pair):
            return pair[0], pair[1], 'latest_map_to_odom'
    diagnostics.append({'id': mid, 'field': 'no_finite_estimate'})
    return None


def _final_tracks(tracks, diagnostics, boolean_odom):
    for mid, tr in tracks.items():
        if tr['confirmed']:
            yield mid, tr
            continue
        if type(mid) is not int or not 0 <= mid < 2**31:
            diagnostics.append({'id': None, 'field': 'id'})
            continue
        issue = _final_track_issue(tr, boolean_odom)
        if issue:
            diagnostics.append({'id': mid, 'field': issue})
            continue
        yield mid, tr


def _sanitize_report_metadata(data, fields, diagnostics, mid=None):
    """Isolate malformed metadata without throwing away valid marker coordinates."""
    for field in fields:
        try:
            json.dumps(data[field], allow_nan=False)
        except (TypeError, ValueError, OverflowError):
            diagnostics.append({'id': mid, 'field': field})
            data[field] = None


def _write_submission_image(node, filename, image, reason):
    path = str(node.out / filename)
    try:
        saved = cv2.imwrite(path, image)
    except (OSError, cv2.error):
        saved = False
    if not saved:
        from errno import EIO

        node._failed_submission_image = filename
        message = f'cv2.imwrite failed for {path}'
        node.get_logger().error(message)
        node.event('submission_image_write_failed', file=filename, reason=reason)
        raise OSError(EIO, message, filename)


def _timeout_rank(t):
    return (-t['quality_observations'], -t['observations'], t['closest_m'], t['id'])


def _timeout_candidates(targets, target_count, confirmed_ids=()):
    """Select final map estimates only. Never promote or mutate a live track."""
    confirmed = set(confirmed_ids)
    confirmed.update(t['id'] for t in targets if t.get('confirmed') is True)
    if type(target_count) is not int or target_count <= len(confirmed):
        return []
    used = {0, 341, 682, 1023, *confirmed}

    def eligible(t):
        mid = t.get('id')
        if (t.get('confirmed') is not False or type(mid) is not int
                or mid < 0 or mid in used):
            return False
        for key in ('quality_observations', 'observations'):
            count = t.get(key)
            if type(count) is not int or count < 1:
                return False
        if not all(_finite_marker_number(t.get(k)) for k in ('x', 'y', 'z', 'closest_m')):
            return False
        return t['closest_m'] >= 0 and -0.7 <= t['z'] <= 1.1

    selected = []
    for t in sorted(filter(eligible, targets), key=_timeout_rank):
        if t['id'] not in used:
            selected.append(t)
            used.add(t['id'])
            if len(selected) == target_count - len(confirmed):
                break
    return selected


def _check_confirmed_alias(node, mid):
    """Call `node._is_confirmed_alias(mid)` with fallback for SimpleNamespace test doubles."""
    fn = getattr(node, '_is_confirmed_alias', None)
    return fn(mid) if callable(fn) else Autopilot._is_confirmed_alias(node, mid)


def _far_alias_clock(node):
    """Node clock in seconds, or None when it is unavailable / not finite (then nothing is suppressed)."""
    now_fn = getattr(node, 'now', None)
    if not callable(now_fn):
        return None
    try:
        now_t = float(now_fn())
    except (TypeError, ValueError):
        return None
    return now_t if math.isfinite(now_t) else None


def _far_alias_clock_epoch(node, now_t):
    """B on only: the current ROS clock epoch. ANY step back below the previous evaluated time (a full reset or a
    partial 150 -> 120 step) starts a new epoch; equal or forward times keep it. A defer / latch start recorded
    in an older epoch is no longer comparable with the clock, so its track is released (never held longer)."""
    epoch = int(getattr(node, '_far_alias_clock_epoch', 0) or 0)
    if now_t is None:
        return epoch
    last_t = getattr(node, '_far_alias_clock_last', None)
    if last_t is not None and now_t < last_t:
        epoch += 1
        node._far_alias_clock_epoch = epoch
    node._far_alias_clock_last = now_t
    return epoch


def _far_alias_pass(node, mid, tr, tr_closest, confirmed_entries):
    """Far-alias pass (`far_alias_suppress_enabled`, default OFF; W10 §25.8).

    A track that has never had a quality observation (`quality_points` empty) and was only ever seen
    from beyond `far_alias_min_range_m` (`closest`: the minimum robot-to-detection planar range, from
    depth + odom) is treated as an alias of a CONFIRMED marker whose estimate lies within
    `far_alias_radius_m` (same "confirmed was seen better" test as pass 1). Tracks that are not near a
    confirmed marker are never touched: this is not a range gate.

    Only a FINITE measured `closest` counts: a missing range or the +inf a TF failure / track reseed
    records never latches and releases a latched track. A track whose hypothesis was re-initialised
    (`hypothesis_gen` > 0 or changed since the latch) or that the Fix G ghost guard already released is
    never latched. A latch needs a finite node clock and is bounded in time: it shares the Fix G clock
    (`_ghost_defer_since`, seeded at the first latch if Fix G has not deferred the track yet) and expires
    `far_alias_max_suppress_s` after it (capped by `ghost_track_defer_max_s` when Fix G is on), so the
    Fix G 45 s recheck is never lost. A node clock that steps BACKWARD (`_far_alias_clock_epoch`: below the
    previous evaluated time, whether past the shared start (ROS time reset) or only partly, e.g.
    110 -> 150 -> 120) makes that shared start stale: the track never latches and a latched track is released
    at once ('clock_backward'). With B on, Fix G also releases a track whose defer start is stale and re-anchors
    it as already expired, so repeated steps back (150 <-> 120, a second reset) never defer it again.

    The decision is latched per track (hysteresis). A latched track is released when it gets
    `far_alias_release_quality_obs` quality observations, when it is seen from
    <= `far_alias_release_range_m`, when its estimate moves beyond `far_alias_release_radius_m` of the
    latched confirmed marker (or that marker's estimate is unavailable), when the planner has no other
    work (the Fix G idle signals), on timeout, on a lost range measurement, or on re-initialisation.
    EVERY release is permanent for that track id, so it cannot ping-pong between adjacent confirmed
    markers or re-latch after a reseed.
    Inputs are live track state only (detections, depth, odom/TF), never world/seed/ground truth.
    """
    q_cnt = len(tr.get('quality_points') or ())
    min_range = float(getattr(node, 'far_alias_min_range_m', 4.5))
    radius = float(getattr(node, 'far_alias_radius_m', 1.0))
    rel_range = float(getattr(node, 'far_alias_release_range_m', 4.0))
    rel_radius = float(getattr(node, 'far_alias_release_radius_m', 1.25))
    rel_q = max(1, int(getattr(node, 'far_alias_release_quality_obs', 1)))
    max_s = float(getattr(node, 'far_alias_max_suppress_s', 45.0))
    if bool(getattr(node, 'ghost_track_confirm_guard', False)):
        ghost_max_s = float(getattr(node, 'ghost_track_defer_max_s', 45.0))
        if ghost_max_s > 0.0:
            max_s = min(max_s, ghost_max_s)
    latched = getattr(node, '_far_alias_latched', None)
    if latched is None:
        latched = node._far_alias_latched = {}
    latch_gen = getattr(node, '_far_alias_latch_gen', None)
    if latch_gen is None:
        latch_gen = node._far_alias_latch_gen = {}
    released = getattr(node, '_far_alias_released', None)
    if released is None:
        released = node._far_alias_released = set()
    since_map = getattr(node, '_ghost_defer_since', None)     # shared with Fix G (pass 2)
    if since_map is None:
        since_map = node._ghost_defer_since = {}
    emit = getattr(node, 'event', None)
    emit = emit if callable(emit) else None
    try:
        closest = float(tr_closest)
    except (TypeError, ValueError):
        closest = float('inf')
    measured = math.isfinite(closest)
    hyp_gen = int(tr.get('hypothesis_gen', 0) or 0)
    now_t = _far_alias_clock(node)
    epoch = _far_alias_clock_epoch(node, now_t)
    since_epoch = getattr(node, '_far_alias_since_epoch', None)    # epoch of each shared start (B on only)
    if since_epoch is None:
        since_epoch = node._far_alias_since_epoch = {}
    dists = {cid: dist for cid, _ctr, dist in confirmed_entries}
    idle = bool(getattr(node, '_ghost_defer_no_other_work', False) or getattr(node, '_idle_plan_empty', False))
    cid = latched.get(mid)
    if cid is not None:
        dist = dists.get(cid)
        since = since_map.get(mid)
        held_s = (now_t - since) if (now_t is not None and since is not None) else None
        if latch_gen.get(mid) != hyp_gen:
            reason = 'reinit'
        elif not measured:
            reason = 'unmeasured'
        elif held_s is None or not math.isfinite(held_s):
            reason = 'no_clock'
        elif held_s < 0.0 or since_epoch.get(mid, epoch) != epoch:
            reason = 'clock_backward'                   # ROS clock stepped back: never stretch the 45 s bound
        elif not (max_s > 0.0 and held_s < max_s):
            reason = 'timeout'
        elif q_cnt >= rel_q:
            reason = 'quality'
        elif not closest > rel_range:
            reason = 'range'
        elif dist is None:
            reason = 'confirmed_unavailable'
        elif dist > rel_radius:
            reason = 'radius'
        elif idle:
            reason = 'no_other_work'
        else:
            return True
        latched.pop(mid, None)
        latch_gen.pop(mid, None)
        released.add(mid)
        if emit is not None:
            emit('far_alias_released', id=mid, confirmed_id=cid, reason=reason,
                 dist_m=None if dist is None else round(float(dist), 3),
                 closest_m=round(closest, 2) if measured else None, quality_observations=q_cnt,
                 held_s=None if held_s is None or not math.isfinite(held_s) else round(float(held_s), 2))
        return False
    if (mid in released or q_cnt > 0 or not measured or not closest > min_range or idle
            or hyp_gen != 0 or now_t is None
            or mid in (getattr(node, '_released_ghost_tracks', None) or ())):
        return False
    best = None
    for c_id, ctr, dist in confirmed_entries:
        if dist > radius:
            continue
        if not (closest > ctr.get('closest', float('inf')) + 0.30
                or len(ctr.get('quality_points') or ()) >= 20):
            continue
        if best is None or dist < best[1]:
            best = (c_id, dist)
    if best is None:
        return False
    since = since_map.get(mid, now_t)
    if mid in since_map and since_epoch.get(mid, epoch) != epoch:
        return False                                    # shared start predates a clock step back
    if not (max_s > 0.0 and math.isfinite(since) and 0.0 <= now_t - since < max_s):
        return False                                    # shared Fix G clock ran out or went backward
    if mid not in since_map:
        since_epoch[mid] = epoch
    since_map[mid] = since
    latched[mid] = best[0]
    latch_gen[mid] = hyp_gen
    if emit is not None:
        emit('far_alias_suppressed', id=mid, confirmed_id=best[0], dist_m=round(float(best[1]), 3),
             closest_m=round(closest, 2), observations=len(tr.get('points') or ()),
             quality_observations=q_cnt)
    return True


APPROACH_CAM_BACK_M = 0.0596
APPROACH_XY_TOL_M = 0.125
APPROACH_YAW_TOL_RAD = 0.155
APPROACH_FRAME_MARGIN_PX = 4.0
APPROACH_RETRY_BEARINGS = (
    0.0,
    math.radians(22.0),
    math.radians(-22.0),
    math.radians(38.0),
    math.radians(-38.0),
)


def approach_framing_min_distance(height_m, size_m, intrinsics, height_px=None, near_margin=0.14):
    """Smallest base distance keeping the full marker (+margin) in frame at worst-case inward stop."""
    if intrinsics is None or not (size_m and float(size_m) > 0.0) or not math.isfinite(float(height_m)):
        return 0.65
    fy = float(intrinsics[1, 1])
    cy = float(intrinsics[1, 2])
    img_h = float(height_px) if height_px else 2.0 * cy
    if not (fy > 0.0 and img_h > 0.0 and 6.0 < cy < img_h - 6.0):
        return 0.65
    above = float(height_m) + 0.55 * float(size_m) - 0.24353
    below = 0.24353 - (float(height_m) - 0.55 * float(size_m))
    n_margin = max(0.12, float(near_margin))
    req = max(
        above / (cy - 6.0) if above > 0.0 else 0.0,
        below / (img_h - cy - 6.0) if below > 0.0 else 0.0,
    ) * fy - APPROACH_CAM_BACK_M + n_margin
    return max(0.65, float(req))


def _approach_cache_valid(grid, resolution, origin, robot_xy, target_xy, goal,
                          min_dist, max_dist, require_visibility,
                          surface_normal=None, framing_spec=None):
    """Re-validate a cached approach goal against current raw & snapped target bounds, 4-corner framing, and LOS."""
    if goal is None:
        return False
    goal_xy = np.asarray(goal, dtype=float)[:2]
    raw_target = np.asarray(target_xy, dtype=float)[:2]
    snapped = snap_target_to_surface(grid, resolution, origin, raw_target, robot_xy=robot_xy, max_snap=1.0)
    d_raw = float(np.linalg.norm(goal_xy - raw_target))
    d_snap = float(np.linalg.norm(goal_xy - snapped))
    if max(d_raw, d_snap) >= max_dist:
        return False
    if framing_spec is not None:
        if d_snap <= 0.65:
            return False
        fz, fsize, fk, fw, fh, fxy_tol, fyaw_tol, fmargin_px = framing_spec
        if not bool(corners_in_frame_mask(
            goal_xy[None, :], raw_target, fz, fsize, surface_normal, fk, fw, fh,
            aim_xy=raw_target, xy_tol=fxy_tol, yaw_tol=fyaw_tol, margin_px=fmargin_px,
        )[0]):
            return False
        if float(np.linalg.norm(snapped - raw_target)) > 1e-4:
            if not bool(corners_in_frame_mask(
                goal_xy[None, :], snapped, fz, fsize, surface_normal, fk, fw, fh,
                aim_xy=raw_target, xy_tol=fxy_tol, yaw_tol=fyaw_tol, margin_px=fmargin_px,
            )[0]):
                return False
    elif min_dist > 0.65:
        if min(d_raw, d_snap) < min_dist:
            return False
    elif d_snap <= 0.65:
        return False
    if require_visibility:
        if line_of_sight(grid, resolution, origin, goal_xy, snapped):
            return True
        if d_snap > 0.25:
            step_back = min(d_snap * 0.5, max(0.12, 2.0 * resolution))
            aim = snapped - step_back * (snapped - goal_xy) / d_snap
            if line_of_sight(grid, resolution, origin, goal_xy, aim, endpoint_margin=0.0):
                return True
        return False
    return True


def reacquire_view(grid, resolution, origin, robot, target, normal, preferred, size,
                   intrinsics, height_px, previous, eligible, path_budget, *,
                   max_distance=1.75, near_margin=None):
    """Choose a known, reachable front-side cell with a readable range and a clear ray."""
    if intrinsics is None or normal is None or not size > 0 or path_budget < 0:
        return None
    fx, fy, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[1, 2]
    if not (fx > 0 and fy > 0 and height_px and 6 < cy < height_px - 6):
        return None
    # OAK-D optical centre and goal tolerance used by the demo framing model.
    # Never lower the framing floor below the worst-case inward stop within tolerance.
    above = target[2] + .55 * size - .24353
    below = .24353 - (target[2] - .55 * size)
    n_margin = .10 if near_margin is None else max(.10, float(near_margin))
    near = max(.65, max(above / (cy - 6), below / (height_px - cy - 6)) * fy - .0596 + n_margin)
    max_dist = max(0.75, float(max_distance))
    reachable = safe_grid(grid, resolution, robot, origin)
    rows, cols = np.nonzero(reachable)
    xy = cells_to_world(rows, cols, resolution, origin)
    delta = xy - target[:2]
    distance = np.linalg.norm(delta, axis=1)
    incidence = (delta[:, 0] * normal[0] + delta[:, 1] * normal[1]) / np.maximum(distance, 1e-8)
    predicted_edge = fx * size * incidence / (distance + .0596 + .10)
    base_near = 0.65 if near_margin is not None else near
    keep = ((distance >= base_near) & (distance <= max_dist) & (incidence > .7)
            & (predicted_edge >= MIN_CONFIRM_EDGE_PX + 1))
    for old in previous:
        keep &= np.linalg.norm(xy - old, axis=1) >= .35
    if near_margin is not None and np.any(keep):
        idx_k = np.flatnonzero(keep)
        f_ok = corners_in_frame_mask(
            xy[idx_k], target[:2], float(target[2]), float(size), normal, intrinsics,
            width_px=None, height_px=height_px, aim_xy=target[:2],
            xy_tol=APPROACH_XY_TOL_M, yaw_tol=APPROACH_YAW_TOL_RAD,
            margin_px=APPROACH_FRAME_MARGIN_PX,
        )
        keep[idx_k[~f_ok]] = False
    xy, rows, cols = xy[keep], rows[keep], cols[keep]
    if not len(xy):
        return None
    allowed = eligible(xy)
    xy, rows, cols = xy[allowed], rows[allowed], cols[allowed]
    if not len(xy):
        return None
    path = geodesic_field(reachable, resolution, origin, robot)[rows, cols]
    # Prefer the short path while penalizing grazing views and framing extremes.
    score = path + .55 * abs(distance[keep][allowed] - preferred) + .6 * (1 - incidence[keep][allowed])
    for i in np.argsort(np.where(path <= path_budget, score, np.inf), kind='stable'):
        if not np.isfinite(path[i]) or path[i] > path_budget:
            break
        if line_of_sight(grid, resolution, origin, xy[i], target[:2]):
            return xy[i], float(path[i])
    return None


@dataclass
class _StructureAction:
    future: object
    pair: tuple           # (confirmed source ID, unique queued sibling)
    continuation: object  # exact next weave queue entry, or None at the actual endpoint
    handle: object = None


class Autopilot(Node):
    def __init__(self):
        super().__init__('autopilot')
        for name, value in [('output_dir', '/tmp/osp_results'), ('time_limit', 600.),
                            ('target_count', 3), ('autostart', True),
                            ('mission_mode', 'adaptive')]:
            self.declare_parameter(name, value)
        self.out = Path(self.get_parameter('output_dir').value)
        self.out.mkdir(parents=True, exist_ok=True)
        self.limit = self.get_parameter('time_limit').value
        self.target_count = self.get_parameter('target_count').value
        self.timeout_promote_candidates = self.declare_parameter(
            'timeout_promote_candidates', os.getenv('TB4_TIMEOUT_PROMOTE_CANDIDATES', '0') == '1').value
        self.requested = self.get_parameter('autostart').value
        self.timeout_promote_skip_on_abort = self.declare_parameter('timeout_promote_skip_on_abort', False).value
        self.run_meta_diagnostics_enabled = self.declare_parameter('run_meta_diagnostics_enabled', False).value
        if getattr(self, 'run_meta_diagnostics_enabled', False) is True:
            self.field_arm = self.declare_parameter('field_arm', '').value
        self.adaptive = self.get_parameter('mission_mode').value == 'adaptive'
        self.marker_reacquire = self.declare_parameter('marker_reacquire', False).value
        self.structure_pair_retire = self.declare_parameter('structure_pair_retire', False).value
        if type(self.structure_pair_retire) is not bool:
            raise ValueError('structure_pair_retire must be a boolean')
        self.irls_marker_fusion = bool(self.declare_parameter('irls_marker_fusion', False).value)
        self.close_range_fusion_m = max(0.0, float(self.declare_parameter('close_range_fusion_m', 0.0).value))
        self.close_range_min_samples = max(2, int(self.declare_parameter('close_range_min_samples', 3).value))
        self.close_fusion_max_w = max(0.0, float(self.declare_parameter('close_fusion_max_w', 0.0).value))
        self.still_close_hold_s = max(0.0, float(self.declare_parameter('still_close_hold_s', 0.0).value))
        self.final_close_refine_s = max(0.0, float(self.declare_parameter('final_close_refine_s', 0.0).value))
        self.final_close_refine_dist_m = max(0.0, float(self.declare_parameter('final_close_refine_dist_m', 0.0).value))
        self.final_close_refine_min_samples = max(0, int(self.declare_parameter('final_close_refine_min_samples', 0).value))
        self.confirm_close_gate = bool(self.declare_parameter('confirm_close_gate', False).value)
        self.confirm_close_min_obs = max(1, int(self.declare_parameter('confirm_close_min_obs', 4).value))
        self.confirm_close_range_m = float(self.declare_parameter('confirm_close_range_m', 1.9).value)
        if not math.isfinite(self.confirm_close_range_m) or self.confirm_close_range_m <= 0.0:
            raise ValueError('confirm_close_range_m must be finite and positive')
        self.confirm_final_still_hold_s = float(self.declare_parameter('confirm_final_still_hold_s', 0.5).value)
        if not math.isfinite(self.confirm_final_still_hold_s) or self.confirm_final_still_hold_s < 0.0:
            raise ValueError('confirm_final_still_hold_s must be finite and >= 0.0')
        self.confirm_close_fallback_s = float(self.declare_parameter('confirm_close_fallback_s', 30.0).value)
        if not math.isfinite(self.confirm_close_fallback_s) or self.confirm_close_fallback_s <= 0.0:
            raise ValueError('confirm_close_fallback_s must be finite and positive')
        self.r1_hypothesis_jump_m = 0.50
        self._approach_hypothesis = None
        self.cancel_approach_on_confirm = bool(
            self.declare_parameter('cancel_approach_on_confirm', False).value)
        self.cancel_approach_max_dist_m = float(
            self.declare_parameter('cancel_approach_max_dist_m', 1.70).value)
        if not math.isfinite(self.cancel_approach_max_dist_m) or self.cancel_approach_max_dist_m <= 0.0:
            raise ValueError('cancel_approach_max_dist_m must be finite and positive')
        self.cancel_approach_still_hold_s = float(
            self.declare_parameter('cancel_approach_still_hold_s', 0.5).value)
        if not math.isfinite(self.cancel_approach_still_hold_s) or self.cancel_approach_still_hold_s < 0.0:
            raise ValueError('cancel_approach_still_hold_s must be finite and >= 0.0')
        self.cancel_approach_final_refine_dist_m = float(
            self.declare_parameter('cancel_approach_final_refine_dist_m', 1.65).value)
        if (not math.isfinite(self.cancel_approach_final_refine_dist_m)
                or self.cancel_approach_final_refine_dist_m <= 0.0):
            raise ValueError('cancel_approach_final_refine_dist_m must be finite and positive')
        self._approach_confirm_cancelled_handle = None
        self._approach_confirm_cancelled_pending = False
        self._approach_confirm_cancelled_req = None
        self._approach_confirm_cancelled_seq = None
        self._approach_confirm_cancelled_id = None
        self.track_odom_reanchor = bool(self.declare_parameter('track_odom_reanchor', False).value)
        self._declare_report_depth()
        self.approach_standoff_max_m = float(self.declare_parameter('approach_standoff_max_m', 1.3).value)
        if not math.isfinite(self.approach_standoff_max_m) or self.approach_standoff_max_m < 0.8:
            raise ValueError('approach_standoff_max_m must be finite and >= 0.8')
        self.confirm_max_range_m = float(self.declare_parameter('confirm_max_range_m', 1.9).value)
        if not math.isfinite(self.confirm_max_range_m) or self.confirm_max_range_m <= 0.0:
            raise ValueError('confirm_max_range_m must be finite and positive')
        self.approach_confirm_range_cap = bool(self.declare_parameter('approach_confirm_range_cap', False).value)
        self.approach_confirm_margin_m = float(self.declare_parameter('approach_confirm_margin_m', 0.14).value)
        if (not math.isfinite(self.approach_confirm_margin_m)
                or self.approach_confirm_margin_m < 0.0 or self.approach_confirm_margin_m >= 0.8):
            raise ValueError('approach_confirm_margin_m must be finite and in [0.0, 0.8)')
        self.approach_bearing_cycle = bool(self.declare_parameter('approach_bearing_cycle', False).value)
        self.approach_retry_cap_enabled = bool(
            self.declare_parameter('approach_retry_cap_enabled', False).value)
        self.approach_retry_min_angle_deg = float(
            self.declare_parameter('approach_retry_min_angle_deg', 30.0).value)
        if (not math.isfinite(self.approach_retry_min_angle_deg)
                or self.approach_retry_min_angle_deg < 0.0 or self.approach_retry_min_angle_deg >= 180.0):
            raise ValueError('approach_retry_min_angle_deg must be finite and in [0.0, 180.0)')
        self._approach_goal_xy = None
        self.safe_grid_main_component_guard = bool(self.declare_parameter('safe_grid_main_component_guard', False).value)
        set_safe_grid_main_component_guard(self.safe_grid_main_component_guard)
        self.goal_clearance_quantization_pad = bool(
            self.declare_parameter('goal_clearance_quantization_pad', False).value)
        self.approach_goal_clearance = float(self.declare_parameter('approach_goal_clearance', 0.0).value)
        if not math.isfinite(self.approach_goal_clearance) or self.approach_goal_clearance < 0.0:
            raise ValueError('approach_goal_clearance must be finite and >= 0.0')
        self.frontier_goal_clearance = float(self.declare_parameter('frontier_goal_clearance', 0.0).value)
        if not math.isfinite(self.frontier_goal_clearance) or self.frontier_goal_clearance < 0.0:
            raise ValueError('frontier_goal_clearance must be finite and >= 0.0')
        self._final_refine_until = None
        self._final_still_hold_until = None
        self._final_still_hold_cap = None
        self._last_confirmed_id = None
        self._dispatch_pair = None
        self._structure_action = None
        self.capture_ranges = {}
        self.reacquire_height_px = None
        self.visibility = VisibilityPlanner()
        self.bridge = CvBridge()
        self.camera_k = None
        self.last_depth = -100.
        self.last_full_scan = -100.
        self.timings = {}
        self.approach_cache = {}
        self._approach_cache_version = -1
        self._target_framing_min = {}
        self.map_version = 0
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.spin = ActionClient(self, Spin, 'spin')
        self.navigation_readiness=LifecycleReadiness(self)
        self.create_timer(1.,self.navigation_readiness.poll,clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.map_msg = None
        self.started = None
        self.finished = False
        self.goal = None
        self.pending = False
        self.action_kind = None
        self.action_start = 0.
        self.action_timeout = 45.
        self.cancel_requested = False
        self.need_scan = True
        self.force_scan = False
        self.scan_is_full=False
        self.pending_structures=deque()
        self.local_views=deque()
        self.inspected_structures=[]
        self.observe_until = 0.
        self.tracks = {}
        self._suppressed_aliases = set()
        self.visited = deque(maxlen=35)
        self.observed = []
        self.attempts = {}
        self.targeting = None
        self.last_status = -10.
        self.last_clock = 0.
        self.clock_wall = time.monotonic()
        self.events = []
        latch = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                           reliability=ReliabilityPolicy.RELIABLE)
        self.stop = self.create_publisher(Bool, '/mission/stop', latch)
        if getattr(self, 'run_meta_diagnostics_enabled', False) is True:
            from autopilot_package import run_policy
            self.create_subscription(Bool, '/mission/stop', lambda msg: run_policy.observe_stop(self, msg), latch)
        self.status_pub = self.create_publisher(String, '/mission/status', latch)
        self.markers = self.create_publisher(MarkerArray, '/aruco_average_positions', latch)
        self.velocity = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, latch)
        callback = self._capture_observations if self.marker_reacquire else self.observations
        self.create_subscription(MarkerArray, '/aruco/observations', callback, 10)
        if self.adaptive or self.marker_reacquire:
            self.create_subscription(CameraInfo, '/oakd/rgb/camera_info', self.camera_info, qos_profile_sensor_data)
        if self.adaptive:
            self.create_subscription(Image, '/oakd/stereo/image_raw', self.observe_depth, qos_profile_sensor_data)
        self.create_service(Trigger, '/mission/start', self.start_service)
        self.create_service(Trigger, '/mission/abort', self.abort_service)
        self.create_timer(.2, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def now(self):
        return self.get_clock().now().nanoseconds*1e-9

    def event(self, event, **kwargs):
        data = dict(time=self.now(), event=event, **kwargs)
        if (getattr(self, 'timeout_promote_candidates', False) is True and getattr(self, 'finished', False)
                and not _finite_marker_number(data['time'])):
            data['time'] = None
        self.events.append(data)
        if (getattr(self, 'run_meta_diagnostics_enabled', False) is True
                and (getattr(self, '_terminal_stopping', False) or getattr(self, '_terminal_log', False)
                     or getattr(self, '_lease_warning_released', False)
                     or getattr(self, '_lease_warning_pending', None) is not None)):
            from autopilot_package import run_policy
            run_policy.log_terminal_event(self, data)
            return
        self.get_logger().info(json.dumps(data))
        with (self.out/'events.jsonl').open('a') as f:
            f.write(json.dumps(data)+'\n')

    def on_map(self, msg):
        self.map_msg = msg
        self.map_version += 1

    def camera_info(self, msg):
        self.camera_k = np.asarray(msg.k).reshape(3, 3)
        self.reacquire_height_px = msg.height

    def observe_depth(self, msg):
        ts = msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        if self.camera_k is None or ts-self.last_depth < .4 or self.finished:
            return
        self.last_depth = ts
        try:
            tr = self.tf.lookup_transform('map', msg.header.frame_id,
                                          rclpy.time.Time.from_msg(msg.header.stamp)).transform
        except TransformException:
            return
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        if msg.encoding == '16UC1':
            depth = depth.astype(np.float32)*.001
        elif msg.encoding != '32FC1':
            return
        stride = max(12, round(depth.shape[1]/640*12))
        row, col = np.mgrid[stride//2:depth.shape[0]:stride, stride//2:depth.shape[1]:stride]
        z = depth[row, col]
        valid = np.isfinite(z)&(z > .2)&(z < self.visibility.max_range)
        k = self.camera_k
        points = np.column_stack(((col[valid]-k[0, 2])*z[valid]/k[0, 0],
                                  (row[valid]-k[1, 2])*z[valid]/k[1, 1], z[valid]))
        t, q = tr.translation, tr.rotation
        points = transform_point(points, [t.x, t.y, t.z], [q.x, q.y, q.z, q.w])
        points = points[(points[:, 2] > .15)&(points[:, 2] < 1.3)]
        self.visibility.observe_points(points)

    def measured(self, name, function):
        start = time.perf_counter()
        value = function()
        self.timings.setdefault(name, []).append((time.perf_counter()-start)*1000.)
        return value

    def _approach_max_distance(self, legacy_max=1.8):
        if not bool(getattr(self, 'approach_confirm_range_cap', False)):
            return float(legacy_max)
        confirm_max = float(getattr(self, 'confirm_max_range_m', 1.9))
        margin = float(getattr(self, 'approach_confirm_margin_m', 0.14))
        return max(0.75, min(float(legacy_max), confirm_max - APPROACH_CAM_BACK_M - margin))

    def _reacquire_near_margin(self):
        return max(0.12, float(getattr(self, 'approach_confirm_margin_m', 0.14)))

    def _approach_track_size(self, track):
        fn = getattr(self, '_size_estimate', None)
        size = fn(track) if callable(fn) else Autopilot._size_estimate(self, track)
        if size <= 0.0 and getattr(self, 'size_agnostic', False):
            size = float(getattr(self, 'size_max', 0.0) or 0.0)
        return float(size)

    def _approach_min_distance(self, height_m, size_m):
        if not bool(getattr(self, 'approach_confirm_range_cap', False)):
            return 0.65
        k = getattr(self, 'camera_k', None)
        img_h = getattr(self, 'camera_height_px', None) or getattr(self, 'reacquire_height_px', None)
        near_fn = getattr(self, '_reacquire_near_margin', None)
        near_m = near_fn() if callable(near_fn) else Autopilot._reacquire_near_margin(self)
        return approach_framing_min_distance(height_m, size_m, k, height_px=img_h, near_margin=near_m)

    def _approach_framing_spec(self, height_m, size_m):
        if not bool(getattr(self, 'approach_confirm_range_cap', False)):
            return None
        k = getattr(self, 'camera_k', None)
        if k is None or not (size_m and float(size_m) > 0.0) or not math.isfinite(float(height_m)):
            return None
        img_h = getattr(self, 'camera_height_px', None) or getattr(self, 'reacquire_height_px', None)
        img_w = getattr(self, 'camera_width_px', None)
        return (
            float(height_m),
            float(size_m),
            k,
            img_w,
            img_h,
            APPROACH_XY_TOL_M,
            APPROACH_YAW_TOL_RAD,
            APPROACH_FRAME_MARGIN_PX,
        )

    def _record_target_framing(self, target_xy, standoff, min_dist, height_m=None, size_m=None):
        store = getattr(self, '_target_framing_min', None)
        if store is None:
            store = {}
            try:
                self._target_framing_min = store
            except Exception:
                return
        key = (round(float(target_xy[0]), 2), round(float(target_xy[1]), 2), round(float(standoff), 4))
        if len(store) >= 32:
            store.pop(next(iter(store)))
        store[key] = (
            float(target_xy[0]),
            float(target_xy[1]),
            max(0.65, float(min_dist)),
            None if height_m is None else float(height_m),
            None if size_m is None else float(size_m),
        )

    def _lookup_target_framing(self, target_xy, standoff):
        store = getattr(self, '_target_framing_min', None)
        if not store:
            return (0.65, None, None)
        key = (round(float(target_xy[0]), 2), round(float(target_xy[1]), 2), round(float(standoff), 4))
        rec = store.get(key)
        if rec is not None and math.hypot(float(target_xy[0]) - rec[0], float(target_xy[1]) - rec[1]) <= 0.03:
            if len(rec) >= 5:
                return (float(rec[2]), rec[3], rec[4])
            return (float(rec[2]), None, None)
        return (0.65, None, None)

    def approach(self, grid, resolution, origin, robot, target, normal=None, standoff=1.1, bearing=0.,
                 avoid_points=None, min_distance=None, target_z=None, target_size=None,
                 strict_view_angle_rad=0.0, view_angle_points=None):
        if self._approach_cache_version != self.map_version:
            self.approach_cache.clear()
            self._approach_cache_version = self.map_version
        robot_xy = np.asarray(robot, float)
        target_xy = np.asarray(target, float)
        cap_on = bool(getattr(self, 'approach_confirm_range_cap', False))
        cycle_on = bool(getattr(self, 'approach_bearing_cycle', False))
        max_dist = self._approach_max_distance(1.8) if cap_on else 1.8
        rec_min = 0.65
        rec_z, rec_sz = None, None
        if cap_on and (min_distance is None or target_z is None or target_size is None):
            lookup = getattr(self, '_lookup_target_framing', None)
            rec_min, rec_z, rec_sz = (
                lookup(target_xy[:2], standoff) if callable(lookup)
                else Autopilot._lookup_target_framing(self, target_xy[:2], standoff)
            )
        min_dist = max(0.65, float(min_distance)) if min_distance is not None else rec_min
        eff_z = float(target_z) if target_z is not None else rec_z
        eff_sz = float(target_size) if target_size is not None else rec_sz
        spec_fn = getattr(self, '_approach_framing_spec', None)
        framing_spec = (
            (spec_fn(eff_z, eff_sz) if callable(spec_fn) else Autopilot._approach_framing_spec(self, eff_z, eff_sz))
            if (cap_on and eff_z is not None and eff_sz is not None and eff_sz > 0.0)
            else None
        )
        avoid_key = (
            tuple((round(float(p[0]), 2), round(float(p[1]), 2)) for p in avoid_points)
            if (cycle_on and avoid_points)
            else ()
        )
        strict_ang = float(strict_view_angle_rad or 0.0)
        view_ang_key = (
            tuple((round(float(p[0]), 2), round(float(p[1]), 2)) for p in view_angle_points)
            if (strict_ang > 0.0 and view_angle_points)
            else ()
        )
        geometry_key = (
            None if normal is None else tuple(np.round(normal, 1)),
            round(standoff, 1),
            round(float(bearing), 3),
            round(min_dist, 3),
            round(max_dist, 3),
            None if eff_z is None else round(eff_z, 3),
            None if eff_sz is None else round(eff_sz, 3),
            cycle_on,
            avoid_key,
            round(strict_ang, 3),
            view_ang_key,
        )
        cache_key = (round(float(target_xy[0]), 1), round(float(target_xy[1]), 1), geometry_key)
        now = self.now()
        entry = self.approach_cache.get(cache_key)
        strict_cache = cap_on or min_dist > 0.65 or framing_spec is not None
        max_target_move = 0.03 if strict_cache else 0.08
        if entry is not None:
            when, previous_robot, previous_target, goal = entry
            ttl = 2.5 if goal is not None else 1.0
            max_move = .45 if goal is not None else .25
            target_moved = float(np.linalg.norm(target_xy[:2] - previous_target[:2]))
            if (now - when < ttl and float(np.linalg.norm(robot_xy - previous_robot)) < max_move
                    and target_moved < max_target_move):
                if not strict_cache:
                    return goal
                if goal is None:
                    if target_moved < 0.015:
                        return None
                elif _approach_cache_valid(
                        grid, resolution, origin, robot_xy, target_xy, goal,
                        min_dist, max_dist, self.adaptive,
                        surface_normal=normal, framing_spec=framing_spec):
                    return goal
        approach_kw = {}
        app_clr = float(getattr(self, 'approach_goal_clearance', 0.0) or 0.0)
        q_pad = bool(getattr(self, 'goal_clearance_quantization_pad', False))
        if app_clr > 0.0:
            approach_kw['goal_clearance'] = app_clr
        if q_pad:
            approach_kw['quantization_pad'] = True
        if framing_spec is not None:
            approach_kw['framing_spec'] = framing_spec
        elif min_dist > 0.65:
            approach_kw['min_distance'] = min_dist
        if cap_on:
            approach_kw['max_distance'] = max_dist
        if cycle_on:
            approach_kw['use_view_bearing_cone'] = True
            approach_kw['bearing_offsets'] = APPROACH_RETRY_BEARINGS
            if avoid_points:
                approach_kw['avoid_points'] = avoid_points
        if strict_ang > 0.0 and view_angle_points:
            approach_kw['strict_view_angle_rad'] = strict_ang
            approach_kw['view_angle_points'] = view_angle_points
        goal = self.measured('approach', lambda: approach_goal(
            grid, resolution, origin, robot, target, standoff=standoff,
            require_visibility=self.adaptive, surface_normal=normal, view_bearing=bearing,
            **approach_kw))
        if len(self.approach_cache) >= 16:
            self.approach_cache.pop(next(iter(self.approach_cache)))
        self.approach_cache[cache_key] = (now, robot_xy.copy(), target_xy.copy(), goal)
        return goal

    @staticmethod
    def _near_quality_indices(track, max_range=2.5):
        ranges = track.get('quality_ranges')
        qpts = track.get('quality_points') or ()
        if not ranges or len(ranges) != len(qpts):
            return []
        return [i for i, r in enumerate(ranges) if r <= max_range]

    @staticmethod
    def _close_inliers(pts, ranges, reproj, min_samples, max_spread_m=0.25):
        """Return compact close-range cluster filtered by reprojection quality and outlier guard."""
        p_arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        r_arr = np.asarray(ranges, dtype=np.float64).reshape(-1)
        if len(p_arr) < min_samples or len(r_arr) != len(p_arr):
            return None
        rep_arr = (
            np.asarray(reproj, dtype=np.float64).reshape(-1)
            if reproj is not None and len(reproj) == len(p_arr)
            else None
        )
        if rep_arr is not None:
            sharp = rep_arr <= 1.2
            if int(np.count_nonzero(sharp)) >= min_samples:
                p_arr = p_arr[sharp]
                r_arr = r_arr[sharp]
                rep_arr = rep_arr[sharp]
        w = 1.0 / np.power(np.maximum(r_arr, 0.5), 4)
        if rep_arr is not None:
            w = w / (1.0 + np.square(np.maximum(rep_arr, 0.0) / 0.5))
        med = np.empty(3, dtype=np.float64)
        for axis in range(3):
            order = np.argsort(p_arr[:, axis])
            cw = np.cumsum(w[order])
            idx = min(int(np.searchsorted(cw, 0.5 * cw[-1])), len(order) - 1)
            med[axis] = p_arr[order[idx], axis]
        inliers = np.linalg.norm(p_arr - med, axis=1) <= max_spread_m
        if int(np.count_nonzero(inliers)) < min_samples:
            return None
        return (
            p_arr[inliers],
            r_arr[inliers],
            rep_arr[inliers] if rep_arr is not None else None,
        )

    def point_estimate(self, track):
        if getattr(self, 'irls_marker_fusion', False):
            qpts = track.get('quality_points') or ()
            qranges = track.get('quality_ranges') or ()
            qreproj = track.get('quality_reproj')
            close_m = float(getattr(self, 'close_range_fusion_m', 0.0))
            min_n = max(2, int(getattr(self, 'close_range_min_samples', 3)))
            if close_m > 0.0:
                scpts = track.get('still_close_points') or ()
                scrng = track.get('still_close_ranges') or ()
                screp = track.get('still_close_reproj')
                still_min_n = max(3, min(min_n, 4)) if float(getattr(self, 'still_close_hold_s', 0.0)) > 0.0 else max(4, min_n)
                if len(scpts) >= still_min_n and len(scrng) == len(scpts):
                    still_sub = self._close_inliers(
                        scpts, scrng,
                        screp if screp is not None and len(screp) == len(scpts) else None,
                        still_min_n,
                    )
                    if still_sub is not None:
                        return cauchy_irls_point(*still_sub)
                cpts = track.get('close_points') or ()
                cranges = track.get('close_ranges') or ()
                creproj = track.get('close_reproj')
                if (float(getattr(self, 'close_fusion_max_w', 0.0)) <= 0.0
                        and (len(cpts) < min_n or len(cranges) != len(cpts))
                        and len(qpts) >= min_n and len(qranges) == len(qpts)):
                    r_all = np.asarray(qranges, dtype=np.float64)
                    mask = r_all <= close_m
                    if int(np.count_nonzero(mask)) >= min_n:
                        cpts = np.asarray(qpts, dtype=np.float64)[mask]
                        cranges = r_all[mask]
                        creproj = (
                            np.asarray(qreproj, dtype=np.float64)[mask]
                            if qreproj is not None and len(qreproj) == len(qpts)
                            else None
                        )
                if len(cpts) >= min_n and len(cranges) == len(cpts):
                    sub = self._close_inliers(
                        cpts, cranges,
                        creproj if creproj is not None and len(creproj) == len(cpts) else None,
                        min_n,
                    )
                    if sub is not None:
                        return cauchy_irls_point(*sub)
                cqpts = track.get('clean_quality_points') or ()
                cqrng = track.get('clean_quality_ranges') or ()
                cqrep = track.get('clean_quality_reproj')
                use_qpts, use_qrng, use_qrep = (
                    (cqpts, cqrng, cqrep)
                    if (float(getattr(self, 'close_fusion_max_w', 0.0)) > 0.0
                        and len(cqpts) >= 3 and len(cqrng) == len(cqpts))
                    else (qpts, qranges, qreproj)
                )
                close_gate_on = bool(getattr(self, 'confirm_close_gate', False))
                near_min_n = min(5, max(3, int(getattr(self, 'confirm_close_min_obs', 4)))) if close_gate_on else 5
                if len(use_qpts) >= near_min_n and len(use_qrng) == len(use_qpts):
                    r_all = np.asarray(use_qrng, dtype=np.float64)
                    r_min, r_max = float(np.min(r_all)), float(np.max(r_all))
                    if r_min <= 1.95 and r_max >= 2.50:
                        near_cut = min(2.05, r_min + 0.45)
                        if close_gate_on:
                            near_cut = max(near_cut, float(getattr(self, 'confirm_close_range_m', 1.9)))
                        nmask = r_all <= near_cut
                        if int(np.count_nonzero(nmask)) >= near_min_n:
                            rep_n = (
                                np.asarray(use_qrep, dtype=np.float64)[nmask]
                                if use_qrep is not None and len(use_qrep) == len(use_qpts)
                                else None
                            )
                            sub = self._close_inliers(np.asarray(use_qpts, dtype=np.float64)[nmask], r_all[nmask], rep_n, near_min_n)
                            if sub is not None:
                                return cauchy_irls_point(*sub)
                if len(use_qpts) >= 3 and len(use_qrng) == len(use_qpts):
                    return cauchy_irls_point(use_qpts, use_qrng, use_qrep if use_qrep and len(use_qrep) == len(use_qpts) else None)
            if len(qpts) >= 3 and len(qranges) == len(qpts):
                return cauchy_irls_point(qpts, qranges, qreproj if qreproj and len(qreproj) == len(qpts) else None)
            pts = track.get('points') or ()
            pranges = track.get('point_ranges') or ()
            if len(pts) >= 2 and len(pranges) == len(pts):
                preproj = track.get('point_reproj')
                return cauchy_irls_point(pts, pranges, preproj if preproj and len(preproj) == len(pts) else None)
        near_idx = self._near_quality_indices(track)
        if len(near_idx) >= 3:
            pts = np.asarray(track['quality_points'])
            return np.median(pts[near_idx], axis=0)
        points = track['quality_points'] if len(track['quality_points']) >= 5 else track['points']
        return np.median(points, axis=0)

    def _size_estimate(self, track):
        if not track.get('sizes'):
            return 0.0
        size = float(np.median(track['sizes']))
        if (getattr(self, 'irls_marker_fusion', False) and len(track['sizes']) >= 2
                and len(track.get('size_ranges', ())) == len(track['sizes'])):
            s_arr = np.asarray(track['sizes'], dtype=np.float64)
            r_arr = np.asarray(track['size_ranges'], dtype=np.float64)
            w0 = 1.0 / np.square(np.maximum(r_arr, 0.4))
            if float(w0.sum()) > 1e-12:
                est = float(np.sum(w0 * s_arr) / np.sum(w0))
                for _ in range(3):
                    residuals = np.abs(s_arr - est)
                    weights = w0 / (1.0 + np.square(residuals / 0.02))
                    w_sum = float(weights.sum())
                    if w_sum <= 1e-12:
                        break
                    est = float(np.sum(weights * s_arr) / w_sum)
                size = est
        return size

    def target_view(self, track):
        position = self.tf_point(self.point_estimate(track))
        normal = None
        if track['normals']:
            nranges = track.get('normal_ranges')
            if (getattr(self, 'irls_marker_fusion', False) and nranges is not None
                    and len(nranges) == len(track['normals'])):
                nreproj = track.get('normal_reproj')
                vector = weighted_unit_normal(
                    track['normals'], nranges, nreproj if nreproj and len(nreproj) == len(track['normals']) else None
                )
            else:
                vector = np.median(track['normals'], axis=0)
            normal = (self.tf_point(vector)-self.tf_point([0.,0.,0.]))[:2]
            normal /= max(np.linalg.norm(normal), 1e-8)
        size = self._size_estimate(track)
        # Infer the clearance needed for the whole marker/paper in a horizontal
        # camera's vertical FOV; marker size is measured from RGB-D, not provided.
        focal=float(self.camera_k[0,0]) if self.camera_k is not None else 640.
        if bool(getattr(self, 'approach_bearing_cycle', False)):
            bearing = APPROACH_RETRY_BEARINGS[track['attempt_count'] % len(APPROACH_RETRY_BEARINGS)]
        else:
            bearing=(0.,-.5,.5)[track['attempt_count']%3]
        standoff = observation_standoff(position[2],size,focal,max_standoff=getattr(self,'approach_standoff_max_m',1.3))
        if bool(getattr(self, 'approach_confirm_range_cap', False)):
            min_fn = getattr(self, '_approach_min_distance', None)
            min_d = (min_fn(float(position[2]), size) if callable(min_fn)
                     else Autopilot._approach_min_distance(self, float(position[2]), size))
            rec_fn = getattr(self, '_record_target_framing', None)
            if callable(rec_fn):
                rec_fn(position[:2], standoff, min_d, float(position[2]), size)
            else:
                Autopilot._record_target_framing(self, position[:2], standoff, min_d, float(position[2]), size)
        return position, normal, standoff, bearing

    def start_service(self, req, res):
        if (getattr(self, 'run_meta_diagnostics_enabled', False) is True
                and getattr(self, '_terminal_reason', None) is not None):
            res.success, res.message = False, 'Mission termination already requested'
            return res
        self.requested = True
        res.success, res.message = not self.finished, 'Start requested; waiting for map and Nav2 readiness'
        return res

    def _finish_from_callback(self, reason):
        try:
            self.finish(reason)
        except OSError as exc:
            if getattr(self, 'timeout_promote_candidates', False) is True:
                failed = getattr(self, '_failed_submission_image', None)
                if failed and exc.filename == failed:
                    return
            raise

    def abort_service(self, req, res):
        if getattr(self, 'run_meta_diagnostics_enabled', False) is True:
            from autopilot_package import run_policy
            return run_policy.abort(self, res)
        self._finish_from_callback('aborted')
        if getattr(self, 'timeout_promote_candidates', False) is True:
            failed = getattr(self, '_failed_submission_image', None)
            if failed:
                res.success, res.message = False, f'Stopped but failed to save {failed}'
                return res
        res.success, res.message = True, 'Stopped and saved current results'
        return res

    def tf_point(self, xyz, source='odom', target='map'):
        tr = self.tf.lookup_transform(target, source, rclpy.time.Time()).transform
        t, q = tr.translation, tr.rotation
        return transform_point(xyz, [t.x, t.y, t.z], [q.x, q.y, q.z, q.w])

    def robot(self):
        return self.tf_point([0., 0., 0.], 'base_link')[:2]

    def grid_info(self):
        m = self.map_msg
        q = m.info.origin.orientation
        yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        return (np.array(m.data, dtype=np.int16).reshape(m.info.height, m.info.width),
                m.info.resolution, [m.info.origin.position.x, m.info.origin.position.y, yaw])

    def _capture_observations(self, msg):
        """Measure range in original detector odom before the demo converts tracks to map."""
        if self.finished or self.started is None or self.now() >= self.started + self.limit:
            return
        origins = {}
        live = MarkerArray()
        try:
            for m in msg.markers:
                stamp = m.header.stamp
                key = (stamp.sec, stamp.nanosec)
                ts = stamp.sec + stamp.nanosec * 1e-9
                if (m.header.frame_id != 'odom' or key == (0, 0)
                        or not self.started <= ts < self.started + self.limit):
                    continue
                live.markers.append(m)
                if key not in origins:
                    try:
                        tr = self.tf.lookup_transform('odom', 'base_link', rclpy.time.Time.from_msg(stamp))
                        origins[key] = tr.transform.translation
                    except TransformException:
                        origins[key] = None
                if origins[key] is not None:
                    p, base = m.pose.position, origins[key]
                    distance = math.hypot(p.x - base.x, p.y - base.y)
                    self.capture_ranges[m.id, key] = max(distance, self.capture_ranges.get((m.id, key), 0.))
            if live.markers:
                self.observations(live)
        finally:
            self.capture_ranges.clear()

    @staticmethod
    def _append_close_sample(pts_dq, rng_dq, rep_dq, xyz, distance, reproj_err,
                             odom_dq=None, odom_xyz=None):
        track_odom = odom_dq is not None and odom_xyz is not None
        if len(pts_dq) >= 60 and len(rng_dq) == len(pts_dq):
            worst_i = int(np.argmax(np.asarray(rng_dq, dtype=np.float64)))
            if distance < rng_dq[worst_i]:
                dqs = [pts_dq, rng_dq, rep_dq]
                if track_odom and len(odom_dq) == len(pts_dq):
                    dqs.append(odom_dq)
                for dq in dqs:
                    items = list(dq)
                    items.pop(worst_i)
                    dq.clear()
                    dq.extend(items)
                pts_dq.append(xyz)
                rng_dq.append(distance)
                rep_dq.append(reproj_err)
                if track_odom:
                    odom_dq.append(odom_xyz)
        else:
            pts_dq.append(xyz)
            rng_dq.append(distance)
            rep_dq.append(reproj_err)
            if track_odom:
                odom_dq.append(odom_xyz)

    def _declare_report_depth(self):
        """Opt-in, camera-specific inverse-depth offset in 1/m. Never used for control."""
        k = self.declare_parameter('report_depth_inv_bias_k', 0.0).value
        z_max = self.declare_parameter('report_depth_max_z_m', 2.05).value
        n_min = self.declare_parameter('report_depth_min_n', 4).value
        n_max = self.declare_parameter('report_depth_max_n', 60).value
        valid = (type(k) is float and -0.15 <= k <= 0.15
                 and type(z_max) is float and math.isfinite(z_max) and z_max > 0.15
                 and type(n_min) is int and type(n_max) is int and 4 <= n_min <= n_max <= 60)
        self.report_depth_inv_bias_k = k if valid else 0.0
        self.report_depth_max_z_m = z_max
        self.report_depth_min_n = n_min
        self.report_depth_max_n = n_max

    @staticmethod
    def _report_depth_pose(pose):
        if not isinstance(pose, (list, tuple)) or len(pose) != 2:
            return None
        try:
            t, q = (np.asarray(v, dtype=float) for v in pose)
        except (TypeError, ValueError, OverflowError):
            return None
        if (t.shape != (3,) or q.shape != (4,) or not np.isfinite(t).all()
                or not np.isfinite(q).all() or abs(float(q @ q) - 1.) > 1e-5):
            return None
        return t, q

    def _store_report_depth(self, tr, metadata, stamp):
        """Retain the closest accepted rays in a separate, bounded report buffer."""
        src = metadata.get('exposure')
        ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        if (not isinstance(src, dict) or src.get('camera_tf_exact') is not True
                or any(src.get(key) != ns for key in ('rgb_ns', 'depth_ns', 'camera_tf_ns'))):
            return
        xyz = src.get('xyz')
        depth = metadata.get('depth_z_m')
        if (not isinstance(xyz, (list, tuple)) or len(xyz) != 3
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in (depth, *xyz))):
            return
        try:
            ray = np.asarray(xyz, dtype=float)
        except (TypeError, ValueError, OverflowError):
            return
        if ray.shape != (3,) or not np.isfinite(ray).all():
            return
        z = float(ray[2])
        if not 0.15 < z <= self.report_depth_max_z_m or z != depth:
            return
        denom = 1. + self.report_depth_inv_bias_k * z
        camera = self._report_depth_pose(src.get('odom_camera'))
        if camera is None or not math.isfinite(denom) or denom <= 0.5:
            return
        # Correct in the optical frame, before adding camera translation.
        point = transform_point(ray / denom, *camera)
        if not np.isfinite(point).all():
            return
        samples = tr.setdefault('_report_depth_samples', [])
        samples.append((z, point))
        samples.sort(key=lambda item: item[0])
        del samples[self.report_depth_max_n:]

    def _report_depth_estimates(self, tr, snapshot):
        samples = tr.get('_report_depth_samples', ())
        if len(samples) < self.report_depth_min_n:
            return None
        pose = self._report_depth_pose(snapshot)
        if pose is None:
            return None
        ranges, odom = zip(*samples)
        mapped = [transform_point(p, *pose) for p in odom]
        result = cauchy_irls_point(mapped, ranges), cauchy_irls_point(odom, ranges)
        return result if np.isfinite(result).all() else None

    def observations(self, msg):
        if self.finished or self.started is None:
            return
        try:
            robot_odom = self.tf_point([0., 0., 0.], 'base_link', 'odom')
        except TransformException:
            return
        reanchor_on = bool(getattr(self, 'track_odom_reanchor', False))
        for m in msg.markers:
            if m.header.frame_id != 'odom':
                continue
            p = m.pose.position
            xyz = np.array([p.x, p.y, p.z])
            tr = self.tracks.setdefault(m.id, dict(points=deque(maxlen=60), stamps=deque(maxlen=60),
                quality_points=deque(maxlen=60), quality_stamps=deque(maxlen=60),
                quality_ranges=deque(maxlen=60), point_ranges=deque(maxlen=60),
                point_reproj=deque(maxlen=60), quality_reproj=deque(maxlen=60),
                clean_quality_points=deque(maxlen=60), clean_quality_ranges=deque(maxlen=60), clean_quality_reproj=deque(maxlen=60),
                close_points=deque(maxlen=60), close_ranges=deque(maxlen=60), close_reproj=deque(maxlen=60),
                still_close_points=deque(maxlen=60), still_close_ranges=deque(maxlen=60), still_close_reproj=deque(maxlen=60),
                odom_points=deque(maxlen=60), odom_quality_points=deque(maxlen=60),
                odom_clean_quality_points=deque(maxlen=60), odom_close_points=deque(maxlen=60),
                odom_still_close_points=deque(maxlen=60),
                normals=deque(maxlen=30), normal_ranges=deque(maxlen=30),
                normal_reproj=deque(maxlen=30), sizes=deque(maxlen=30), size_ranges=deque(maxlen=30),
                confirmed=False, closest=float('inf'), quality_closest=float('inf'),attempt_count=0))
            if tr['points'] and np.linalg.norm(xyz-np.median(tr['points'], axis=0)) > .6:
                continue
            ts = m.header.stamp.sec + m.header.stamp.nanosec*1e-9
            if tr['stamps'] and ts <= tr['stamps'][-1]:
                continue
            try:
                metadata=json.loads(m.text)
            except (ValueError,TypeError):
                metadata={}
            odom_pt = None
            if reanchor_on:
                raw_odom = metadata.get('obs_odom_xyz') if isinstance(metadata, dict) else None
                if (isinstance(raw_odom, (list, tuple)) and len(raw_odom) == 3
                        and all(isinstance(v, (int, float)) and math.isfinite(v) for v in raw_odom)):
                    if (getattr(self, 'timeout_promote_candidates', False) is True
                            and any(isinstance(v, bool) for v in raw_odom)):
                        odom_pt = _boolean_odom_sample(self, raw_odom)
                    else:
                        odom_pt = np.asarray(raw_odom, dtype=float)
                else:
                    odom_pt = xyz.copy()
            tr['points'].append(xyz)
            if odom_pt is not None:
                tr.setdefault('odom_points', deque(maxlen=60)).append(odom_pt)
            tr['stamps'].append(ts)
            tr['closest'] = min(tr['closest'], float(np.linalg.norm(xyz[:2]-robot_odom[:2])))
            tr['last_obs_robot_odom'] = np.asarray(robot_odom[:2], dtype=float).copy()
            try:
                tr['last_obs_robot_xy'] = np.asarray(self.tf_point(robot_odom), dtype=float)[:2].copy()
            except TransformException:
                pass
            reproj_err = 1.5
            obs_range = float(np.linalg.norm(xyz[:2] - robot_odom[:2]))
            if isinstance(metadata, dict):
                raw_reproj = metadata.get('reproj_err_px', 1.5)
                if isinstance(raw_reproj, (int, float)) and math.isfinite(raw_reproj) and raw_reproj >= 0:
                    reproj_err = float(raw_reproj)
                raw_z = metadata.get('depth_z_m', 0.0)
                if isinstance(raw_z, (int, float)) and math.isfinite(raw_z) and raw_z > 0.15:
                    obs_range = float(raw_z)
            tr.setdefault('point_ranges', deque(maxlen=60)).append(obs_range)
            tr.setdefault('point_reproj', deque(maxlen=60)).append(reproj_err)
            if isinstance(metadata,dict):
                normal=np.asarray(metadata.get('normal_odom',[]),float)
                size=metadata.get('size_m',0.)
                if normal.shape==(3,) and np.isfinite(normal).all():
                    tr['normals'].append(normal)
                    tr.setdefault('normal_ranges', deque(maxlen=30)).append(obs_range)
                    tr.setdefault('normal_reproj', deque(maxlen=30)).append(reproj_err)
                if isinstance(size,(int,float)) and math.isfinite(size) and size>0:
                    tr['sizes'].append(size)
                    tr.setdefault('size_ranges', deque(maxlen=30)).append(obs_range)
                edge=metadata.get('minimum_edge_px',0.)
                if (isinstance(edge,(int,float)) and math.isfinite(edge) and edge>=MIN_CONFIRM_EDGE_PX
                        and metadata.get('quiet_zone_passed',False)):
                    if getattr(self, 'report_depth_inv_bias_k', 0.0):
                        self._store_report_depth(tr, metadata, m.header.stamp)
                    if self.marker_reacquire and not tr['quality_stamps']:
                        # The demo may have reseeded this ID at a different measured position.
                        for key in ('reacquire_views', 'reacquire_after', 'reacquire_turned',
                                    'near_quality_stamp', 'last_reacquire_hold'):
                            tr.pop(key, None)
                    distance = float(np.linalg.norm(xyz[:2]-robot_odom[:2]))
                    if self.marker_reacquire:
                        key = (m.header.stamp.sec, m.header.stamp.nanosec)
                        distance = max(distance, self.capture_ranges.get((m.id, key), math.inf))
                        if distance <= 1.9:
                            tr['near_quality_stamp'] = ts
                    close_m = float(getattr(self, 'close_range_fusion_m', 0.0))
                    qpts = tr['quality_points']
                    qrng = tr.setdefault('quality_ranges', deque(maxlen=60))
                    skip_far = (
                        close_m > 0.0 and len(qpts) >= 60 and len(qrng) == len(qpts)
                        and distance > (min(qrng) + 0.50)
                        and sum(1 for r in qrng if r <= min(qrng) + 0.50) >= 8
                    )
                    max_w = float(getattr(self, 'close_fusion_max_w', 0.0))
                    odom_w = abs(float(getattr(self, '_robot_odom_w', 0.0)))
                    low_spin = max_w <= 0.0 or odom_w <= max_w
                    if not skip_far:
                        qpts.append(xyz)
                        if odom_pt is not None:
                            tr.setdefault('odom_quality_points', deque(maxlen=60)).append(odom_pt)
                        tr['quality_stamps'].append(ts)
                        qrng.append(distance)
                        tr.setdefault('quality_reproj', deque(maxlen=60)).append(reproj_err)
                        if low_spin:
                            self._append_close_sample(
                                tr.setdefault('clean_quality_points', deque(maxlen=60)),
                                tr.setdefault('clean_quality_ranges', deque(maxlen=60)),
                                tr.setdefault('clean_quality_reproj', deque(maxlen=60)),
                                xyz, distance, reproj_err,
                                odom_dq=(tr.setdefault('odom_clean_quality_points', deque(maxlen=60)) if odom_pt is not None else None),
                                odom_xyz=odom_pt,
                            )
                    tr['quality_closest'] = min(tr['quality_closest'], distance)
                    if close_m > 0.0 and distance <= close_m:
                        if low_spin:
                            self._append_close_sample(
                                tr.setdefault('close_points', deque(maxlen=60)),
                                tr.setdefault('close_ranges', deque(maxlen=60)),
                                tr.setdefault('close_reproj', deque(maxlen=60)),
                                xyz, distance, reproj_err,
                                odom_dq=(tr.setdefault('odom_close_points', deque(maxlen=60)) if odom_pt is not None else None),
                                odom_xyz=odom_pt,
                            )
                    eff_still_m = (
                        max(close_m, float(getattr(self, 'confirm_close_range_m', 1.9)))
                        if bool(getattr(self, 'confirm_close_gate', False))
                        else close_m
                    )
                    if close_m > 0.0 and distance <= eff_still_m and low_spin and bool(getattr(self, '_robot_still_for_fusion', False)):
                        self._append_close_sample(
                            tr.setdefault('still_close_points', deque(maxlen=60)),
                            tr.setdefault('still_close_ranges', deque(maxlen=60)),
                            tr.setdefault('still_close_reproj', deque(maxlen=60)),
                            xyz, distance, reproj_err,
                            odom_dq=(tr.setdefault('odom_still_close_points', deque(maxlen=60)) if odom_pt is not None else None),
                            odom_xyz=odom_pt,
                        )
            if not tr['confirmed']:
                self._sync_r1_hypothesis(tr)
                confirm_obs = self._parent_confirm_obs(tr)
                fallback_reason = None
                if confirm_obs is not None and bool(getattr(self, 'confirm_close_gate', False)):
                    # Strictly stricter gate (R1): require >= confirm_close_min_obs close
                    # observations (<= confirm_close_range_m) in addition to all baseline gates,
                    # with a starvation fallback to the parent's confirm rule if close approach
                    # fails/is unreachable or confirm_close_fallback_s elapses without close obs.
                    now_t = float(self.now())
                    cur_gen = int(tr.get('hypothesis_gen', 0))
                    cur_anc = self._hypothesis_position(tr)
                    tr['parent_confirm_obs'] = int(confirm_obs)
                    if (tr.get('parent_confirm_ready_at') is None
                            or tr.get('parent_confirm_gen') != cur_gen):
                        tr['parent_confirm_ready_at'] = now_t
                        tr['parent_confirm_gen'] = cur_gen
                        if cur_anc is not None:
                            tr['parent_confirm_anchor'] = cur_anc.copy()
                    close_req = max(1, int(getattr(self, 'confirm_close_min_obs', 4)))
                    fallback_s = float(getattr(self, 'confirm_close_fallback_s', 30.0))
                    close_cnt = self._r1_close_obs_count(tr)
                    tr['r1_close_obs_count'] = int(close_cnt)
                    if close_cnt < close_req:
                        waited_s = now_t - float(tr['parent_confirm_ready_at'])
                        failed_same_hyp = (
                            bool(tr.get('close_approach_failed', False))
                            and (tr.get('close_approach_failed_gen') is None
                                 or int(tr.get('close_approach_failed_gen')) == cur_gen)
                        )
                        if failed_same_hyp:
                            fallback_reason = 'approach_unreachable'
                        elif waited_s >= fallback_s:
                            fallback_reason = 'timeout'
                        else:
                            confirm_obs = None
                elif confirm_obs is None and tr.get('parent_confirm_ready_at') is not None:
                    for k in ('parent_confirm_ready_at', 'parent_confirm_obs',
                              'parent_confirm_gen', 'parent_confirm_anchor'):
                        tr.pop(k, None)
                if confirm_obs is not None:
                    self._confirm_track(m.id, tr, confirm_obs, fallback_reason=fallback_reason)

    @staticmethod
    def _hypothesis_position(tr):
        """Return 3D position estimate of `tr`'s current points/quality_points (ignoring stale close buffers)."""
        qpts = tr.get('quality_points') or ()
        pts = tr.get('points') or ()
        if len(qpts) >= 5:
            arr = np.asarray(qpts, dtype=float)
        elif len(pts) > 0:
            arr = np.asarray(pts, dtype=float)
        elif len(qpts) > 0:
            arr = np.asarray(qpts, dtype=float)
        else:
            return None
        med = np.median(arr, axis=0)
        return med if med.shape == (3,) and np.isfinite(med).all() else None

    def _reset_r1_fallback_state(self, tr, *, clear_close_obs=True, new_anchor=None, reset_approach_cap=True):
        """Reset R1 fallback readiness, approach-failure flag, and close-obs counters for a new hypothesis."""
        if getattr(self, 'report_depth_inv_bias_k', 0.0):
            # A jump is detected after admission. Drop the triggering ray as well.
            tr.pop('_report_depth_samples', None)
        for k in (
            'parent_confirm_ready_at', 'parent_confirm_obs',
            'parent_confirm_gen', 'parent_confirm_anchor',
            'close_approach_failed', 'close_approach_failed_gen',
            'close_approach_failed_anchor',
        ):
            tr.pop(k, None)
        tr['hypothesis_gen'] = int(tr.get('hypothesis_gen', 0)) + 1
        if reset_approach_cap:
            tr['approach_hyp_gen'] = int(tr.get('approach_hyp_gen', 0)) + 1
            tr['hyp_attempt_base'] = int(tr.get('attempt_count', 0))
            for k in (
                'hyp_approach_views', 'hyp_last_arrived_xy', 'hyp_last_arrived_at',
                'approach_retired_gen', 'approach_retired_at',
                'approach_retired_closest', 'approach_retired_quality_n',
            ):
                tr.pop(k, None)
        if clear_close_obs:
            for k in (
                'close_points', 'close_ranges', 'close_reproj', 'odom_close_points',
                'still_close_points', 'still_close_ranges', 'still_close_reproj',
                'odom_still_close_points',
            ):
                buf = tr.get(k)
                if buf is not None and hasattr(buf, 'clear'):
                    buf.clear()
            tr['r1_close_obs_count'] = 0
        if new_anchor is not None:
            anc = np.asarray(new_anchor, dtype=float)
            if anc.shape == (3,) and np.isfinite(anc).all():
                tr['r1_hypothesis_anchor'] = anc.copy()
            else:
                tr.pop('r1_hypothesis_anchor', None)
        else:
            tr.pop('r1_hypothesis_anchor', None)

    def _sync_r1_hypothesis(self, tr):
        """Bind R1 fallback state to `tr`'s current hypothesis; reset if reseeded or estimate jumps > 0.5 m."""
        jump_m = float(getattr(self, 'r1_hypothesis_jump_m', 0.50))
        cur_pos = self._hypothesis_position(tr)
        qpts = tr.get('quality_points') or ()
        q_pos = None
        if len(qpts) > 0:
            q_med = np.median(np.asarray(qpts, dtype=float), axis=0)
            if q_med.shape == (3,) and np.isfinite(q_med).all():
                q_pos = q_med
        anchors = []
        for k in ('r1_hypothesis_anchor', 'parent_confirm_anchor', 'close_approach_failed_anchor'):
            a = tr.get(k)
            if a is not None:
                arr = np.asarray(a, dtype=float)
                if arr.shape == (3,) and np.isfinite(arr).all():
                    anchors.append(arr)
        jumped = False
        for anc in anchors:
            if cur_pos is not None and float(np.linalg.norm(cur_pos - anc)) > jump_m:
                jumped = True
                break
            if q_pos is not None and float(np.linalg.norm(q_pos - anc)) > jump_m:
                jumped = True
                break
        if jumped:
            new_anc = q_pos if (q_pos is not None and cur_pos is None) else cur_pos
            self._reset_r1_fallback_state(tr, clear_close_obs=True, new_anchor=new_anc)
            return True
        cur_gen = int(tr.get('hypothesis_gen', 0))
        if tr.get('parent_confirm_ready_at') is not None:
            pgen = tr.get('parent_confirm_gen')
            if pgen is not None and int(pgen) != cur_gen:
                for k in ('parent_confirm_ready_at', 'parent_confirm_obs',
                          'parent_confirm_gen', 'parent_confirm_anchor'):
                    tr.pop(k, None)
        if tr.get('close_approach_failed'):
            fgen = tr.get('close_approach_failed_gen')
            if fgen is not None and int(fgen) != cur_gen:
                for k in ('close_approach_failed', 'close_approach_failed_gen',
                          'close_approach_failed_anchor'):
                    tr.pop(k, None)
        if not tr.get('quality_stamps') and (
            tr.get('parent_confirm_ready_at') is not None or tr.get('close_approach_failed')
        ):
            self._reset_r1_fallback_state(tr, clear_close_obs=True, new_anchor=cur_pos, reset_approach_cap=False)
            return True
        if tr.get('r1_hypothesis_anchor') is None and cur_pos is not None:
            tr['r1_hypothesis_anchor'] = cur_pos.copy()
        return False

    @staticmethod
    def _approach_different_viewpoint(previous, candidate, target, min_angle_rad=math.radians(30.0)):
        """Return True iff viewing directions about `target` differ by >= `min_angle_rad` (PullLedger rule)."""
        ax = float(previous[0]) - float(target[0])
        ay = float(previous[1]) - float(target[1])
        bx = float(candidate[0]) - float(target[0])
        by = float(candidate[1]) - float(target[1])
        if math.hypot(ax, ay) <= 1e-6 or math.hypot(bx, by) <= 1e-6:
            return False
        angle = math.atan2(abs(ax * by - ay * bx), ax * bx + ay * by)
        return angle >= float(min_angle_rad)

    @staticmethod
    def _hyp_approach_attempts(tr):
        """Number of approach attempts consumed by `tr`'s current marker hypothesis."""
        return max(0, int(tr.get('attempt_count', 0)) - int(tr.get('hyp_attempt_base', 0)))

    @staticmethod
    def _record_hyp_approach_view(tr, xy):
        """Append a map-frame approach viewpoint (x, y) to `tr`'s current-hypothesis history."""
        if xy is None:
            return
        pt = np.asarray(xy, dtype=float)[:2].copy()
        if pt.shape != (2,) or not np.isfinite(pt).all():
            return
        views = tr.setdefault('hyp_approach_views', [])
        if not views or math.hypot(float(views[-1][0]) - float(pt[0]), float(views[-1][1]) - float(pt[1])) > 1e-3:
            views.append(pt)
            if len(views) > 16:
                del views[:-16]

    def _retire_approach_hypothesis(self, mid, tr, now, reason):
        """Retire `mid`'s current hypothesis from approach retries until genuinely new evidence arrives."""
        hyp_gen = int(tr.get('approach_hyp_gen', 0))
        already_retired = (tr.get('approach_retired_gen') == hyp_gen)
        tr['approach_retired_gen'] = hyp_gen
        tr['approach_retired_at'] = float(now)
        tr['approach_retired_closest'] = float(tr.get('closest', math.inf))
        tr['approach_retired_quality_n'] = len(tr.get('quality_points') or ())
        self._mark_close_approach_failed(mid)
        if not already_retired:
            self.event(
                'approach_retired',
                id=int(mid),
                attempts=int(self._hyp_approach_attempts(tr)),
                reason=str(reason),
            )

    def _has_new_approach_evidence(self, tr, min_angle_rad):
        """Return True iff genuinely new post-retirement evidence warrants re-opening a capped hypothesis."""
        stamps = tr.get('stamps') or ()
        if not stamps:
            return False
        ret_at = float(tr.get('approach_retired_at', -math.inf))
        if float(stamps[-1]) <= ret_at + 1e-6:
            return False
        # (1) Quality upgrade from a 0-quality weak glimpse
        if int(tr.get('approach_retired_quality_n', 0)) == 0 and len(tr.get('quality_points') or ()) > 0:
            return True
        # (2) Substantially closer sighting than at retirement
        ret_closest = float(tr.get('approach_retired_closest', math.inf))
        cur_closest = float(tr.get('closest', math.inf))
        if math.isfinite(cur_closest) and cur_closest < ret_closest - 0.35:
            return True
        # (3) Sighting observed from a robot viewpoint >= min_angle_rad away from all prior approaches
        hyp_views = tr.get('hyp_approach_views') or tr.get('approach_views') or ()
        obs_xy = tr.get('last_obs_robot_xy')
        if obs_xy is None and tr.get('last_obs_robot_odom') is not None:
            try:
                odom_xy = tr['last_obs_robot_odom']
                obs_xy = np.asarray(self.tf_point([float(odom_xy[0]), float(odom_xy[1]), 0.0]), dtype=float)[:2]
            except (TransformException, ValueError, TypeError, AttributeError):
                obs_xy = None
        if obs_xy is not None and hyp_views:
            try:
                target_xy = np.asarray(self.tf_point(self.point_estimate(tr)), dtype=float)[:2]
            except (TransformException, ValueError, TypeError, AttributeError, IndexError):
                target_xy = None
            if target_xy is not None and np.isfinite(target_xy).all():
                if all(self._approach_different_viewpoint(pv, obs_xy, target_xy, min_angle_rad) for pv in hyp_views):
                    return True
        return False

    def _approach_candidate_state(self, mid, tr, now, *, mutate=True):
        """Return `(eligible, require_different_viewpoint)` for marker `mid`."""
        if tr.get('confirmed') or not tr.get('stamps') or _check_confirmed_alias(self, mid):
            return False, False
        cycle_on = bool(getattr(self, 'approach_bearing_cycle', False))
        max_attempts = len(APPROACH_RETRY_BEARINGS) if cycle_on else 3
        last = tr['stamps'][-1]
        last_att = self.attempts.get(mid, -100.)
        if not needs_inspection(len(tr['points']), len(tr['quality_points']), last, last_att, now):
            return False, False
        if not bool(getattr(self, 'approach_retry_cap_enabled', False)):
            return bool(tr['attempt_count'] < max_attempts or last > last_att), False

        if mutate:
            self._sync_r1_hypothesis(tr)
        hyp_gen = int(tr.get('approach_hyp_gen', 0))
        hyp_attempts = self._hyp_approach_attempts(tr)
        # Hard per-hypothesis ceiling (prevents infinite approach thrash even on open markers)
        hard_cap = max_attempts + 2
        min_ang_rad = math.radians(float(getattr(self, 'approach_retry_min_angle_deg', 30.0)))

        if hyp_attempts < max_attempts:
            return True, False

        # Reached or exceeded soft cap (`max_attempts`) on this hypothesis:
        # NEVER bypass via `last > last_att`. Require a strictly different viewpoint (>=30 deg)
        # within `hard_cap`, or retire until genuinely new evidence / a new hypothesis arrives.
        if hyp_attempts >= hard_cap:
            if mutate and tr.get('approach_retired_gen') != hyp_gen:
                self._retire_approach_hypothesis(mid, tr, now, 'hard_cap')
            return False, False

        if tr.get('approach_retired_gen') == hyp_gen:
            if not self._has_new_approach_evidence(tr, min_ang_rad):
                return False, False
            if mutate:
                tr.pop('approach_retired_gen', None)

        hyp_views = tr.get('hyp_approach_views') or tr.get('approach_views') or ()
        if not hyp_views:
            # Cap reached without recorded prior viewpoints -> cannot certify >=30 deg separation.
            if mutate:
                self._retire_approach_hypothesis(mid, tr, now, 'cap_reached')
            return False, False
        return True, True

    def _parent_confirm_obs(self, tr):
        """Return parent-rule confirm obs count if `tr`'s CURRENT hypothesis meets the parent rule, else None."""
        qpts = tr.get('quality_points') or ()
        qstamps = tr.get('quality_stamps') or ()
        if len(qpts) < 5 or len(qstamps) != len(qpts):
            return None
        confirm_max = float(getattr(self, 'confirm_max_range_m', 1.9))
        qrng = tr.get('quality_ranges') or ()
        qclosest = float(tr.get('quality_closest', math.inf))
        if len(qrng) == len(qpts) and len(qrng) > 0:
            finite_r = [float(r) for r in qrng if math.isfinite(r)]
            if not finite_r:
                return None
            qclosest = max(qclosest, min(finite_r)) if math.isfinite(qclosest) else min(finite_r)
        if float(qstamps[-1]) - float(qstamps[0]) >= 0.8 and qclosest <= confirm_max:
            points = np.asarray(qpts, dtype=float)
            spread = float(np.median(np.linalg.norm(points - np.median(points, axis=0), axis=1)))
            # Leave 10 cm for RGB-D/SLAM error and callback timing, rather
            # than confirming at an estimated 1.997 m but physically 2.005 m.
            if spread <= 0.15:
                return len(points)
        near_idx = self._near_quality_indices(tr)
        if len(near_idx) >= 5:
            nqstamps = np.asarray(qstamps, dtype=float)[near_idx]
            nqranges = np.asarray(qrng, dtype=float)[near_idx]
            if float(nqstamps[-1]) - float(nqstamps[0]) >= 0.8 and float(nqranges.min()) <= confirm_max:
                npts = np.asarray(qpts, dtype=float)[near_idx]
                nspread = float(np.median(np.linalg.norm(npts - np.median(npts, axis=0), axis=1)))
                if nspread <= 0.15:
                    return len(npts)
        return None

    def _r1_close_obs_count(self, tr):
        """Count close quality observations (<= confirm_close_range_m) belonging to `tr`'s current hypothesis."""
        close_lim = float(getattr(self, 'confirm_close_range_m', 1.9))
        qpts = tr.get('quality_points') or ()
        qrng = tr.get('quality_ranges') or ()
        if not qrng:
            return 0
        anchor = self._hypothesis_position(tr)
        jump_m = float(getattr(self, 'r1_hypothesis_jump_m', 0.50))
        if anchor is not None and len(qpts) == len(qrng):
            cnt = 0
            for pt, r in zip(qpts, qrng):
                if math.isfinite(r) and r <= close_lim:
                    if float(np.linalg.norm(np.asarray(pt, dtype=float) - anchor)) <= jump_m:
                        cnt += 1
            return cnt
        return sum(1 for r in qrng if math.isfinite(r) and r <= close_lim)

    def _brake_velocity(self):
        vel = getattr(self, 'velocity', None)
        if vel is not None:
            vel.publish(Twist())

    def _should_cancel_approach_on_confirm(self, mid, tr, fallback_reason):
        """Return (should_cancel, cur_dist_m) for T1 post-confirm approach creep cancellation."""
        if not bool(getattr(self, 'cancel_approach_on_confirm', False)):
            return False, None
        if fallback_reason is not None:
            return False, None
        if getattr(self, 'action_kind', None) != 'approach':
            return False, None
        if not (getattr(self, 'goal', None) is not None or bool(getattr(self, 'pending', False))):
            return False, None
        if bool(getattr(self, 'cancel_requested', False)):
            return False, None
        active_mid = getattr(self, 'targeting', None)
        insp_mid = getattr(self, '_inspection_id', None)
        if active_mid != mid and insp_mid != mid:
            return False, None
        max_dist = float(getattr(self, 'cancel_approach_max_dist_m', 1.70))
        if not math.isfinite(max_dist) or max_dist <= 0.0:
            return False, None
        qclosest = float(tr.get('quality_closest', math.inf))
        if not math.isfinite(qclosest) or qclosest > max_dist:
            return False, None
        if bool(getattr(self, 'confirm_close_gate', False)):
            close_req = max(1, int(getattr(self, 'confirm_close_min_obs', 4)))
            if self._r1_close_obs_count(tr) < close_req:
                return False, None
        min_close_n = max(2, int(getattr(self, 'close_range_min_samples', 3)))
        confirm_max_r = float(getattr(self, 'confirm_max_range_m', 1.9))
        cpts = tr.get('close_points') or ()
        if len(cpts) < min_close_n and qclosest > confirm_max_r:
            return False, None
        try:
            robot_xy = np.asarray(self.robot(), dtype=float)[:2]
            est_xy = np.asarray(self.tf_point(self.point_estimate(tr)), dtype=float)[:2]
        except (TransformException, ValueError, TypeError, IndexError, AttributeError):
            return False, None
        if not (np.isfinite(robot_xy).all() and np.isfinite(est_xy).all()):
            return False, None
        cur_dist = float(math.hypot(float(est_xy[0] - robot_xy[0]), float(est_xy[1] - robot_xy[1])))
        if not math.isfinite(cur_dist) or cur_dist > max_dist:
            return False, None
        return True, cur_dist

    def _confirm_track(self, mid, tr, confirm_obs, *, fallback_reason=None):
        """Mark `tr` confirmed and trigger post-confirmation events/scans."""
        if tr.get('confirmed'):
            return
        now_t = float(self.now())
        if fallback_reason is not None:
            close_cnt = self._r1_close_obs_count(tr)
            ready_at = tr.get('parent_confirm_ready_at')
            waited = round(now_t - float(ready_at), 2) if ready_at is not None else 0.0
            self.event(
                'confirm_close_gate_fallback',
                id=mid,
                reason=str(fallback_reason),
                close_obs=int(close_cnt),
                waited_s=waited,
            )
        tr['confirmed'] = True
        tr['confirmed_at'] = now_t
        self._last_confirmed_id = mid
        self.event('target_confirmed', id=mid, observations=int(confirm_obs), closest=tr['quality_closest'])
        self.pending_structures.append(mid)
        if not (self.action_kind == 'scan' and self.scan_is_full and now_t - self.action_start < 30.):
            self.need_scan = True
            self.force_scan = True
        if self.action_kind in ('explore', 'coverage', 'structure_view') and (self.goal or self.pending):
            self.cancel()
        else:
            should_cancel, cur_dist = self._should_cancel_approach_on_confirm(mid, tr, fallback_reason)
            if should_cancel:
                self._approach_confirm_cancelled_handle = getattr(self, 'goal', None)
                self._approach_confirm_cancelled_pending = (
                    self._approach_confirm_cancelled_handle is None and bool(getattr(self, 'pending', False))
                )
                self._approach_confirm_cancelled_req = (
                    getattr(self, '_req_future', None) if self._approach_confirm_cancelled_pending else None
                )
                self._approach_confirm_cancelled_seq = getattr(self, '_goal_seq', None)
                self._approach_confirm_cancelled_id = mid
                self.event(
                    'approach_confirm_cancelled',
                    id=mid,
                    dist_m=round(float(cur_dist), 3),
                    quality_closest_m=round(float(tr.get('quality_closest', math.inf)), 3),
                )
                self.cancel()
                self._brake_velocity()

    def _mark_close_approach_failed(self, mid=None):
        """Record that a close approach to `mid`'s CURRENT hypothesis failed/aborted so R1 falls back cleanly."""
        if not bool(getattr(self, 'confirm_close_gate', False)):
            return
        explicit_mid = mid is not None
        if mid is None:
            mid = getattr(self, 'targeting', None)
            if mid is None:
                mid = getattr(self, '_inspection_id', None)
        if mid is None:
            return
        tr = self.tracks.get(mid)
        if tr is None or tr.get('confirmed'):
            return
        self._sync_r1_hypothesis(tr)
        cur_gen = int(tr.get('hypothesis_gen', 0))
        cur_anc = self._hypothesis_position(tr)
        ap_hyp = getattr(self, '_approach_hypothesis', None)
        if not explicit_mid and ap_hyp is not None and ap_hyp[0] == mid:
            _, ap_gen, ap_anc = ap_hyp
            if int(ap_gen) != cur_gen:
                return
            jump_m = float(getattr(self, 'r1_hypothesis_jump_m', 0.50))
            if ap_anc is not None and cur_anc is not None:
                if float(np.linalg.norm(cur_anc - np.asarray(ap_anc, dtype=float))) > jump_m:
                    return
        tr['close_approach_failed'] = True
        tr['close_approach_failed_gen'] = cur_gen
        if cur_anc is not None:
            tr['close_approach_failed_anchor'] = cur_anc.copy()

    def _is_confirmed_alias(self, mid):
        """Return True when unconfirmed `mid` is a distant alias within 0.35 m of a confirmed track."""
        if bool(getattr(self, 'far_alias_suppress_enabled', False)):
            # B on: every evaluation samples the ROS clock before ANY early return (the 0.35 m pass 1, a confirmed
            # or point-less track, a TF failure), so a step back seen only there still starts a new clock epoch
            # and releases the B / Fix G holds (`_far_alias_clock_epoch`). B off: not evaluated (unchanged).
            _far_alias_clock_epoch(self, _far_alias_clock(self))
        tr = self.tracks.get(mid)
        if tr is None or tr.get('confirmed'):
            return False
        if not tr.get('points') and not tr.get('quality_points'):
            return False
        try:
            pos = np.asarray(self.tf_point(self.point_estimate(tr)), dtype=float)[:2]
        except (TransformException, ValueError, TypeError, IndexError):
            return False
        if not np.isfinite(pos).all():
            return False
        tr_closest = tr.get('closest', float('inf'))
        confirmed_entries = []
        for cid, ctr in sorted(self.tracks.items()):
            if cid == mid or not ctr.get('confirmed'):
                continue
            if not ctr.get('points') and not ctr.get('quality_points'):
                continue
            try:
                cpos = np.asarray(self.tf_point(self.point_estimate(ctr)), dtype=float)[:2]
            except (TransformException, ValueError, TypeError, IndexError):
                continue
            if not np.isfinite(cpos).all():
                continue
            dist = float(np.hypot(pos[0] - cpos[0], pos[1] - cpos[1]))
            confirmed_entries.append((cid, ctr, dist))
        # Pass 1: existing 0.35 m alias suppression ALWAYS takes strict precedence.
        for cid, ctr, dist in confirmed_entries:
            if dist <= 0.35 and (
                tr_closest > ctr.get('closest', float('inf')) + 0.30
                or len(ctr.get('quality_points') or ()) >= 20
            ):
                suppressed = getattr(self, '_suppressed_aliases', None)
                if suppressed is None:
                    suppressed = self._suppressed_aliases = set()
                pair = (mid, cid)
                if pair not in suppressed:
                    suppressed.add(pair)
                    if callable(getattr(self, 'event', None)):
                        self.event('alias_suppressed', id=mid, confirmed_id=cid, dist_m=round(dist, 3))
                return True
        # Pass 1b (far-alias, default OFF; W10 §25.8): latched, hysteretic alias suppression for far,
        # never-quality-observed tracks near a confirmed marker. OFF => not evaluated at all.
        if bool(getattr(self, 'far_alias_suppress_enabled', False)):
            if _far_alias_pass(self, mid, tr, tr_closest, confirmed_entries):
                return True
        # Pass 2 (Fix G): defer single-frame far tracks within 1.0 m of a confirmed marker,
        # with bounded sim-time timeout (45 s) or idle (no other frontier/hub work) release.
        if bool(getattr(self, 'ghost_track_confirm_guard', False)):
            min_obs = max(2, int(getattr(self, 'ghost_track_min_obs', 2)))
            min_range = float(getattr(self, 'ghost_track_min_range_m', 3.5))
            conf_rad = float(getattr(self, 'ghost_track_confirmed_radius_m', 1.0))
            obs_cnt = max(len(tr.get('points') or ()), len(tr.get('quality_points') or ()))
            if obs_cnt < min_obs and tr_closest > min_range:
                for cid, _ctr, dist in confirmed_entries:
                    if dist > conf_rad:
                        continue
                    defer_since = getattr(self, '_ghost_defer_since', None)
                    if defer_since is None:
                        defer_since = self._ghost_defer_since = {}
                    now_fn = getattr(self, 'now', None)
                    now_t = float(now_fn()) if callable(now_fn) else None
                    b_on = bool(getattr(self, 'far_alias_suppress_enabled', False))
                    if b_on:
                        epoch_g = _far_alias_clock_epoch(self, now_t if (now_t is not None and math.isfinite(now_t)) else None)
                        since_ep_g = getattr(self, '_far_alias_since_epoch', None)
                        if since_ep_g is None:
                            since_ep_g = self._far_alias_since_epoch = {}
                    if now_t is not None and mid not in defer_since:
                        defer_since[mid] = now_t
                        if b_on:
                            since_ep_g[mid] = epoch_g
                    max_defer_s = float(getattr(self, 'ghost_track_defer_max_s', 45.0))
                    deferred_s = (now_t - defer_since[mid]) if (now_t is not None and mid in defer_since) else 0.0
                    timeout_exit = (max_defer_s > 0.0 and deferred_s >= max_defer_s)
                    # B on (W10 §25.8 Astra fixes): a clock that stepped back since the defer start (below the start,
                    # or below any previously evaluated time: `_far_alias_clock_epoch`) releases at once and
                    # re-anchors the start as already expired in the current epoch, so neither the catching-up
                    # clock nor a repeated step back defers the track again.
                    clock_back_exit = bool(b_on and (
                        deferred_s < 0.0 or (mid in defer_since and since_ep_g.get(mid, epoch_g) != epoch_g)
                    ))
                    if clock_back_exit and max_defer_s > 0.0 and now_t is not None:
                        defer_since[mid] = now_t - max_defer_s
                        since_ep_g[mid] = epoch_g
                    idle_exit = bool(
                        getattr(self, '_ghost_defer_no_other_work', False)
                        or getattr(self, '_idle_plan_empty', False)
                    )
                    if timeout_exit or idle_exit or clock_back_exit:
                        released = getattr(self, '_released_ghost_tracks', None)
                        if released is None:
                            released = self._released_ghost_tracks = set()
                        if mid not in released:
                            released.add(mid)
                            if callable(getattr(self, 'event', None)):
                                self.event(
                                    'ghost_track_released',
                                    id=mid, confirmed_id=cid,
                                    reason=(
                                        'timeout' if timeout_exit
                                        else 'clock_backward' if clock_back_exit else 'no_other_work'
                                    ),
                                    deferred_s=round(deferred_s, 2),
                                    obs=obs_cnt,
                                    closest_m=round(float(tr_closest), 2),
                                    dist_m=round(dist, 3),
                                )
                        return False
                    deferred = getattr(self, '_deferred_ghost_tracks', None)
                    if deferred is None:
                        deferred = self._deferred_ghost_tracks = set()
                    pair = (mid, cid)
                    if pair not in deferred:
                        deferred.add(pair)
                        if callable(getattr(self, 'event', None)):
                            self.event(
                                'ghost_track_deferred',
                                id=mid, confirmed_id=cid, obs=obs_cnt,
                                closest_m=round(float(tr_closest), 2),
                                dist_m=round(dist, 3),
                            )
                    return True
        return False

    def _reacquire_tracks(self):
        tracks = []
        for mid, track in self.tracks.items():
            stamps = track['quality_stamps']
            if track['confirmed'] or not stamps:
                continue
            points = np.asarray(track['quality_points'])
            ok = np.median(np.linalg.norm(points - np.median(points, axis=0), axis=1)) <= .15
            if not ok:
                near_idx = self._near_quality_indices(track)
                if len(near_idx) >= 2:
                    npts = points[near_idx]
                    ok = np.median(np.linalg.norm(npts - np.median(npts, axis=0), axis=1)) <= .15
            if ok and not _check_confirmed_alias(self, mid):
                tracks.append(mid)
        return sorted(tracks, key=lambda mid: (-self.tracks[mid]['quality_stamps'][-1], mid))

    def _approach_needs_turn(self, mid, target, robot, now):
        track = self.tracks[mid]
        if (mid != self.targeting or track.get('reacquire_turned') or not self.goal
                or now - self.action_start < 1. or now - track['quality_stamps'][-1] < 1.
                or np.linalg.norm(target[:2] - robot) > 1.75
                or np.linalg.norm(self.approach_endpoint - robot) < .4):
            return False
        rotation = self.tf.lookup_transform('map', 'base_link', rclpy.time.Time()).transform.rotation
        heading = math.atan2(2 * (rotation.w * rotation.z + rotation.x * rotation.y),
                             1 - 2 * (rotation.y**2 + rotation.z**2))
        bearing = math.atan2(target[1] - robot[1], target[0] - robot[0])
        return abs(math.remainder(bearing - heading, 2 * math.pi)) > .45

    def _reacquire_tick(self, ids, now, robot):
        busy = self.goal or self.pending
        if busy and (self.cancel_requested or now - self.action_start > self.action_timeout):
            return False
        if busy and self.action_kind == 'approach' and self.targeting is not None:
            if self.tracks[self.targeting]['confirmed']:
                self.cancel()
                return True
        interruptible = self.action_kind in ('explore', 'coverage', 'structure_view', 'scan')
        if busy and (not interruptible and self.action_kind != 'approach'
                     or self.action_kind == 'scan' and not self.goal):
            return False
        if now < self.observe_until:
            return False

        for mid in ids:
            track = self.tracks[mid]
            stamp = track.get('near_quality_stamp', -math.inf)
            if (stamp == track['quality_stamps'][-1] and 0 <= now - stamp <= .75
                    and now - track.get('last_reacquire_hold', -math.inf) >= 6.):
                # A newly decoded near frame can be lost to another step or turn.
                track['last_reacquire_hold'] = now
                self.observe_until = min(now + 1.7, self.started + self.limit)
                if busy:
                    self.cancel()
                self.event('marker_reacquire_hold', id=mid, stamp=stamp, until=self.observe_until)
                return True
        remaining = self.started + self.limit - now
        speed = getattr(self, 'travel_speed', .20)
        if speed <= 0 or remaining <= 1.7:
            return False
        for mid in ids:
            track = self.tracks[mid]
            previous = track.setdefault('reacquire_views', [])
            stale_glimpse = len(track['quality_stamps']) < 5 and now - track['quality_stamps'][-1] > 12.
            if (len(previous) >= (1 if stale_glimpse else 3)
                    or now < track.get('reacquire_after', -math.inf)):
                continue
            try:
                _, normal, standoff, _ = self.target_view(track)
                target = self.tf_point(np.median(track['quality_points'], axis=0))
                if busy and not interruptible and not self._approach_needs_turn(mid, target, robot, now):
                    continue
            except TransformException:
                continue
            # Avoid rescanning a blocked or not-yet-mapped area at the tick frequency.
            track['reacquire_after'] = now + 2.
            grid = self.grid_info()
            scene, res, origin = grid
            if getattr(self, 'raised', None) is not None:
                scene = self.raised.augment(scene, res, origin, key=self.map_version)
            size = self._size_estimate(track)

            def eligible(pts):
                if hasattr(self, '_goal_mask'):
                    return self._goal_mask(pts, *grid, self.scan_clearance, self.virtual_clearance, soft=True)
                return np.ones(len(pts), dtype=bool)

            reacq_kw = {}
            if bool(getattr(self, 'approach_confirm_range_cap', False)):
                reacq_kw['max_distance'] = self._approach_max_distance(1.75)
                reacq_kw['near_margin'] = self._reacquire_near_margin()
            view = self.measured('marker_reacquire', lambda: reacquire_view(
                scene, res, origin, robot, target, normal, standoff, size, self.camera_k, self.reacquire_height_px,
                previous, eligible, min(remaining - 1.7, 45.) * speed, **reacq_kw))
            if view is None:
                continue
            xy, path = view
            if busy:
                if not interruptible:
                    # Nav2 normally rotates at the endpoint. When the camera has lost the
                    # ID en route, turn here only if this very spot passes the view filters.
                    if path > .12:
                        continue
                    track['reacquire_turned'] = True
                    self.event('marker_reacquire_reaim', id=mid)
                self.cancel()
                self.need_scan = False
                # Recheck the live map and filters when the cancellation completes.
                track['reacquire_after'] = now
                return True
            yaw = math.atan2(target[1] - xy[1], target[0] - xy[0])
            self.targeting = mid
            self.navigate(xy, yaw, 'approach')
            if self.pending or self.goal:
                previous.append(xy.copy())
                self.attempts[mid] = now
                track['attempt_count'] += 1
                self._record_hyp_approach_view(track, xy)
                self.action_timeout = min(self.action_timeout, max(5., path / speed * 1.6 + 8.), remaining)
                self.event('marker_reacquire_view', id=mid, attempt=len(previous), x=float(xy[0]),
                           y=float(xy[1]), yaw=yaw, path_m=path, timeout_s=self.action_timeout,
                           quality_stamp=track['quality_stamps'][-1])
                return True
            self.targeting = None
        return False

    def cancel(self):
        self.cancel_requested = True
        if (getattr(self, 'run_meta_diagnostics_enabled', False) is True
                and getattr(self, '_terminal_reason', None) is not None):
            from autopilot_package import run_policy
            run_policy.cancel_targets(self)
            return
        if self.goal:
            self.goal.cancel_goal_async()

    def _dispatch_structure_pair(self, navigate, xy, yaw, pair):
        # The demo can veto the goal, substitute coverage, or split it into weave legs.
        # Only a native structure-view send within this call can acquire the pair.
        self._dispatch_pair = pair
        try:
            navigate(xy, yaw, 'structure_view')
        finally:
            self._dispatch_pair = None

    def _structure_completion(self, future, status):
        action = self._structure_action
        if action.future is not future:
            return
        self._structure_action = None
        if (action.handle is not self.goal or self.action_kind != 'structure_view'
                or status != 4 or self.cancel_requested or self.finished
                or self.started is None or self.now() >= self.started + self.limit):
            return
        if action.continuation is not None:
            # Transfer eligibility one successful native segment at a time. Clearing
            # or replacing the sweep for a recovery/inspection invalidates the chain.
            if self.sweep_queue and self.sweep_queue[0] is action.continuation:
                self.sweep_queue[0] = (*action.continuation, action.pair)
            return
        mid, sibling = action.pair
        for index, entry in enumerate(self.local_views):
            if entry is sibling:
                del self.local_views[index]
                self.event('structure_sibling_retired', source_id=mid,
                           x=float(sibling[0][0]), y=float(sibling[0][1]))
                break

    def send(self, client, goal, kind, timeout=45.):
        if (getattr(self, 'run_meta_diagnostics_enabled', False) is True
                and getattr(self, '_terminal_reason', None) is not None):
            return
        self.pending, self.action_kind = True, kind
        self.action_start, self.cancel_requested = self.now(), False
        self.action_timeout = timeout
        if (getattr(self, 'run_meta_diagnostics_enabled', False) is True
                and getattr(self, '_terminal_reason', None) is not None):
            self.pending, self.cancel_requested = False, True
            return
        request = client.send_goal_async(goal)
        if getattr(self, 'structure_pair_retire', False):
            self._structure_action = None
            if kind == 'structure_view' and client is self.nav and self._dispatch_pair is not None:
                sweep = getattr(self, 'sweep_queue', ())
                self._structure_action = _StructureAction(request, self._dispatch_pair, sweep[0] if sweep else None)
        request.add_done_callback(self.accepted)
        if (getattr(self, 'run_meta_diagnostics_enabled', False) is True
                and not getattr(self, '_in_tick', False) and not getattr(self, '_policy_meta_written', False)):
            # Standalone node. Demo flushes after the first tick, outside its profiler.
            from autopilot_package import run_policy
            run_policy.started(self)

    def accepted(self, future):
        if (getattr(self, 'run_meta_diagnostics_enabled', False) is True
                and getattr(self, '_terminal_reason', None) is not None):
            from autopilot_package import run_policy
            run_policy.late_request(self, future)
            return
        try:
            handle = future.result()
        except Exception as exc:
            self.event('action_error', error=str(exc))
            self.pending = False
            return
        self.pending = False
        if not handle.accepted:
            self.event('goal_rejected', kind=self.action_kind)
            if self.action_kind == 'approach':
                req_bind = getattr(self, '_approach_confirm_cancelled_req', None)
                pending_match = (
                    bool(getattr(self, '_approach_confirm_cancelled_pending', False))
                    and (req_bind is None or req_bind is future)
                )
                if not pending_match:
                    self._mark_close_approach_failed()
                else:
                    self._approach_confirm_cancelled_handle = None
                    self._approach_confirm_cancelled_pending = False
                    self._approach_confirm_cancelled_req = None
                    self._approach_confirm_cancelled_seq = None
                    self._approach_confirm_cancelled_id = None
                self._approach_hypothesis = None
            self.goal = None
            return
        self.goal = handle
        req_bind = getattr(self, '_approach_confirm_cancelled_req', None)
        if (self.action_kind == 'approach'
                and bool(getattr(self, '_approach_confirm_cancelled_pending', False))
                and (req_bind is None or req_bind is future)):
            self._approach_confirm_cancelled_handle = handle
            self._approach_confirm_cancelled_pending = False
            self._approach_confirm_cancelled_req = None
        result = handle.get_result_async()
        action = getattr(self, '_structure_action', None)
        if action is not None and action.future is future:
            action.future, action.handle = result, handle
        component = getattr(self, 'arrival_component', None)
        if component is None:
            result.add_done_callback(self.result)
        else:
            result.add_done_callback(component.bind(self, handle, self.action_kind, result))
        if self.finished or self.cancel_requested:
            handle.cancel_goal_async()

    def result(self, future):
        kind = self.action_kind
        try:
            status = future.result().status
        except Exception:
            status = -1
        self.event('action_result', kind=kind, status=status)
        if getattr(self, '_structure_action', None) is not None:
            self._structure_completion(future, status)
        self.goal, self.pending = None, False
        if kind in ('explore','coverage'):
            self.need_scan = True
        elif kind == 'approach':
            cancelled = bool(getattr(self, 'cancel_requested', False))
            if status != 4 and not cancelled:
                self._mark_close_approach_failed()
            elif status == 4 and not cancelled and bool(getattr(self, 'approach_retry_cap_enabled', False)):
                ap_hyp = getattr(self, '_approach_hypothesis', None)
                ap_mid = ap_hyp[0] if (ap_hyp is not None and len(ap_hyp) >= 1) else None
                if ap_mid is None:
                    ap_mid = getattr(self, 'targeting', None)
                if ap_mid is None:
                    ap_mid = getattr(self, '_inspection_id', None)
                ap_tr = self.tracks.get(ap_mid) if ap_mid is not None else None
                if ap_tr is not None and not ap_tr.get('confirmed'):
                    ap_goal = getattr(self, '_approach_goal_xy', None)
                    ap_xy = None
                    if ap_goal is not None and ap_goal[0] == ap_mid:
                        ap_xy = ap_goal[2]
                    else:
                        try:
                            ap_xy = np.asarray(self.robot(), dtype=float)[:2]
                        except (TransformException, ValueError, TypeError, AttributeError):
                            ap_xy = None
                    if ap_xy is not None:
                        self._record_hyp_approach_view(ap_tr, ap_xy)
                        ap_tr['hyp_last_arrived_xy'] = np.asarray(ap_xy, dtype=float)[:2].copy()
                        ap_tr['hyp_last_arrived_at'] = float(self.now())
                    cycle_on_r = bool(getattr(self, 'approach_bearing_cycle', False))
                    max_att_r = len(APPROACH_RETRY_BEARINGS) if cycle_on_r else 3
                    if self._hyp_approach_attempts(ap_tr) >= max_att_r:
                        self._mark_close_approach_failed(ap_mid)
            if getattr(self, 'run_meta_diagnostics_enabled', False) is True:
                arrival_hypothesis = getattr(self, '_approach_hypothesis', None)
            self._approach_hypothesis = None
            self._approach_goal_xy = None
            self.observe_until = self.now()+2.
            self.need_scan=True
            self.force_scan=True
            if (getattr(self, 'run_meta_diagnostics_enabled', False) is True
                    and status == 4 and not cancelled and not self.finished):
                from autopilot_package import run_policy
                run_policy.approach_arrived(self, arrival_hypothesis)
        elif kind == 'structure_view':
            self.observe_until=self.now()+1.2
        elif kind == 'scan':
            self.need_scan = self.force_scan
            if status == 4:
                try:self.observed.append(self.robot().copy())
                except TransformException:pass

    def navigate(self, xy, yaw, kind, *, behavior_tree='', path_m=None):
        self._approach_confirm_cancelled_handle = None
        self._approach_confirm_cancelled_pending = False
        self._approach_confirm_cancelled_req = None
        self._approach_confirm_cancelled_seq = None
        self._approach_confirm_cancelled_id = None
        if self.marker_reacquire and kind == 'approach':
            self.approach_endpoint = np.asarray(xy).copy()
        if kind == 'approach':
            ap_mid = getattr(self, 'targeting', None)
            if ap_mid is None:
                ap_mid = getattr(self, '_inspection_id', None)
            ap_tr = self.tracks.get(ap_mid) if ap_mid is not None else None
            if ap_tr is not None:
                self._sync_r1_hypothesis(ap_tr)
                anc = self._hypothesis_position(ap_tr)
                self._approach_hypothesis = (
                    ap_mid,
                    int(ap_tr.get('hypothesis_gen', 0)),
                    anc.copy() if anc is not None else None,
                )
                self._approach_goal_xy = (
                    ap_mid,
                    int(ap_tr.get('approach_hyp_gen', 0)),
                    np.asarray(xy, dtype=float)[:2].copy(),
                )
            else:
                self._approach_hypothesis = None
                self._approach_goal_xy = None
        else:
            self._approach_hypothesis = None
            self._approach_goal_xy = None
        # Demo's legacy marker pull is dispatched as coverage with the travel heading.
        # Keep its filtered destination and action accounting; centre the measured ID.
        if self.marker_reacquire and kind == 'coverage':
            pull = getattr(getattr(self, 'pulls', None), 'active', None)
            if pull and tuple(xy) == pull[1] and pull[0] in self._reacquire_tracks():
                try:
                    target = self.tf_point(np.median(self.tracks[pull[0]]['quality_points'], axis=0))
                    yaw = math.atan2(target[1] - xy[1], target[0] - xy[0])
                except TransformException:
                    pass
        goal = NavigateToPose.Goal()
        goal.behavior_tree = behavior_tree
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = map(float, xy)
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
        min_timeout = float(getattr(self, 'nav_timeout_min_s', 45.))
        if kind == 'approach':
            min_timeout = max(35., min_timeout)
        timeout_speed = max(0.10, float(getattr(self, 'nav_timeout_speed_mps', .20)))
        timeout, path_m_val = min_timeout, None
        if (path_m is not None
                and bool(getattr(self, 'nflb_still_gated_dwell_enabled', False))
                and math.isfinite(float(path_m)) and float(path_m) >= 0.0):
            path_m_val = float(path_m)
            timeout = float(np.clip(14.+path_m_val/timeout_speed, min_timeout, 100.))
        elif self.adaptive and self.map_msg is not None:
            try:
                grid, res, origin = self.grid_info()
                robot = self.robot()
                field = geodesic_field(safe_grid(grid, res, robot, origin), res, origin, robot)
                row, col = world_to_cell(xy, res, origin)
                if 0 <= row < grid.shape[0] and 0 <= col < grid.shape[1] and np.isfinite(field[row, col]):
                    path_m_val = float(field[row, col])
                    # At 0.25 m/s a long valid path can exceed the former fixed 45 s.
                    timeout = float(np.clip(14.+path_m_val/timeout_speed, min_timeout, 100.))
            except TransformException:
                pass
        self.event('navigate', kind=kind, x=float(xy[0]), y=float(xy[1]),
                   path_distance_m=path_m_val, action_timeout_sec=timeout)
        self.send(self.nav, goal, kind, timeout)

    def _odom_point_estimate(self, tr):
        """Return raw odom-frame point estimate from stored `odom_*` buffers, or None if unavailable."""
        buf_keys = (
            'points', 'quality_points', 'clean_quality_points',
            'close_points', 'still_close_points',
        )
        has_any = False
        for k in buf_keys:
            buf = tr.get(k) or ()
            obuf = tr.get('odom_' + k) or ()
            if len(buf) > 0:
                if len(obuf) != len(buf):
                    return None
                has_any = True
        if not has_any:
            return None
        tr_odom = dict(tr)
        for k in buf_keys:
            obuf = tr.get('odom_' + k) or ()
            if len(obuf) > 0:
                tr_odom[k] = list(obuf)
        return self.point_estimate(tr_odom)

    def _reanchored_estimates(self, tr, reanchor_tf):
        """Re-express stored raw odom_xyz buffers using the latest map<-odom TF (R2a)."""
        if reanchor_tf is None:
            return None
        buf_keys = (
            'points', 'quality_points', 'clean_quality_points',
            'close_points', 'still_close_points',
        )
        has_any = False
        for k in buf_keys:
            buf = tr.get(k) or ()
            obuf = tr.get('odom_' + k) or ()
            if len(buf) > 0:
                if len(obuf) != len(buf):
                    return None
                has_any = True
        if not has_any:
            return None
        t_mo, q_mo = reanchor_tf
        tr_map = dict(tr)
        tr_odom = dict(tr)
        for k in buf_keys:
            obuf = tr.get('odom_' + k) or ()
            if len(obuf) > 0:
                tr_odom[k] = list(obuf)
                tr_map[k] = [transform_point(op, t_mo, q_mo) for op in obuf]
        return self.point_estimate(tr_map), self.point_estimate(tr_odom)

    def report(self, reason=None, *, final=False):
        final = final and self.finished and getattr(self, 'timeout_promote_candidates', False) is True
        grid_data = self.grid_info() if self.map_msg is not None else None
        # Take ONE consistent map<-odom TF snapshot for BOTH R2a target re-anchoring
        # and the recorded `map_to_odom` transform metadata (R2a snapshot consistency).
        map_to_odom_snapshot = None
        try:
            tr_mo = self.tf.lookup_transform('map', 'odom', rclpy.time.Time()).transform
            map_to_odom_snapshot = (
                [float(tr_mo.translation.x), float(tr_mo.translation.y), float(tr_mo.translation.z)],
                [float(tr_mo.rotation.x), float(tr_mo.rotation.y),
                 float(tr_mo.rotation.z), float(tr_mo.rotation.w)],
            )
        except (TransformException, AttributeError):
            map_to_odom_snapshot = None
        if final:
            diagnostics = []
            report_tracks = _final_tracks(self.tracks, diagnostics, getattr(self, '_boolean_odom_samples', ()))
            if reason == 'all_targets_found':
                report_tracks = ((mid, tr) for mid, tr in report_tracks if tr['confirmed'])
            if map_to_odom_snapshot and not all(math.isfinite(v) for part in map_to_odom_snapshot for v in part):
                diagnostics.append({'id': None, 'field': 'map_to_odom'})
                map_to_odom_snapshot = None
        reanchor_on = bool(getattr(self, 'track_odom_reanchor', False))
        reanchor_tf = map_to_odom_snapshot if reanchor_on else None
        targets = []
        for mid, tr in sorted(report_tracks if final else self.tracks.items()):
            if final and tr['confirmed']:
                result = _confirmed_report_estimate(self, mid, tr, diagnostics, reanchor_on, reanchor_tf)
                if result is None:
                    continue
                p, odom_est, tf_used = result
                reanchored = (p, odom_est) if tf_used == 'latest_map_to_odom' else None
            else:
                reanchored = self._reanchored_estimates(tr, reanchor_tf) if reanchor_tf is not None else None
                if reanchored is not None:
                    p, odom_est = reanchored
                    tf_used = 'latest_map_to_odom'
                else:
                    try:
                        track_est = self.point_estimate(tr)
                        if final and not _valid_marker_xyz(track_est):
                            diagnostics.append({'id': mid, 'field': 'track_estimate'})
                            continue
                        p = self.tf_point(track_est)
                    except TransformException:
                        continue
                    indep_odom = self._odom_point_estimate(tr) if reanchor_on else None
                    if indep_odom is not None:
                        odom_est = indep_odom
                        tf_used = 'stored_map_fallback'
                    else:
                        odom_est = track_est
                        tf_used = 'tf_point'
                # Standalone T16 retains its original re-anchoring prerequisite.
                if (getattr(self, 'report_depth_inv_bias_k', 0.0) and self.finished
                        and tr['confirmed'] and reanchored is not None):
                    corrected = self._report_depth_estimates(tr, reanchor_tf)
                    if corrected is not None:
                        p, odom_est = corrected
            if final and (not _valid_marker_xyz(p) or (not tr['confirmed'] and not _valid_marker_xyz(odom_est))):
                diagnostics.append({'id': mid, 'field': 'transformed_xyz'})
                continue
            px, py = float(p[0]), float(p[1])
            if not tr['confirmed'] and grid_data is not None:
                grid, res, origin = grid_data
                if final:
                    # Finite metres can still overflow when divided by the map resolution.
                    try:
                        with np.errstate(over='raise', invalid='raise', divide='raise'):
                            rr, cc = world_to_cell((px, py), res, origin)
                    except (ArithmeticError, ValueError):
                        diagnostics.append({'id': mid, 'field': 'map_cell'})
                        continue
                else:
                    rr, cc = world_to_cell((px, py), res, origin)
                if not (0 <= rr < grid.shape[0] and 0 <= cc < grid.shape[1]) or grid[rr, cc] < 0:
                    snapped = snap_target_to_surface(grid, res, origin, (px, py), max_snap=1.0)
                    if final and not all(_finite_marker_number(v) for v in snapped):
                        diagnostics.append({'id': mid, 'field': 'snapped_xy'})
                        continue
                    px, py = float(snapped[0]), float(snapped[1])
            targets.append(dict(id=mid, x=px, y=py, z=float(p[2]),
                                confirmed=tr['confirmed'], observations=len(tr['points']), closest_m=tr['closest'],
                                quality_observations=len(tr['quality_points']),
                                odom_xyz=np.asarray(odom_est, dtype=float).tolist(),
                                reanchored=bool(reanchored is not None),
                                transform_used=tf_used,
                                observation_span_sec=tr['stamps'][-1]-tr['stamps'][0]))
            if final and tr['confirmed']:
                _sanitize_report_metadata(targets[-1], ('closest_m', 'odom_xyz', 'observation_span_sec'),
                                          diagnostics, mid)
            if final and not tr['confirmed']:
                # Do not let invalid derived metadata suppress other targets or the whole report.
                try:
                    targets[-1]['closest_m'] = float(tr['closest'])
                    json.dumps(targets[-1], allow_nan=False)
                except (TypeError, ValueError, OverflowError):
                    diagnostics.append({'id': mid, 'field': 'target_metadata'})
                    targets.pop()
        if (getattr(self, 'timeout_promote_candidates', False) is True and final and self.finished
                and reason in ('timeout', 'aborted')
                and not (getattr(self, 'timeout_promote_skip_on_abort', False) is True and reason == 'aborted')):
            from osp_tb4.core import marker_preview_pixel

            # A confirmed track still occupies its slot if its final TF lookup failed.
            confirmed_ids = (mid for mid, tr in self.tracks.items() if tr['confirmed'])
            # A failed snap returns its input. Require an actual map cell before ranking.
            visible = [t for t in targets if not t['confirmed'] and grid_data is not None and
                       marker_preview_pixel(*grid_data, (t['x'], t['y'])) is not None]
            for t in _timeout_candidates(visible, self.target_count, confirmed_ids):
                t.update(timeout_promoted=True, submission_source='timeout_fallback_candidate')
        data = dict(state='finished' if self.finished else ('running' if self.started is not None else 'waiting'),
                    reason=reason, elapsed_sec=0. if self.started is None else self.now()-self.started,
                    time_limit_sec=self.limit, targets=targets, frame='map')
        data['navigation_states']=dict(self.navigation_readiness.states)
        if final:
            _sanitize_report_metadata(data, ('elapsed_sec', 'time_limit_sec', 'navigation_states'), diagnostics)
        if final and diagnostics:
            data['target_diagnostics'] = diagnostics
        if map_to_odom_snapshot is not None:
            t_snap, q_snap = map_to_odom_snapshot
            data['map_to_odom'] = dict(xyz=list(t_snap), quaternion_xyzw=list(q_snap))
        temporary = self.out/'mission.json.tmp'
        temporary.write_text(json.dumps(data, indent=2, allow_nan=not final))
        temporary.replace(self.out/'mission.json')
        self.status_pub.publish(String(data=json.dumps(data, allow_nan=not final)))
        array = MarkerArray()
        for t in targets:
            if t['observations'] < 5 and t.get('timeout_promoted') is not True and not (final and t['confirmed']):
                continue
            for ns, typ in [('targets', Marker.SPHERE), ('labels', Marker.TEXT_VIEW_FACING)]:
                m = Marker()
                m.header.frame_id, m.header.stamp = 'map', self.get_clock().now().to_msg()
                m.ns, m.id, m.type, m.action = ns, t['id'], typ, Marker.ADD
                m.pose.position.x, m.pose.position.y = t['x'], t['y']
                m.pose.position.z = .15 if ns == 'targets' else .5
                m.pose.orientation.w = 1.
                m.scale.x = m.scale.y = m.scale.z = .20
                m.color.r, m.color.g, m.color.a = (0.1 if t['confirmed'] else 1.), .9, 1.
                m.text = f"ID {t['id']} ({t['x']:.2f}, {t['y']:.2f})"
                array.markers.append(m)
        if getattr(self, 'timeout_promote_candidates', False) is True:
            published = {m.id for m in array.markers}
            previous = getattr(self, '_published_report_ids', set())
            if final:
                for mid in sorted(previous - published):
                    for ns in ('targets', 'labels'):
                        m = Marker()
                        m.header.frame_id, m.header.stamp = 'map', self.get_clock().now().to_msg()
                        m.ns, m.id, m.action = ns, mid, Marker.DELETE
                        array.markers.append(m)
        self.markers.publish(array)
        if getattr(self, 'timeout_promote_candidates', False) is True:
            # Omission from an intermediate array does not remove markers in existing subscribers.
            self._published_report_ids = published if final else previous | published
        return data

    def finish(self, reason):
        if getattr(self, 'run_meta_diagnostics_enabled', False) is True:
            from autopilot_package import run_policy
            if getattr(self, '_submission_done', False) or getattr(self, '_terminal_stopping', False):
                return
            reason = run_policy.begin_submission(self, reason)
        else:
            if self.finished:
                return
            self.finished = True
            self.cancel()
            self.stop.publish(Bool(data=True))
            self.velocity.publish(Twist())
            self.event('finished', reason=reason)
        (self.out/'planner_metrics.json').write_text(json.dumps(dict(
            mission_mode='adaptive' if self.adaptive else 'baseline',
            surface_memory_cells=len(self.visibility.seen),
            timings_ms={name: dict(calls=len(values), median=float(np.median(values)),
                                  p95=float(np.percentile(values, 95)), total=float(sum(values)))
                        for name, values in self.timings.items()}), indent=2))
        np.savez_compressed(self.out/'visibility_memory.npz',
                            seen_xy=np.asarray(list(self.visibility.seen),dtype=int).reshape(-1,2),
                            cell_size=self.visibility.cell_size)
        if getattr(self, 'timeout_promote_candidates', False) is True:
            report = self.report(reason, final=True)
        else:
            report = self.report(reason)
        with (self.out/'markers.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['id', 'x', 'y'])
            for target in report['targets']:
                if target['confirmed']:
                    writer.writerow([target['id'], target['x'], target['y']])
            if getattr(self, 'timeout_promote_candidates', False) is True:
                promoted = sorted((t for t in report['targets'] if t.get('timeout_promoted') is True),
                                  key=_timeout_rank)
                for target in promoted:
                    writer.writerow([target['id'], target['x'], target['y']])
        (self.out/'markers.json').write_text(json.dumps(
            report['targets'], indent=2, allow_nan=getattr(self, 'timeout_promote_candidates', False) is not True))
        if self.map_msg is not None:
            grid, res, origin = self.grid_info()
            image = occupancy_to_pgm(grid)
            if getattr(self, 'timeout_promote_candidates', False) is True:
                _write_submission_image(self, 'map.pgm', image, reason)
            else:
                cv2.imwrite(str(self.out/'map.pgm'), image)
            if getattr(self, 'run_meta_diagnostics_enabled', False) is True:
                run_policy.verify_image(self, 'map.pgm', image, reason)
            (self.out/'map.yaml').write_text(
                f'image: map.pgm\nmode: trinary\nresolution: {res}\norigin: {origin}\n'
                'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n')
            from osp_tb4.core import annotated_map_image
            preview = annotated_map_image(grid, res, origin, report['targets'],
                                          strict=getattr(self, 'timeout_promote_candidates', False) is True)
            if getattr(self, 'timeout_promote_candidates', False) is True:
                _write_submission_image(self, 'map_with_markers.png', preview, reason)
            else:
                cv2.imwrite(str(self.out/'map_with_markers.png'), preview)
            if getattr(self, 'run_meta_diagnostics_enabled', False) is True:
                run_policy.verify_image(self, 'map_with_markers.png', preview, reason)
        if getattr(self, 'timeout_promote_candidates', False) is True:
            # Log only submissions whose report, publications and file writes succeeded.
            for t in promoted:
                self.event('timeout_candidate_promoted', reason=reason, id=t['id'],
                           x=t['x'], y=t['y'], z=t['z'], closest_m=t['closest_m'],
                           observations=t['observations'], quality_observations=t['quality_observations'])
        if getattr(self, 'run_meta_diagnostics_enabled', False) is True:
            from autopilot_package import run_policy
            self._submission_done = True
            run_policy.finished(self, reason)

    def _structure_tier_clear(self, robot, pts):
        """Return boolean mask of structure viewpoints whose destination clears active raised obstacles."""
        arr = np.asarray(pts, dtype=float)
        if not len(arr):
            return np.ones(0, dtype=bool)
        pts = np.atleast_2d(arr)[:, :2]
        tiers = getattr(self, 'tiers', None)
        layer = getattr(self, 'raised', None)
        if (tiers is None or layer is None
                or not getattr(tiers, 'clearance', 0.0)
                or (getattr(tiers, 'tier', 1) != 1 and not getattr(tiers, 'all_tiers', False))):
            return np.ones(len(pts), dtype=bool)
        radius = tiers.clearance + layer.cell / math.sqrt(2)
        obs = np.asarray(tiers._obstacles(layer), float).reshape(-1, 2)
        if not np.isfinite(obs).all() or not math.isfinite(radius):
            return np.zeros(len(pts), dtype=bool)
        if not len(obs):
            return np.ones(len(pts), dtype=bool)
        diff = obs[None, :, :] - pts[:, None, :]
        d2 = np.einsum('ijk,ijk->ij', diff, diff)
        return ~np.any(d2 <= radius ** 2, axis=1)

    @staticmethod
    def _close_gate_fallback(tr, cur_gen, now, ready_at, fallback_s):
        """Read the exemption for a synchronized, parent-ready hypothesis."""
        reason_fb = None
        failed_same_hyp = (
            bool(tr.get('close_approach_failed', False))
            and (tr.get('close_approach_failed_gen') is None
                 or int(tr.get('close_approach_failed_gen')) == cur_gen)
        )
        if failed_same_hyp:
            reason_fb = 'approach_unreachable'
        elif now - float(ready_at) >= fallback_s:
            reason_fb = 'timeout'
        return reason_fb

    def tick(self):
        if (getattr(self, 'run_meta_diagnostics_enabled', False) is True
                and getattr(self, '_terminal_reason', None) is not None):
            from autopilot_package import run_policy
            run_policy.maintain_stop(self)
            return
        now = self.now()
        if now != self.last_clock:
            self.last_clock, self.clock_wall = now, time.monotonic()
        if self.finished:
            self.velocity.publish(Twist())
            return
        if self.started is None and now-self.last_status>2.:
            self.report()
            self.last_status=now
        if self.started is not None and time.monotonic()-self.clock_wall > 10:
            self._finish_from_callback('clock_stalled')
            return
        try:
            robot = self.robot()
        except TransformException:
            if self.started is not None and now-self.started >= self.limit:
                self._finish_from_callback('timeout')
            return
        if self.started is None:
            if not (self.requested and self.map_msg and self.navigation_readiness.ready
                    and self.nav.server_is_ready() and self.spin.server_is_ready()):
                return
            if (getattr(self, 'run_meta_diagnostics_enabled', False) is True
                    and getattr(self, '_terminal_reason', None) is not None):
                return
            self.started = now
            self.navigation_readiness.enabled=False
            self.stop.publish(Bool(data=False))
            self.event('started')
        if now-self.started >= self.limit:
            self._finish_from_callback('timeout')
            return
        # R1 starvation fallback: if a track's CURRENT hypothesis meets the parent confirm rule
        # and either close approach to this hypothesis failed/was unreachable or
        # confirm_close_fallback_s elapsed without reaching close_min_obs, fall back cleanly.
        if bool(getattr(self, 'confirm_close_gate', False)):
            fallback_s = float(getattr(self, 'confirm_close_fallback_s', 30.0))
            for mid, tr in sorted(self.tracks.items()):
                if tr.get('confirmed'):
                    continue
                self._sync_r1_hypothesis(tr)
                ready_at = tr.get('parent_confirm_ready_at')
                if ready_at is None:
                    continue
                cur_parent_obs = self._parent_confirm_obs(tr)
                if cur_parent_obs is None:
                    for k in ('parent_confirm_ready_at', 'parent_confirm_obs',
                              'parent_confirm_gen', 'parent_confirm_anchor'):
                        tr.pop(k, None)
                    continue
                cur_gen = int(tr.get('hypothesis_gen', 0))
                if tr.get('parent_confirm_gen') is not None and int(tr.get('parent_confirm_gen')) != cur_gen:
                    for k in ('parent_confirm_ready_at', 'parent_confirm_obs',
                              'parent_confirm_gen', 'parent_confirm_anchor'):
                        tr.pop(k, None)
                    continue
                reason_fb = self._close_gate_fallback(tr, cur_gen, now, ready_at, fallback_s)
                if reason_fb is not None:
                    self._confirm_track(
                        mid, tr, int(cur_parent_obs),
                        fallback_reason=reason_fb,
                    )
        if sum(t['confirmed'] for t in self.tracks.values()) >= self.target_count:
            refine_s = float(getattr(self, 'final_close_refine_s', 0.0))
            close_m = float(getattr(self, 'close_range_fusion_m', 0.0))
            t1_cancel = bool(getattr(self, 'cancel_approach_on_confirm', False))
            target_dist_param = float(getattr(self, 'final_close_refine_dist_m', 0.0))
            if t1_cancel and target_dist_param > 0.0:
                t1_refine_m = float(getattr(self, 'cancel_approach_final_refine_dist_m', 1.65))
                if math.isfinite(t1_refine_m) and t1_refine_m > 0.0:
                    target_dist_param = max(target_dist_param, t1_refine_m)
            min_n_param = int(getattr(self, 'final_close_refine_min_samples', 0))
            target_m = target_dist_param if target_dist_param > 0.0 else close_m
            min_n = min_n_param if min_n_param > 0 else max(2, int(getattr(self, 'close_range_min_samples', 3)))
            active_id = getattr(self, 'targeting', None)
            if active_id is None:
                active_id = getattr(self, '_inspection_id', None)
            tr_active = self.tracks.get(active_id) if active_id is not None else None
            cpts = tr_active.get('close_points') or () if tr_active is not None else ()
            scpts = tr_active.get('still_close_points') or () if tr_active is not None else ()
            qclosest = tr_active.get('quality_closest', math.inf) if tr_active is not None else math.inf
            need_more_close = (len(cpts) < min_n or qclosest > target_m) if target_dist_param > 0.0 else (len(cpts) < min_n and qclosest > close_m)
            if t1_cancel and tr_active is not None and qclosest <= target_m:
                r1_gate_on = bool(getattr(self, 'confirm_close_gate', False))
                r1_ok = (not r1_gate_on) or (
                    self._r1_close_obs_count(tr_active) >= max(1, int(getattr(self, 'confirm_close_min_obs', 4)))
                )
                if r1_ok:
                    need_more_close = False
            active_approach = self.goal is not None and not self.cancel_requested and self.action_kind == 'approach'
            stationary_need = (self.goal is None and not getattr(self, 'pending', False)
                               and tr_active is not None and len(cpts) < min_n
                               and getattr(self, 'action_kind', None) == 'approach')
            still_hold = (
                float(getattr(self, 'cancel_approach_still_hold_s', 0.5))
                if t1_cancel
                else float(getattr(self, 'still_close_hold_s', 0.0))
            )
            still_target_n = 4 if still_hold > 0.0 else 5
            r1_final_hold_active = (
                bool(getattr(self, 'confirm_close_gate', False))
                and float(getattr(self, 'confirm_final_still_hold_s', 0.5)) > 0.0
            )
            still_goal_none = (hasattr(self, '_robot_still_for_fusion')
                               and tr_active is not None and len(scpts) < still_target_n
                               and getattr(self, 'action_kind', None) == 'approach'
                               and not (t1_cancel and r1_final_hold_active and not need_more_close)
                               and (self.goal is None and not getattr(self, 'pending', False)
                                    or (still_hold > 0.0 and not need_more_close)))
            if (refine_s > 0.0 and close_m > 0.0 and tr_active is not None
                    and ((need_more_close and (active_approach or stationary_need)) or still_goal_none)
                    and self.limit - (now - self.started) > 3.5):
                if still_hold > 0.0 and not need_more_close and active_approach and len(scpts) < still_target_n:
                    self.cancel()
                min_still_cap = still_hold if t1_cancel else max(1.2, still_hold)
                if getattr(self, '_final_refine_until', None) is None:
                    still_cap = min(refine_s, min_still_cap)
                    cap_s = (still_cap if (still_goal_none and not (need_more_close and (active_approach or stationary_need)))
                             else (min(refine_s, 1.8) if stationary_need else refine_s))
                    self._final_refine_until = min(now + cap_s, self.started + self.limit - 2.5)
                elif still_goal_none and not (need_more_close and (active_approach or stationary_need)):
                    self._final_refine_until = min(self._final_refine_until, now + min_still_cap, self.started + self.limit - 2.5)
                elif stationary_need:
                    self._final_refine_until = min(self._final_refine_until, now + 1.8, self.started + self.limit - 2.5)
                if now < self._final_refine_until:
                    if now - self.last_status > 2:
                        self.report()
                        self.last_status = now
                    return
            if (bool(getattr(self, 'confirm_close_gate', False))
                    and float(getattr(self, 'confirm_final_still_hold_s', 0.5)) > 0.0
                    and self.limit - (now - self.started) > 3.5):
                hold_s = float(getattr(self, 'confirm_final_still_hold_s', 0.5))
                last_cid = getattr(self, '_last_confirmed_id', None)
                tr_final = self.tracks.get(last_cid) if last_cid is not None else None
                if tr_final is None or not tr_final.get('confirmed'):
                    tr_final = tr_active if (tr_active is not None and tr_active.get('confirmed')) else None
                if tr_final is None:
                    conf_tracks = [t for t in self.tracks.values() if t.get('confirmed')]
                    if conf_tracks:
                        tr_final = max(
                            conf_tracks,
                            key=lambda t: (float(t.get('confirmed_at', -1.0)),
                                           float(t['stamps'][-1]) if t.get('stamps') else -1.0),
                        )
                scpts_final = (tr_final.get('still_close_points') or ()) if tr_final is not None else ()
                still_now = bool(getattr(self, '_robot_still_for_fusion', True))
                goal_busy = self.goal is not None or bool(getattr(self, 'pending', False))
                holding = (
                    getattr(self, '_final_still_since', None) is not None
                    or getattr(self, '_final_still_hold_cap', None) is not None
                )
                if (not holding and tr_final is not None
                        and (len(scpts_final) < 4 or not still_now or goal_busy)):
                    if goal_busy and not getattr(self, 'cancel_requested', False):
                        self.cancel()
                    self.velocity.publish(Twist())
                    self._final_still_hold_cap = min(now + max(1.8, hold_s + 1.0), self.started + self.limit - 2.5)
                    self._final_still_since = now if (still_now and not goal_busy) else None
                    holding = True
                if holding:
                    if goal_busy and not getattr(self, 'cancel_requested', False):
                        self.cancel()
                    self.velocity.publish(Twist())
                    # Require CONTINUOUS stillness: restart stillness clock whenever motion resumes
                    # or a goal is still active, while respecting the absolute cap.
                    if not still_now or goal_busy:
                        self._final_still_since = None
                    elif self._final_still_since is None:
                        self._final_still_since = now
                    still_done = (
                        still_now and not goal_busy
                        and self._final_still_since is not None
                        and (now - float(self._final_still_since)) >= hold_s
                    )
                    cap_reached = (
                        self._final_still_hold_cap is not None
                        and now >= float(self._final_still_hold_cap)
                    )
                    if not (still_done or cap_reached):
                        if now - self.last_status > 2:
                            self.report()
                            self.last_status = now
                        return
            self._final_still_since = None
            self._final_still_hold_until = None
            self._final_still_hold_cap = None
            self._final_refine_until = None
            self._finish_from_callback('all_targets_found')
            return
        if now-self.last_status > 2:
            self.report()
            self.last_status = now
        qualified = self._reacquire_tracks() if self.marker_reacquire else ()
        if self.marker_reacquire and self._reacquire_tick(qualified, now, robot):
            return
        planned_ids = {mid for mid in qualified if self.camera_k is not None
                       and self.tracks[mid]['normals'] and self.tracks[mid]['sizes']}
        cycle_on = bool(getattr(self, 'approach_bearing_cycle', False))
        cap_on = bool(getattr(self, 'approach_confirm_range_cap', False))
        retry_cap_on = bool(getattr(self, 'approach_retry_cap_enabled', False))
        min_retry_ang_rad = math.radians(float(getattr(self, 'approach_retry_min_angle_deg', 30.0)))
        cand_state_fn = getattr(self, '_approach_candidate_state', None)
        candidates = []
        cand_require_diff = {}
        for mid, t in self.tracks.items():
            if mid in planned_ids:
                continue
            ok_c, req_diff = (
                cand_state_fn(mid, t, now) if callable(cand_state_fn)
                else Autopilot._approach_candidate_state(self, mid, t, now)
            )
            if ok_c:
                candidates.append(mid)
                cand_require_diff[mid] = bool(req_diff)
        if self.goal or self.pending:
            if now-self.action_start > self.action_timeout:
                self.cancel()
            elif candidates and self.action_kind in ('explore','coverage','structure_view'):
                # Only interrupt a frontier when an observation viewpoint is
                # already reachable. Distant detections behind unknown cells
                # must not repeatedly cancel useful exploration.
                grid, res, origin = self.grid_info()
                for mid in candidates:
                    try:
                        p,normal,standoff,bearing = self.target_view(self.tracks[mid])
                    except TransformException:
                        continue
                    ap_kw = {}
                    prev_views = self.tracks[mid].get('approach_views') if cycle_on else None
                    if prev_views:
                        ap_kw['avoid_points'] = prev_views
                    if retry_cap_on and cand_require_diff.get(mid, False):
                        hyp_views = self.tracks[mid].get('hyp_approach_views') or self.tracks[mid].get('approach_views') or ()
                        if not hyp_views:
                            continue
                        ap_kw['strict_view_angle_rad'] = min_retry_ang_rad
                        ap_kw['view_angle_points'] = hyp_views
                    if cap_on and np.asarray(p).size >= 3:
                        sz_fn = getattr(self, '_approach_track_size', None)
                        sz = sz_fn(self.tracks[mid]) if callable(sz_fn) else Autopilot._approach_track_size(self, self.tracks[mid])
                        if sz > 0.0:
                            ap_kw['target_z'] = float(p[2])
                            ap_kw['target_size'] = sz
                    ap_goal = self.approach(grid, res, origin, robot, p[:2], normal, standoff, bearing, **ap_kw)
                    if ap_goal is not None:
                        self.cancel()
                        self.need_scan = False
                        break
            return
        if now < self.observe_until:
            return
        grid, res, origin = self.grid_info()
        for mid in candidates:
            try:
                p,normal,standoff,bearing = self.target_view(self.tracks[mid])
            except TransformException:
                continue
            ap_kw = {}
            prev_views = self.tracks[mid].get('approach_views') if cycle_on else None
            if prev_views:
                ap_kw['avoid_points'] = prev_views
            need_diff_view = bool(retry_cap_on and cand_require_diff.get(mid, False))
            if need_diff_view:
                hyp_views = self.tracks[mid].get('hyp_approach_views') or self.tracks[mid].get('approach_views') or ()
                if not hyp_views:
                    self._retire_approach_hypothesis(mid, self.tracks[mid], now, 'cap_reached')
                    continue
                ap_kw['strict_view_angle_rad'] = min_retry_ang_rad
                ap_kw['view_angle_points'] = hyp_views
            if cap_on and np.asarray(p).size >= 3:
                sz_fn = getattr(self, '_approach_track_size', None)
                sz = sz_fn(self.tracks[mid]) if callable(sz_fn) else Autopilot._approach_track_size(self, self.tracks[mid])
                if sz > 0.0:
                    ap_kw['target_z'] = float(p[2])
                    ap_kw['target_size'] = sz
            xy = self.approach(grid, res, origin, robot, p[:2], normal, standoff, bearing, **ap_kw)
            if xy is not None:
                # A map that does not yet expose a reachable viewpoint is not
                # an inspection attempt. Keep a strong one-frame clue pending.
                self.attempts[mid] = now
                self.tracks[mid]['attempt_count']+=1
                if cycle_on:
                    views = self.tracks[mid].setdefault('approach_views', [])
                    views.append(np.asarray(xy, float)[:2].copy())
                    if len(views) > 8:
                        del views[:-8]
                self._record_hyp_approach_view(self.tracks[mid], xy)
                self.event('inspection',id=mid,attempt=self.tracks[mid]['attempt_count'],
                    view_bearing=bearing,quality_observations=len(self.tracks[mid]['quality_points']))
                if self.marker_reacquire:
                    self.targeting = mid
                self._inspection_id = mid
                self.navigate(xy, math.atan2(p[1]-xy[1], p[0]-xy[0]), 'approach')
                return
            if need_diff_view:
                self._retire_approach_hypothesis(mid, self.tracks[mid], now, 'no_different_viewpoint')
            if bool(getattr(self, 'confirm_close_gate', False)):
                tr_u = self.tracks[mid]
                self._sync_r1_hypothesis(tr_u)
                cur_parent_obs = self._parent_confirm_obs(tr_u)
                if cur_parent_obs is not None and tr_u.get('parent_confirm_ready_at') is not None:
                    self._mark_close_approach_failed(mid)
                    if tr_u.get('close_approach_failed'):
                        self._confirm_track(
                            mid, tr_u, int(cur_parent_obs),
                            fallback_reason='approach_unreachable',
                        )
                        return
        if self.need_scan:
            angle, novel = float(2*math.pi), -1
            force=self.force_scan
            self.force_scan=False
            if not force and self.adaptive and self.observed and now-self.last_full_scan < 90.:
                try:
                    tr = self.tf.lookup_transform('map', 'base_link', rclpy.time.Time()).transform
                    q = tr.rotation
                    yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
                    angle, novel = self.measured('scan_planning', lambda: self.visibility.scan_angle(
                        grid, res, origin, robot, yaw))
                except TransformException:
                    return
                if abs(angle) < .25:
                    self.event('scan_skipped', novel_rays=novel)
                    self.need_scan = False
                    self.observe_until = now+.8
                    self.observed.append(robot.copy())
                    return
            else:
                self.last_full_scan = now
            goal = Spin.Goal()
            goal.target_yaw = float(angle)
            goal.time_allowance.sec = 25
            self.scan_is_full=abs(angle)>6.
            self.event('scan', angle_rad=angle, novel_rays=novel)
            self.send(self.spin, goal, 'scan')
            return
        while self.pending_structures:
            mid=self.pending_structures.popleft()
            try:target=self.tf_point(self.point_estimate(self.tracks[mid]))[:2]
            except TransformException:continue
            centre,views=self.measured('structure_view_planning',lambda:structure_viewpoints(
                grid,res,origin,robot,target))
            if centre is None or any(np.linalg.norm(centre-old)<.6 for old in self.inspected_structures):
                continue
            self.inspected_structures.append(centre)
            if views:
                pts = np.asarray([v[0][:2] for v in views], dtype=float)
                keep = np.ones(len(views), dtype=bool)
                if hasattr(self, '_goal_mask'):
                    keep &= np.asarray(self._goal_mask(
                        pts, grid, res, origin,
                        getattr(self, 'scan_clearance', 0.0),
                        getattr(self, 'virtual_clearance', 0.0),
                        soft=True,
                    ), dtype=bool)
                if getattr(self, 'tiers', None) is not None and getattr(self, 'raised', None) is not None:
                    keep &= self._structure_tier_clear(robot, pts)
                views = [v for v, ok in zip(views, keep) if ok]
            if not views:
                continue
            if getattr(self, 'structure_pair_retire', False) and len(views) == 2:
                # A fresh slot identifies this batch even when two sources share coordinates.
                xy, face = views[1]
                sibling = (xy, face)
                views = [(*views[0], (mid, sibling)), sibling]
            self.local_views.extendleft(reversed(views))
            self.event('structure_views',source_id=mid,count=len(views),centre=centre.tolist())
        if self.local_views:
            entry = self.local_views.popleft()
            xy, face = entry[:2]
            self.visited.append(xy)
            yaw = math.atan2(face[1]-xy[1], face[0]-xy[0])
            if len(entry) == 3:
                self._dispatch_structure_pair(self.navigate, xy, yaw, entry[2])
            else:
                self.navigate(xy, yaw, 'structure_view')
            return
        fg_kw = {}
        fg_clr = float(getattr(self, 'frontier_goal_clearance', 0.0) or 0.0)
        if fg_clr > 0.0:
            fg_kw['goal_clearance'] = fg_clr
        if bool(getattr(self, 'goal_clearance_quantization_pad', False)):
            fg_kw['quantization_pad'] = True
        points = frontier_goals(grid, res, origin, robot, self.visited, **fg_kw)
        if not points:
            viewpoints = self.measured('viewpoint_planning', lambda: self.visibility.goals(
                grid, res, origin, robot, self.visited)) if self.adaptive else []
            if not viewpoints:
                viewpoints=coverage_goals(grid,res,origin,robot,self.observed,self.visited)
            if viewpoints:
                xy=viewpoints[0]
                self.visited.append(xy)
                self.navigate(xy,math.atan2(xy[1]-robot[1],xy[0]-robot[0]),'coverage')
                return
            self.visited.clear()
            self.need_scan = True
            self.observe_until = now+1.
            return
        xy = points[0]
        self.visited.append(xy)
        self.navigate(xy, math.atan2(xy[1]-robot[1], xy[0]-robot[0]), 'explore')


def main():
    rclpy.init()
    node = Autopilot()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        if rclpy.ok() and node.started is not None:
            node.finish('interrupted')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
