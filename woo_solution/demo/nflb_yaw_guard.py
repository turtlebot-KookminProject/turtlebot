"""Opt-in NFLB scoring on an already validated tour, with no new requests."""
import math
from dataclasses import replace

import numpy as np
from nflb_escape import marker_busy

COOLDOWN_S = 2.0
REPEAT_M = .18
REPEAT_RAD = math.radians(12)
LOCAL_M = 2.5
VALUE_RATIO = .90


def angle(a, b):
    delta = a - b
    return abs(math.remainder(delta, math.tau)) if math.isfinite(delta) else math.inf


def _finite_patch(patch):
    return all(map(math.isfinite, (*patch.xy, *patch.normal, patch.weight)))


def _finite_pose(pose):
    return (all(map(math.isfinite, (*pose.xy, pose.yaw, pose.weighted_yield)))
            and all(map(_finite_patch, pose.target_patches))
            and math.isfinite(sum(p.weight for p in pose.target_patches)))


def turn_seconds(robot, yaw, pose, rate):
    """Two wrapped turns along the chord. At a coincident point only align."""
    if rate <= 0 or not all(map(math.isfinite, (*robot, yaw, rate, *pose.xy, pose.yaw))):
        return math.inf, math.inf
    dx, dy = pose.xy[0] - robot[0], pose.xy[1] - robot[1]
    bearing = math.atan2(dy, dx) if math.hypot(dx, dy) > .05 else yaw
    return angle(yaw, bearing) / rate, angle(bearing, pose.yaw) / rate


def _faces(pose):
    return frozenset((p.face_bin, tuple(sorted(p.cell_keys))) for p in pose.target_patches)


def _recent(node, now):
    for entry in getattr(node, "_nflb_skips", ()):
        stamp, xy, yaw, _ = entry
        if all(map(math.isfinite, (stamp, *xy, yaw))) and 0 <= now - stamp < COOLDOWN_S:
            yield entry


def remember_skip(node, pose):
    """Called only after the existing tiny-hop rule actually removed a stop."""
    now = node.now()
    if not math.isfinite(now) or not _finite_pose(pose):
        return
    recent = list(_recent(node, now))
    recent.append((now, tuple(pose.xy), pose.yaw, _faces(pose)))
    node._nflb_skips = recent[-6:]


def repeated(node, pose, now):
    if pose.is_verify or not pose.target_patches or not _finite_pose(pose):
        return False
    return any(math.dist(pose.xy, xy) <= REPEAT_M
               and angle(pose.yaw, yaw) <= REPEAT_RAD and _faces(pose) == faces
               for _, xy, yaw, faces in _recent(node, now))


def make_guard(node, robot, now, yaw):
    turn = bool(getattr(node, "nflb_turn_cost_and_skip_guard", False))
    if turn:
        node._nflb_keep_tiny = None
    if marker_busy(node) or not all(map(math.isfinite, (*robot[:2], now))):
        return None
    if turn:
        try:
            yaw = float(yaw)
            rate = float(node.max_w)
            turn = math.isfinite(yaw) and math.isfinite(rate) and rate > 0
        except (AttributeError, TypeError, ValueError):
            turn = False
    bias = bool(getattr(node, "nflb_unseen_face_yaw_bias", False))
    if not turn and not bias:
        return None
    return YawGuard(node, tuple(robot[:2]), now, yaw if turn else None, rate if turn else None, bias)


class YawGuard:
    """One call only. The node holds just a bounded history of successful skips."""

    # F1r and K3 use the same current-graph cost callback before and after this guard.
    valid_pose = staticmethod(_finite_pose)

    def __init__(self, node, robot, now, yaw, rate, bias):
        self.node, self.robot, self.now = node, robot, now
        self.yaw, self.rate, self.bias = yaw, rate, bias
        self.turn = yaw is not None

    def _visible(self, xy, heading, patches):
        if not patches:
            return np.empty(0, dtype=bool)
        return self.planner._observe_model_mask(
            xy, heading, np.array([p.xy for p in patches]), np.array([p.normal for p in patches]),
            self.scene, self.res, self.origin, **self.camera)

    def _opens_face(self, pose):
        # Preserve a lateral move which opens a previously unreadable view.
        # Compare both places looking directly at each assigned face, so turning
        # in place is not mistaken for a new line of sight.
        for p in pose.target_patches:
            if self.planner.is_patch_seen(p):
                continue

            def visible(xy, patch=p):
                heading = math.atan2(patch.xy[1] - xy[1], patch.xy[0] - xy[0])
                return self._visible(xy, heading, [patch])[0]

            if visible(pose.xy) and not visible(self.robot):
                return True
        return False

    def _bias_order(self, candidates):
        """Shortlist only strict gains. C3 still verifies every assigned patch."""
        candidates = [(key, y) for key, y in candidates if all(map(math.isfinite, (*key, y)))]
        if not candidates:
            return []
        base = self.base
        xy = base.xy
        trial = min(candidates, key=lambda c: angle(c[1], base.yaw))
        if angle(trial[1], base.yaw) > 1e-5:
            return []
        nearby = [p for p in self.nearby if .85 <= math.dist(xy, p.xy) <= LOCAL_M]
        if not nearby:
            return []
        weights = np.array([p.weight for p in nearby])
        old = self._visible(xy, base.yaw, nearby)
        choices = []
        # At most one candidate per 2 degrees, <= 0.10 rad extra combined turn.
        tested = set()
        for key, heading in candidates:
            if not math.isfinite(heading - base.yaw):
                continue
            delta = math.remainder(heading - base.yaw, math.tau)
            bucket = round(math.degrees(delta) / 2)
            if bucket in tested or abs(delta) > math.radians(16) or key[0] > trial[0][0] + .10:
                continue
            tested.add(bucket)
            visible = self._visible(xy, heading, nearby)
            if np.any(old & ~visible):
                continue
            gain = float(weights[visible & ~old].sum())
            if math.isfinite(gain) and gain > 0:
                choices.append(((-gain, key[0], abs(delta)), (key, heading)))
        return [entry for _, entry in sorted(choices)]

    def _heading(self, pose, next_xy, *, bias=False):
        if pose.is_verify:
            return pose
        if not bias and not (self.planner.yaw_departure_opt_enabled and self.planner.heading_set_cover_enabled):
            return pose
        if next_xy is not None and not all(map(math.isfinite, next_xy)):
            next_xy = None
        self.base = pose
        yaw = self.planner.optimize_stop_yaw(
            pose, approach_from_xy=self.robot, next_xy=next_xy, half_fov_rad=self.half_fov,
            grid=self.grid, resolution=self.res, origin=self.origin, **self.camera,
            yaw_bias=self._bias_order if bias else None)
        if not math.isfinite(yaw):
            return None
        return replace(pose, yaw=yaw) if angle(yaw, pose.yaw) > 1e-6 else pose

    def _value(self, pose):
        weights = {(p.face_bin, tuple(sorted(p.cell_keys))): p.weight for p in pose.target_patches
                   if p.tier == pose.tier and not self.planner.is_patch_seen(p)}
        return sum(weights.values())

    def _price(self, pose, head, cost, valid, cap):
        seconds, ok = cost(pose)
        if not ok or not math.isfinite(seconds) or seconds > cap or not valid(pose):
            return None
        pose = self._heading(pose, head.xy)
        if pose is None:
            return None
        turn = sum(turn_seconds(self.robot, self.yaw, pose, self.rate))
        eta = seconds + turn
        if not math.isfinite(turn) or not math.isfinite(eta) or eta > cap or repeated(self.node, pose, self.now):
            return None
        return pose, turn, eta

    def _higher_available(self, head, proposed, cost, valid, rank, cap, heartbeat):
        """Veto a downgrade, without reordering distant stops or scoring verification as exploration."""
        limit = getattr(self.node, "nflb_tiny_hop_skip_m", 0.)
        for i, pose in enumerate(self.planner.tour[1:], 1):
            if i % 16 == 0 and heartbeat is not None:
                heartbeat()
            if rank(pose) <= rank(proposed) or not _finite_pose(pose) or self.planner._is_pose_done(pose):
                continue
            if not pose.is_verify:
                if pose.patch_count <= 1 and math.dist(self.robot, pose.xy) < limit:
                    continue
                weight = self._value(pose)
                if not math.isfinite(weight) or weight <= 0:
                    continue
            if self._price(pose, head, cost, valid, cap) is not None:
                return True
        return False

    def _choose(self, head, cost, valid, rank, cap, heartbeat):
        planner = self.planner
        base, finite = cost(head)
        if not finite or not math.isfinite(base):
            return None
        head_turn = sum(turn_seconds(self.robot, self.yaw, head, self.rate))
        eta = base + head_turn
        value = self._value(head)
        if not all(map(math.isfinite, (head_turn, eta, value))):
            return None
        best = (0, head, eta)
        if head.is_verify or len(planner.tour) < 2 or math.dist(self.robot, head.xy) > LOCAL_M:
            return best
        recent = any(math.dist(head.xy, xy) <= REPEAT_M for _, xy, _, _ in _recent(self.node, self.now))
        duplicate = repeated(self.node, head, self.now)
        if (recent and not duplicate) or self._opens_face(head):
            self.keep = True
            return best
        if value <= 0:
            return best
        # A duplicate is already eligible for the tiny-hop rule. It may yield
        # to a different tier only when no non-tiny peer can be dispatched.
        score = value / max(eta, 1e-6)
        if not math.isfinite(score):
            return None
        best_key = None if duplicate else (rank(head), score)
        limit = getattr(self.node, "nflb_tiny_hop_skip_m", 0.)
        for i, other in enumerate(planner.tour[1:], 1):
            if i % 16 == 0 and heartbeat is not None:
                heartbeat()
            if other.is_verify or not _finite_pose(other):
                continue
            distance = math.dist(self.robot, other.xy)
            if (distance > LOCAL_M or (other.patch_count <= 1 and distance < limit)
                    or math.dist(other.xy, head.xy) <= REPEAT_M or planner._is_pose_done(other)):
                continue
            weight = self._value(other)
            if not math.isfinite(weight) or weight <= 0:
                continue
            if not duplicate and (rank(other) != rank(head) or min(value, weight) < VALUE_RATIO * max(value, weight)):
                continue
            priced = self._price(other, head, cost, valid, cap)
            if priced is None:
                continue
            other, turn, seconds = priced
            if not duplicate and turn >= head_turn:
                continue
            key = rank(other), weight / max(seconds, 1e-6)
            if math.isfinite(key[1]) and (best_key is None or key > best_key):
                best_key, best = key, (i, other, seconds)
        if (duplicate and best[0] and best[1].tier != 1
                and self._higher_available(head, best[1], cost, valid, rank, cap, heartbeat)):
            # Keep O1/F1r order and let the caller's existing tiny-hop rule run.
            return None
        self.keep = duplicate and best[0] == 0
        return best

    def select(self, planner, head, cost, valid, rank, take, budget, remaining, grid, res, origin, scene,
               z_min, raw_key, half_fov, camera_k, width, height, heartbeat, *, can_switch):
        if not planner.tour or planner.tour[0] is not head or not _finite_pose(head) or marker_busy(self.node):
            return head
        self.planner, self.grid, self.res, self.origin = planner, grid, res, origin
        self.scene = scene if scene is not None else grid
        self.half_fov = half_fov
        self.camera = {"raised_z_min": z_min, "camera_k": camera_k, "width_px": width, "height_px": height}
        cap = math.inf if budget is None else budget
        if planner.last_call_enabled and planner.last_f1_events and remaining is not None:
            cap = min(cap, remaining - planner.last_call_margin_s)
        self.keep = False
        index, choice, eta = 0, head, None
        if self.turn and can_switch and not planner.last_best_effort:
            picked = self._choose(head, cost, valid, rank, cap, heartbeat)
            if picked is None:
                return head
            index, choice, eta = picked
        if self.bias and not choice.is_verify and not planner.last_best_effort:
            patches = planner.extract_unseen_patches(grid, res, origin, robot_xy=self.robot, map_key=raw_key,
                                                     scene_grid=scene, raised_z_min=z_min)
            self.nearby = [p for p in patches if p.tier == 1 and p.kind == "compact"
                           and not p.is_unknown_edge and _finite_patch(p)]
            if self.nearby:
                nxt = head.xy if index else planner.next_tour_xy(exclude_pose=head)
                adjusted = self._heading(choice, nxt, bias=True)
                if adjusted is not None and adjusted is not choice:
                    extra = 0. if eta is None else (
                        sum(turn_seconds(self.robot, self.yaw, adjusted, self.rate))
                        - sum(turn_seconds(self.robot, self.yaw, choice, self.rate)))
                    if eta is None or (math.isfinite(eta + extra) and eta + extra <= cap):
                        choice, eta = adjusted, None if eta is None else eta + extra
        if (choice is head and eta is None) or marker_busy(self.node) or (index and not valid(choice)):
            return head
        if index:
            planner.tour[index] = choice
            if budget is None:
                planner.tour.insert(0, planner.tour.pop(index))
                planner.last_head_cost_s = eta
            else:
                choice = take(index, eta)
            planner.active_tier = choice.tier
        else:
            planner.tour[0] = choice
            if eta is not None and budget is not None and eta <= cap and not choice.is_verify and len(planner.tour) > 1:
                choice = take(0, eta)
            elif eta is not None:
                planner.last_head_cost_s = eta
            if self.keep:
                self.node._nflb_keep_tiny = choice
        planner.last_prefix_len = sum(not p.is_tail for p in planner.tour)
        planner.last_tail_len = len(planner.tour) - planner.last_prefix_len
        return choice
