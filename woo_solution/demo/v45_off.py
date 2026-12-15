"""Test-only AST projection of the integrated demo additions, independent of ROS imports."""
import ast
from typing import ClassVar

FLEX_FLAGS = ("flex_idle_coverage", "flex_hop_bounds")
S3 = "71fcc77e857c6e8acaab0e14e98615ae8fca3c78"


class NflbYawOff(ast.NodeTransformer):
    """Only the opt-in T44 additions relative to c422ebc8."""

    flags = ("nflb_turn_cost_and_skip_guard", "nflb_unseen_face_yaw_bias")
    pose_checks: ClassVar[set[str]] = {
        ast.dump(ast.parse(source).body[0]) for source in (
            "if yaw_guard is not None and not yaw_guard.valid_pose(pose_chk): return False",
            "if yaw_guard is not None and not yaw_guard.valid_pose(pose_c): return float('inf'), False",
        )
    }

    def visit_While(self, node):
        test = node.test
        if (isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) and len(test.values) == 4
                and ast.unparse(test.values[-1]) == "self._nflb_skip_tiny_hop(nflb_pose, robot)"):
            assert ast.unparse(test.values[2]) == (
                "not (getattr(self, 'nflb_turn_cost_and_skip_guard', False) and "
                "getattr(self, '_nflb_keep_tiny', None) is nflb_pose)")
            test.values.pop(2)
        return self.generic_visit(node)

    def visit_Assign(self, node):
        for flag in self.flags:
            if ast.unparse(node.targets[0]) == f"self.{flag}":
                assert len(node.targets) == 1 and ast.unparse(node.value) == f"self.declare_parameter('{flag}', False).value"
                return None
        return self.generic_visit(node)

    def visit_If(self, node):
        turn, bias = (f"getattr(self, '{flag}', False)" for flag in self.flags)
        if len(node.body) == 1 and isinstance(node.body[0], ast.Return) and ast.dump(node) in self.pose_checks:
            return None
        if ast.unparse(node.test) in (turn, f"{turn} or {bias}", "yaw_guard is not None and selected_pose is not None",
                                    "yaw_bias is not None"):
            assert not node.orelse
            return None
        return self.generic_visit(node)

    def visit_FunctionDef(self, node):
        arg = {"next_pose": "yaw_guard", "optimize_stop_yaw": "yaw_bias"}.get(node.name)
        if arg and node.args.kwonlyargs and node.args.kwonlyargs[-1].arg == arg:
            assert ast.literal_eval(node.args.kw_defaults[-1]) is None
            node.args.kwonlyargs.pop()
            node.args.kw_defaults.pop()
        return self.generic_visit(node)


class PolicyOff(ast.NodeTransformer):
    """Fold only the two opt-in T42 flags, preserving the complete T26 guard."""

    def visit_FunctionDef(self, node):
        if node.name == "_close_gate_fallback":
            # Inline the actual extracted statements. The parent AST comparison
            # still checks every operator, threshold and the precedence of failure.
            assert [ast.unparse(d) for d in node.decorator_list] == ["staticmethod"]
            assert ast.unparse(node.args) == "tr, cur_gen, now, ready_at, fallback_s"
            assert node.returns is None and ast.get_docstring(node)
            assert ast.unparse(node.body[-1]) == "return reason_fb"
            self.fallback_body = node.body[1:-1]
            return None
        return self.generic_visit(node)

    def visit_Assign(self, node):
        if isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == "self._close_gate_fallback":
            assert ast.unparse(node) == "reason_fb = self._close_gate_fallback(tr, cur_gen, now, ready_at, fallback_s)"
            return self.fallback_body
        for flag in ("timeout_promote_skip_on_abort", "run_meta_diagnostics_enabled"):
            if ast.unparse(node.targets[0]) == f"self.{flag}":
                assert len(node.targets) == 1
                assert ast.unparse(node.value) == f"self.declare_parameter('{flag}', False).value"
                return None
        return self.generic_visit(node)

    def visit_If(self, node):
        test = node.test
        conjunction = isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And)
        if ast.unparse(test.values[0] if conjunction else test) == (
                "getattr(self, 'run_meta_diagnostics_enabled', False) is True"):
            if node.orelse:
                # Compare the entire original OFF path, including its one-shot
                # guard, stop sequence and finished event, against each baseline.
                assert not conjunction and [ast.unparse(s) for s in node.body] == [
                    "from autopilot_package import run_policy",
                    "if getattr(self, '_submission_done', False) or getattr(self, '_terminal_stopping', False):\n    return",
                    "reason = run_policy.begin_submission(self, reason)"]
                assert [ast.unparse(s) for s in node.orelse] == [
                    "if self.finished:\n    return", "self.finished = True", "self.cancel()",
                    "self.stop.publish(Bool(data=True))", "self.velocity.publish(Twist())",
                    "self.event('finished', reason=reason)"]
                return node.orelse
            return None
        if conjunction and ast.unparse(test.values[-1]) == (
                "not (getattr(self, 'timeout_promote_skip_on_abort', False) is True and reason == 'aborted')"):
            assert len(test.values) == 5
            test.values.pop()
        return self.generic_visit(node)


class V46Off(PolicyOff):
    """Restore c422ebc8. Only remove exact declarations and their opt-in paths."""

    flags = (
        "timeout_promote_skip_on_abort", "run_meta_diagnostics_enabled", "tier1_hop_summary_log",
        "arrival_marker_relook_once", "relook_reapproach_once", "nflb_turn_cost_and_skip_guard",
        "far_bearing_passive_bias", "unexplored_region_unblock_retry_once",
    )

    def visit_Module(self, node):
        # T44 adds a trailing keyword after the existing K3 callback argument.
        return self.generic_visit(NflbYawOff().visit(node))

    def visit_Assign(self, node):
        for flag in ("tier1_hop_summary_log", "arrival_marker_relook_once", "relook_reapproach_once",
                     "far_bearing_passive_bias", "unexplored_region_unblock_retry_once"):
            if ast.unparse(node.targets[0]) == f"self.{flag}":
                assert len(node.targets) == 1
                assert ast.unparse(node.value) == f"bool(self.declare_parameter('{flag}', False).value)"
                return None
        return super().visit_Assign(node)

    def visit_FunctionDef(self, node):
        if node.name == "safe_hops" and node.args.kwonlyargs:
            assert [a.arg for a in node.args.kwonlyargs] == ["summary"]
            assert ast.literal_eval(node.args.kw_defaults[0]) is None
            node.args.kwonlyargs.clear()
            node.args.kw_defaults.clear()
            self._in_hops = True
            node = self.generic_visit(node)
            self._in_hops = False
            return node
        return super().visit_FunctionDef(node)

    def visit_If(self, node):
        test = node.test
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or) and ast.unparse(test.values[-1]) == (
                "getattr(self, '_region_guard', None)"):
            assert ast.unparse(test.values[0]) == "self._prefilter_active()"
            assert len(test.values) in (4, 6)
            test.values.pop()
        first = test.values[0] if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) else test
        guard = ast.unparse(first)
        if guard == "getattr(self, 'tier1_hop_summary_log', False)":
            if node.orelse:
                assert len(node.orelse) == 1
                assert ast.unparse(node.orelse[0]) == "one = tiers.safe_hops(self, robot, one, key=lambda u: u[1])"
            return node.orelse
        if getattr(self, "_in_hops", False) and guard == "summary is not None":
            return node.orelse
        if guard == "self.arrival_marker_relook_once or self.relook_reapproach_once":
            assert not node.orelse and [ast.unparse(s) for s in node.body] == [
                "from arrival_relook import ArrivalRelook", "self._arrival_relook = ArrivalRelook()"]
            return None
        if guard in ("getattr(self, '_arrival_relook', None)", "self.far_bearing_passive_bias",
                     "self.unexplored_region_unblock_retry_once", "getattr(self, '_far_bearings', None)",
                     "getattr(self, '_region_guard', None)"):
            assert not node.orelse
            return None
        return super().visit_If(node)


class V45Off(V46Off):
    """Preserve T13/T22 for their own projections. Only fold known disabled paths."""

    declarations: ClassVar[dict] = {
        "self.flex_idle_coverage": "bool(self.declare_parameter('flex_idle_coverage', False).value)",
        "self.flex_hop_bounds": "bool(self.declare_parameter('flex_hop_bounds', False).value)",
        "self.nflb_local_streak_k": "int(self.declare_parameter('nflb_local_streak_k', 0).value)",
        "escape_streak": "self.declare_parameter('nflb_local_escape_streak', 0).value",
        "exposure_sync": "bool_param('motion_exposure_sync', pop=True)",
        "wiener_gray": "bool_param('motion_wiener_gray', pop=True)",
    }

    def visit_Assign(self, node):
        expected = self.declarations.get(ast.unparse(node.targets[0]))
        if expected is not None:
            assert len(node.targets) == 1 and ast.unparse(node.value) == expected
            return None
        return super().visit_Assign(node)

    def visit_If(self, node):
        test = ast.unparse(node.test)
        if test == "os.environ.get('TB4_CPP_VIS') == '1'":
            assert not node.orelse and [ast.unparse(s) for s in node.body] == [
                "import cpp_visibility", "cpp_visibility.install()"]
            return None
        if test == "os.environ.get('TB4_ROT080_KEEP_C_ACCEL') == '1'":
            assert not node.orelse and [ast.unparse(s) for s in node.body] == ["w_acc = min(w_acc, 1.8)"]
            return None
        if test in ("escape_streak", "self.nflb_local_streak_k", "exposure_sync or wiener_gray"):
            assert not node.orelse
            return None
        guard = node.test
        if isinstance(guard, ast.BoolOp) and isinstance(guard.op, ast.And):
            guard = guard.values[0]
        first = ast.unparse(guard)
        if first == "getattr(self, 'flex_idle_coverage', False)":
            assert len(node.orelse) == 1 and ast.unparse(node.orelse[0]) == "out = _post_filter_goals(out)"
            return node.orelse
        if first in ("getattr(node, 'flex_hop_bounds', False)", "streak_hook is not None"):
            assert not node.orelse
            return None
        if first == "getattr(self, '_k3', None)":
            if node.orelse:
                assert len(node.orelse) == 1
                fallback = node.orelse[0]
                if isinstance(fallback, ast.If):
                    assert ast.unparse(fallback.test) == "nav_kw"
                else:
                    assert ast.unparse(fallback) == "fut = send_before(goal, *args, **kwargs)"
            return node.orelse
        return super().visit_If(node)

    def visit_FunctionDef(self, node):
        if node.name == "_idle_coverage_retry":
            assert not node.decorator_list
            return None
        if node.name == "next_pose":
            assert node.args.kwonlyargs[-1].arg == "streak_hook"
            assert ast.literal_eval(node.args.kw_defaults[-1]) is None
            node.args.kwonlyargs.pop()
            node.args.kw_defaults.pop()
        return super().visit_FunctionDef(node)
