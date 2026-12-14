"""Test-only AST projection of the v45 demo additions, independent of ROS imports."""
import ast
from typing import ClassVar

FLEX_FLAGS = ("flex_idle_coverage", "flex_hop_bounds")
S3 = "71fcc77e857c6e8acaab0e14e98615ae8fca3c78"


class V45Off(ast.NodeTransformer):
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
        return self.generic_visit(node)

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
        return self.generic_visit(node)

    def visit_FunctionDef(self, node):
        if node.name == "_idle_coverage_retry":
            assert not node.decorator_list
            return None
        if node.name == "next_pose":
            assert node.args.kwonlyargs[-1].arg == "streak_hook"
            assert ast.literal_eval(node.args.kw_defaults[-1]) is None
            node.args.kwonlyargs.pop()
            node.args.kw_defaults.pop()
        return self.generic_visit(node)
