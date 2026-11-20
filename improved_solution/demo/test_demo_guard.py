#!/usr/bin/env python3
"""Unit checks of demo_guard decisions (no robot; run on the laptop with ROS sourced)."""

import time
from types import SimpleNamespace

import rclpy

import demo_guard as g


def stamp_now():
    t = time.time()
    return SimpleNamespace(sec=int(t), nanosec=int((t % 1) * 1e9))


def twist(v, w):
    return SimpleNamespace(twist=SimpleNamespace(linear=SimpleNamespace(x=v), angular=SimpleNamespace(z=w)))


def fresh(guard, front=2.0, radial=1.0, mv=0.0, mw=0.0, rear=2.0, hazard=None, **over):
    now = time.monotonic()
    guard.s.update(stop=False, estop=False, armed_manual=False, battery=0.9, battery_t=now,
                   docked=False, wheels=True, scan=(stamp_now(), now, front, radial),
                   odom=(stamp_now(), now, mv, mw), rear=rear)
    guard.s.update(over)
    guard.cmd = (twist(0.1, 0.0), now)
    guard.recovery = (twist(-0.06, 0.0), now)
    guard.hazard_until, guard.hazard_name = (now + 2.0, hazard) if hazard else (0.0, "")
    return now


def main():
    rclpy.init()
    guard = g.DemoGuard()
    cases = []

    def check(name, expect_block, **kw):
        v, w = kw.pop("v", 0.1), kw.pop("w", 0.0)
        source = kw.pop("source", "nav2")
        now = fresh(guard, **kw)
        why = guard.reason(v, w, now, source)
        ok = bool(why) == expect_block
        cases.append((name, ok, why))

    check("nominal forward", False)
    guard.cfg["require_glass_wall"] = True
    now = fresh(guard)
    cases.append(("glass: missing wall blocks motion", bool(guard.reason(0.1, 0., now)), ""))
    guard.s["glass_wall"] = (False, now)
    cases.append(("glass: inactive wall blocks motion", bool(guard.reason(0.1, 0., now)), ""))
    guard.s["glass_wall"] = (True, now - 1.)
    cases.append(("glass: stale wall blocks motion", bool(guard.reason(0.1, 0., now)), ""))
    guard.s["glass_wall"] = (True, now)
    cases.append(("glass: fresh active wall permits motion", not guard.reason(0.1, 0., now), ""))
    guard.cfg["require_glass_wall"] = False
    check("mission not running", True, stop=True)
    check("estop latched", True, estop=True)
    check("battery low", True, battery=0.1)
    check("docked", True, docked=True)
    check("dock unknown", True, docked=None)
    check("wheels disabled", True, wheels=False)
    check("reverse", True, v=-0.05)
    check("front 0.30 m at 0.15 m/s", True, v=0.15, front=0.30)
    check("front 0.40 m at 0.10 m/s", False, v=0.10, front=0.40)
    check("turn with 0.10 m radial", True, v=0.0, w=0.3, radial=0.10)
    check("measured runaway", True, mv=0.5)
    now = fresh(guard)
    guard.cmd = (guard.cmd[0], now - 1.0)
    cases.append(("stale Nav2 command", bool(guard.reason(0.1, 0.0, now)), guard.reason(0.1, 0.0, now)))
    now = fresh(guard)
    guard.s["scan"] = (guard.s["scan"][0], now - 1.0, 2.0, 1.0)
    cases.append(("stale scan", bool(guard.reason(0.1, 0.0, now)), guard.reason(0.1, 0.0, now)))
    for cap in (0.30, 0.46):
        guard.cfg['max_linear'] = cap
        check(f'{cap}: front too short', True, v=cap, front=.25+.6*cap-.001)
        check(f'{cap}: front clear', False, v=cap, front=.25+.6*cap+.001)
        check(f'{cap}: overspeed', True, mv=cap+.04)
        check(f'{cap}: odom scale tolerance', False, mv=cap*1.01)
        cases.append((f'{cap}: arc cap', g.limit(2*cap, .4, cap, 1.) == (cap, .2), ''))
    guard.cfg['max_linear'] = .30
    # dead-end recovery channel
    check("Nav2 reverse still blocked", True, v=-0.06)
    check("recovery reverse 0.06 m/s allowed", False, v=-0.06, source="recovery")
    check("recovery reverse 0.12 m/s blocked", True, v=-0.12, source="recovery")
    check("recovery reverse, rear 0.25 m -> blocked", True, v=-0.06, source="recovery", rear=0.25)
    check("recovery reverse, rear 0.35 m -> allowed", False, v=-0.06, source="recovery", rear=0.35)
    check("recovery reverse after bump allowed", False, v=-0.06, source="recovery", hazard="bump")
    check("recovery reverse at Create3 backup limit blocked", True, v=-0.06, source="recovery", hazard="backup limit")
    check("recovery reverse on cliff blocked", True, v=-0.06, source="recovery", hazard="cliff")
    check("forward at backup limit allowed", False, v=0.1, hazard="backup limit")
    check("forward after bump blocked", True, v=0.1, hazard="bump")
    check("recovery reverse ignores front 0.1 m", False, v=-0.06, source="recovery", front=0.1)
    now = fresh(guard)
    guard.recovery = (guard.recovery[0], now - 1.0)
    cases.append(("stale recovery command", bool(guard.reason(-0.06, 0.0, now, "recovery")),
                  guard.reason(-0.06, 0.0, now, "recovery")))
    # tick(): recovery wins over Nav2 and drops rotation when radial clearance is short
    sent = []
    guard.out.publish = lambda m: sent.append((m.twist.linear.x, m.twist.angular.z))
    guard.count_publishers = lambda topic: 1
    guard.cfg["require_glass_wall"] = True
    now = fresh(guard)
    guard.s["glass_wall"] = (False, now)
    guard.tick()
    cases.append(("tick: inactive glass blocks recovery too", sent[-1] == (0.0, 0.0), str(sent[-1])))
    guard.cfg["require_glass_wall"] = False
    fresh(guard, radial=0.14, rear=1.0)
    guard.recovery = (twist(-0.06, 0.3), time.monotonic())
    guard.tick()
    cases.append(("tick: recovery source, w dropped at 0.14 m radial",
                  guard.source == "recovery" and sent and abs(sent[-1][0] + 0.06) < 1e-9 and sent[-1][1] == 0.0,
                  f"{guard.source} {sent[-1] if sent else None}"))
    fresh(guard, radial=1.0, rear=1.0)
    guard.recovery = (twist(-0.5, 0.9), time.monotonic())
    guard.tick()
    cases.append(("tick: recovery clamped to -0.08 / 0.3", sent and abs(sent[-1][0] + 0.08) < 1e-9
                  and abs(sent[-1][1] - 0.3) < 1e-9, f"{sent[-1] if sent else None}"))
    fresh(guard)
    guard.recovery = (twist(-0.06, 0.0), time.monotonic() - 1.0)
    guard.tick()
    cases.append(("tick: stale recovery -> Nav2 forward", guard.source == "nav2" and sent[-1][0] > 0,
                  f"{guard.source} {sent[-1]}"))
    v, w = g.limit(0.3, 1.0, 0.15, 0.5)
    cases.append(("limit keeps arc", abs(v - 0.15) < 1e-9 and abs(w - 0.5) < 1e-9, f"{v:.3f},{w:.3f}"))
    for name, ok, why in cases:
        print(("PASS" if ok else "FAIL"), name, "|", why)
    guard.destroy_node()
    rclpy.try_shutdown()
    raise SystemExit(0 if all(ok for _, ok, _ in cases) else 1)


if __name__ == "__main__":
    main()
