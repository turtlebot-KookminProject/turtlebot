"""Connect an advisory node to the existing woo_solution mission status stream."""

import json
import math

from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

NS = 1_000_000_000


def bind_mission_status(advisor):
    qos = QoSProfile(
        depth=1,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        reliability=ReliabilityPolicy.RELIABLE,
    )

    def update(msg, info):
        try:
            status = json.loads(msg.data)
            now = advisor.now()
            sent = (
                info["source_timestamp"]
                if isinstance(info, dict)
                else info.source_timestamp
            )
            # This fallback requires comparable DDS and mission clock epochs.
            if not 0 <= now - sent <= 3 * NS or not isinstance(status, dict):
                return
            if status.get("state") == "finished" and advisor.start is not None:
                advisor.halted = True
                advisor.branch = advisor.feedback = None
                if advisor.active:
                    advisor.path_msg(advisor.active, [])
                    advisor.active = None
                return
            if (
                advisor.start is not None
                or status.get("state") != "running"
                or status.get("frame") != "map"
            ):
                return
            elapsed = float(status["elapsed_sec"])
            limit = float(status["time_limit_sec"])
            if limit != 600 or not math.isfinite(elapsed) or not 0 <= elapsed < limit:
                return
            # The solver samples elapsed time before encoding and publishing its status.
            # Reserve two seconds so startup rounding/ordinary publication delay cannot extend a visit.
            advisor.start = sent - round((elapsed + 2) * NS)
        except (KeyError, ValueError, TypeError, OverflowError):
            return

    return advisor.create_subscription(String, "/mission/status", update, qos)
