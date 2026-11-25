"""One persistent MPS encoder. Read one base64 image clip per JSON line."""
import argparse
import base64
import json
import os
import sys
import time

import cv2
import numpy as np

if __package__:
    from .deployment_probe.probe import HERE, SpatialProbe
else:
    from deployment_probe.probe import HERE, SpatialProbe


def infer(probe, request):
    clip = request["clip"]
    if not isinstance(clip, list) or len(clip) != 8:
        raise ValueError("Eight compressed frames required")
    frames = []
    for payload in clip:
        data = base64.b64decode(payload, validate=True)
        if not 0 < len(data) <= 8 * 1024 * 1024:
            raise ValueError("Invalid compressed image size")
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Invalid compressed image")
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    started = time.monotonic()
    region = probe(np.stack(frames))
    action = "inspect_region" if region["pass"] else "skip"
    return {"proposal": {"action": action, "region": region},
            "inference_s": time.monotonic() - started}


def smoke(probe):
    # Lossless transport preserves the exact calibration-export smoke pixels.
    with np.load(HERE / "smoke_rgb.npz", allow_pickle=False) as sample:
        frames = sample["rgb"]
    clip = []
    for rgb in frames:
        ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError("Smoke frame encoding failed")
        clip.append(base64.b64encode(png).decode("ascii"))
    output = infer(probe, {"clip": clip})
    actual = output["proposal"]["region"].copy()
    expected = json.loads((HERE / "smoke.json").read_text())
    score, reference = actual.pop("score"), expected.pop("score")
    if actual != expected or abs(score - reference) > 0.001:
        raise ValueError(f"Smoke mismatch: {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="check the frozen RGB clip and exit")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                      PYTORCH_ENABLE_MPS_FALLBACK="0")
    probe = SpatialProbe()
    # Pay the first Metal kernel compilation cost before a timed mission request.
    checked = smoke(probe)
    if args.smoke:
        print(json.dumps(checked, allow_nan=False))
        return
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        try:
            output = infer(probe, json.loads(line))
        except (ValueError, KeyError, TypeError, OSError, RuntimeError, cv2.error) as exc:
            output = {"error": str(exc)}
        print(json.dumps(output, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
