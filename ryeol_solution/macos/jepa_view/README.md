# Mac V-JEPA view advisor

The Mac scores an eight-frame camera clip with V-JEPA 2 on Metal. The Ubuntu VM selects the clip and projects a passing image region into a map-frame observation candidate using registered depth, camera calibration and capture-time TF. The E11 mission decides whether to dispatch the candidate.

## Install on the Mac and VM

Use **the same revision of `woo_solution` on both hosts**, including the mission code. The normal Mac and laptop installers put this directory in `~/tb4_demo/macos/jepa_view/` under the respective login accounts. The VM starter sources the environment from that deployment. The guest needs the installed Jazzy workspace, ROS Python message packages, tf2, NumPy and OpenCV. Parallels Tools must support `prlctl exec` in the running guest.

On an Apple silicon Mac with MPS and CPython 3.13, prepare the worker environment once:

```bash
cd "$HOME/tb4_demo/macos/jepa_view"
python3.13 -m venv "$HOME/.venvs/tb4-jepa"
export TB4_JEPA_PYTHON="$HOME/.venvs/tb4-jepa/bin/python"
"$TB4_JEPA_PYTHON" -m pip install -r requirements-mps.txt
"$HOME/.venvs/tb4-jepa/bin/hf" download facebook/vjepa2-vitl-fpc64-256 \
  config.json model.safetensors --revision b3c1679b7c34d3255ef3547f27c7b226aefab26f
```

An existing pinned Hub snapshot works offline. For a standalone copy, point `TB4_JEPA_MODEL_DIR` at the directory containing both model files. The worker validates the frozen calibration, prototype, config and 1.30 GB checkpoint by SHA-256 before loading the encoder. The checkpoint digest starts with `25466aef8572`. The 1,024-dimensional prototype and its cosine threshold of `0.30136229510075263` come from eight development cases. Field precision and navigation outcomes require separate evaluation. [Calibration and full digests](deployment_probe/calibration.json)

## Verify offline

On the Mac, run the worker smoke check with the prepared Python:

```bash
cd "$HOME/tb4_demo/macos/jepa_view"
"$HOME/.venvs/tb4-jepa/bin/python" -B jepa_worker.py --smoke
python3 -B test_mac_bridge.py -v
```

The second command checks the guest-shell argument round trip with a local shell, including paths with spaces, quotes and shell metacharacters.

The smoke sends a lossless copy of the frozen export clip through image decoding and MPS inference. Expected output is `inspect_region`, tile `[12, 8]`, point `[200, 80]` in the 256 × 144 image, and score approximately `0.399896` (tolerance 0.001). The live worker runs this once before reporting ready so the first request uses a warm encoder.

On the VM, exercise request sampling, the actual metric cache and reply correlation without starting ROS nodes:

```bash
source "$HOME/tb4_demo/demo/demo_env.bash"
"$TB4_DEMO_PYTHON" -B "$HOME/tb4_demo/macos/jepa_view/test_vm_bridge.py" -v
```

## Use with a mission

1. In the **VM shell that starts the mission**, run `export TB4_MAC_ADVISOR=1` before the usual mission startup. This enables E11's request and candidate consumer. Use the 720p RGB JPEG, registered depth and RGB CameraInfo configuration with capture-time transforms from the optical frame to `base_link` and `map`.
2. In a **Mac terminal**, start the bridge below against the running VM. Wait for `V-JEPA MPS ready`. The command runs the worker, VM transport and metric advisor. Mission startup and operator controls use the normal field workflow.

```bash
cd "$HOME/tb4_demo/macos/jepa_view"
export TB4_JEPA_PYTHON="$HOME/.venvs/tb4-jepa/bin/python"
python3 -B mac_bridge.py
```

The bridge normally sends a clip only when `/mission/status` is running and E11 publishes `/demo/request_mac_view`. It tries fresh endpoints newest first until it finds a complete clip whose last RGB and depth share the **exact seconds, nanoseconds and optical frame** in the metric cache. The endpoint must be at most 0.5 seconds old. The clip contains eight distinct captures from that source, oldest first, spaced at 3 Hz with at most 160 ms error per sample. The last image and the advice carry the same capture stamp. Requests with missing pairs or incomplete recent history produce no packet.

The Mac returns a scored tile or a skip via standard I/O. The VM publishes timely, matching replies to `/demo/mac_view_advice`. The metric node publishes outcomes on `/demo/mac_view_candidate`. A passing score still needs usable calibration, depth and TF for projection, followed by E11's freshness, motion and path checks for dispatch. Ctrl-C in the Mac terminal closes the transport.

## Configuration

Set these in the Mac bridge shell, using **guest paths** for VM settings.

| Variable or flag | Meaning |
| --- | --- |
| `TB4_JEPA_VM`, `TB4_JEPA_VM_USER` | Parallels VM name (default `ROS 2 Jazzy Desktop 24.04`) and Ubuntu account (default `ros`). |
| `TB4_JEPA_VM_SCRIPT` | Absolute guest path to the starter. Default is `$HOME/tb4_demo/macos/jepa_view/vm_bridge.sh` in the guest account. |
| `TB4_JEPA_PYTHON` | Mac model interpreter. Defaults to the interpreter running `mac_bridge.py`. |
| `HF_HUB_CACHE`, `TB4_JEPA_MODEL_DIR` | Mac Hub cache root or explicit snapshot directory. Use the same cache for download and inference. |
| `TB4_JEPA_ROS_ENV`, `TB4_WS`, `TB4_DEMO_PYTHON` | Guest environment script, colcon workspace and ROS Python. Defaults come from the deployment's `demo/demo_env.bash`. |
| `TB4_DOMAIN`, `TB4_RMW`, `TB4_DISCOVERY_RANGE`, `TB4_STATIC_PEERS`, `TB4_FASTDDS_PROFILE`, `TB4_CYCLONEDDS_URI` | Forwarded to the guest. Match the mission's DDS settings. Wired defaults use the deployment's Fast DDS profile and the robot peer at `192.168.185.3`. |
| `TB4_JEPA_RGB_TOPIC`, `TB4_JEPA_DEPTH_TOPIC`, `TB4_JEPA_INFO_TOPIC` | Defaults are `/oakd/rgb/image_raw/compressed`, `/oakd/stereo/image_raw` and `/oakd/rgb/camera_info`. |
| `--simulation` | VM-local discovery, domain 193 by default. Set `TB4_DOMAIN` to the simulator's domain. Set `TB4_JEPA_USE_SIM_TIME=1` when the mission uses `/clock`. |
| `--always` | Diagnostic periodic sampling independent of mission requests, with the same pairing and freshness checks. |
