"""Prospective V-JEPA 2 RGB-only spatial probe for macOS. See README.md for the input contract."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent

def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def checked_frames(frames):
    array = np.asarray(frames)
    if array.ndim != 4 or array.shape[0] != 8 or array.shape[-1] != 3 or array.dtype != np.uint8:
        raise ValueError('Supply exactly eight same-size RGB uint8 frames in [8,H,W,3] order.')
    if min(array.shape[1:3]) < 1:
        raise ValueError('Empty RGB frame.')
    return array

def load_images(paths):
    frames = []
    for path in paths:
        bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if bgr is None or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(f'Expected an 8-bit color image at {path}')
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return checked_frames(frames)

def preprocess(frames):
    padded = np.full((8, 256, 256, 3), 128, np.uint8)
    for index, rgb in enumerate(frames):
        padded[index, 56:200] = cv2.resize(rgb, (256, 144), interpolation=cv2.INTER_AREA)
    return padded

def locate(grid, direction, threshold, height, width):
    if grid.shape != (16, 16, 1024) or not np.isfinite(grid).all():
        raise ValueError('Unexpected encoder token grid.')
    valid = grid[3:13].astype(np.float64)
    valid /= np.maximum(np.linalg.norm(valid, axis=-1, keepdims=True), 1e-12)
    scores = np.einsum('yxd,d->yx', valid, direction, optimize=False)
    row, col = np.unravel_index(np.argmax(scores), scores.shape)
    score = float(scores[row, col])
    row, col = int(row) + 3, int(col)
    left, right = col * 16 / 256, (col + 1) * 16 / 256
    top = (max(row * 16, 56) - 56) / 144
    bottom = (min((row + 1) * 16, 200) - 56) / 144
    u, v = (left + right) / 2, (top + bottom) / 2
    return {'pass': score >= threshold, 'score': score, 'threshold': threshold,
            'frame_index': 7, 'image_wh': [width, height], 'tile_xy': [col, row],
            'point_xy': [u * width, v * height], 'point_normalized_xy': [u, v],
            'tile_bbox_xyxy': [left * width, top * height, right * width, bottom * height],
            'reference_aspect_match': width * 9 == height * 16}

class SpatialProbe:
    """Load and verify artifacts once. Each call uses only the supplied eight RGB frames."""
    def __init__(self):
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
            raise RuntimeError('Run the probe with PYTORCH_ENABLE_MPS_FALLBACK=0.')
        import torch
        from huggingface_hub.constants import HF_HUB_CACHE
        from transformers import VJEPA2Model

        calibration = HERE / 'calibration.json'
        if sha256(calibration) != '446ede5c17bd771bebb3f2db65e9493b618705969b08b0c1ec9c3f69c234d455':
            raise ValueError('Calibration SHA-256 mismatch.')
        meta = json.loads(calibration.read_bytes())
        path = HERE / meta['prototype_file']
        if sha256(path) != meta['prototype_sha256']:
            raise ValueError('Prototype SHA-256 mismatch.')
        self.direction = np.load(path, allow_pickle=False)
        if self.direction.shape != (1024,) or not np.isclose(np.linalg.norm(self.direction), 1.):
            raise ValueError('Invalid prototype.')
        self.threshold = float(meta['threshold'])
        folder = 'models--' + meta['model_repository'].replace('/', '--')
        snapshot = Path(HF_HUB_CACHE) / folder / 'snapshots' / meta['revision']
        snapshot = Path(os.environ.get('TB4_JEPA_MODEL_DIR', snapshot)).expanduser()
        for name, spec in meta['model_files'].items():
            if not (snapshot / name).is_file():
                raise FileNotFoundError(f'Missing {snapshot / name}. See README.md for the pinned download.')
            if sha256(snapshot / name) != spec['sha256']:
                raise ValueError(f'Checkpoint SHA-256 mismatch for {name}.')
        if not torch.backends.mps.is_available():
            raise RuntimeError('A PyTorch MPS device is required.')
        self.model = VJEPA2Model.from_pretrained(str(snapshot), local_files_only=True,
            dtype=torch.float16, attn_implementation='sdpa').eval().to('mps')
        self.torch = torch
        self.mean = torch.tensor(meta['model_input']['mean']).reshape(1, 1, 3, 1, 1)
        self.std = torch.tensor(meta['model_input']['std']).reshape(1, 1, 3, 1, 1)

    def __call__(self, frames):
        frames = checked_frames(frames)
        torch = self.torch
        with torch.inference_mode():
            inp = torch.from_numpy(preprocess(frames)).permute(0, 3, 1, 2).unsqueeze(0)
            inp = inp.float().div_(255).sub_(self.mean).div_(self.std).to('mps', torch.float16)
            tokens = self.model.get_vision_features(inp)
            if tokens.shape != (1, 1024, 1024):
                raise ValueError('Expected four temporal tubelets on a 16 by 16 grid.')
            grid = tokens.reshape(4, 16, 16, 1024)[-1].cpu().numpy()
        return locate(grid, self.direction, self.threshold, *frames.shape[1:3])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--frames', nargs=8, type=Path, metavar='IMAGE',
                        help='Eight consecutive image paths, oldest first.')
    source.add_argument('--rgb-npy', type=Path, help='One RGB uint8 [8,H,W,3] array, oldest first.')
    args = parser.parse_args()
    try:
        frames = load_images(args.frames) if args.frames else checked_frames(np.load(args.rgb_npy, allow_pickle=False))
        result = SpatialProbe()(frames)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f'{error}\n')
    print(json.dumps(result, allow_nan=False))

if __name__ == '__main__':
    main()
