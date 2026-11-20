#!/usr/bin/env python3
"""Render sampled traversal and revisit cells over a saved SLAM map."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.transforms import Affine2D


def render(run):
    saved = yaml.safe_load((run/'map.yaml').read_text())
    raster = cv2.imread(str(run/saved['image']), cv2.IMREAD_GRAYSCALE)
    if raster is None:
        raise ValueError(f'Cannot read map image for {run.name}')
    observations = [json.loads(line) for line in (run/'camera_observations.jsonl').read_text().splitlines()]
    res = saved['resolution']
    ox, oy, theta = saved['origin']
    counts = Counter()
    last = None
    line_segments = []
    revisit_segments = []
    spacing = .25
    for frame in observations:
        x, y, yaw = frame['pose']
        dx, dy = frame.get('camera_offset_xy', (0., 0.))
        yaw -= frame.get('camera_yaw_offset', 0.)
        point = (x-math.cos(yaw)*dx+math.sin(yaw)*dy,
                 y-math.sin(yaw)*dx-math.cos(yaw)*dy)
        key = tuple(math.floor(value/spacing) for value in point)
        if last is None or math.dist(last[0], point) > 1.:
            counts[key] = max(1, counts[key])
        elif math.dist(last[0], point) >= .035:
            if key != last[1]:
                counts[key] += 1
            segments = revisit_segments if counts[key] > 1 else line_segments
            segments.append((last[0], point))
        else:
            continue
        last = point, key

    fig, ax = plt.subplots(figsize=(11, 9))
    extent = (0, raster.shape[1]*res, 0, raster.shape[0]*res)
    transform = Affine2D().rotate(theta).translate(ox, oy)
    ax.imshow(np.flipud(raster), cmap='gray', vmin=0, vmax=255, origin='lower',
              extent=extent, transform=transform+ax.transData)
    ax.update_datalim(transform.transform([(extent[0], extent[2]), (extent[1], extent[2]),
                                           (extent[1], extent[3]), (extent[0], extent[3])]))
    revisit_cells = []
    for (col,row),count in counts.items():
        if count > 1:
            x, y = col*spacing,row*spacing
            revisit_cells.append([(x,y),(x+spacing,y),(x+spacing,y+spacing),(x,y+spacing)])
    ax.add_collection(PolyCollection(revisit_cells, facecolor='#ef542e', alpha=.24, edgecolors='none'))
    ax.add_collection(LineCollection(line_segments, colors='#126ccd', linewidths=1.5, label='First traversal'))
    ax.add_collection(LineCollection(revisit_segments, colors='#ce411f', linewidths=2., label='Revisited cell'))
    ax.autoscale_view()
    ax.set_aspect('equal')
    ax.set(xlabel='SLAM map x (m)', ylabel='SLAM map y (m)',
           title=f"{run.name} — sampled travel through {observations[-1]['mission_elapsed_s']:.0f}s")
    ax.legend(loc='best')
    fig.text(.5,.025,'Diagnostic sampled trace. Gaps over 1 m are not connected. Runtime revisit metrics use Nav2 pose samples.',
             ha='center',fontsize=9)
    fig.savefig(run/'revisit_map.png', dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(len(line_segments),len(revisit_segments),len(revisit_cells))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    render(parser.parse_args().run)
