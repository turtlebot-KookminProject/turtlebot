"""Build chair-free SIL fixtures. --check checks existing files without writing."""
import argparse
import json
from pathlib import Path
from make_placement_worlds import desk_edge, face, SIZE, E, W, N, S

HERE = Path(__file__).resolve().parent
BASE = ['world_demo', 'world_desk_edge_demo'] + ['world_place_p%d_demo' % i for i in range(1, 9)]
# Existing columns all border the room. In c3/c4 only, copy a column as an
# explicit synthetic interior fixture; do not relocate any surveyed geometry.
SETS = [ [('table_1_1', E), ('table_0_2', W), ('table_2_2', W)],
         [('table_1_0', N), ('table_2_2', S), ('table_0_1', N)],
         [('column_interior', '+x'), ('table_2_1', E), ('table_1_2', S)],
         [('floor_box_aisle', '-y'), ('column_interior', '-x'), ('table_2_1', S)] ]

def build():
    for name in BASE:
        w = json.loads((HERE / (name + '.json')).read_text())
        keep = [b for b in w['geometry'] if not b['name'].startswith('chair_')]
        assert len(keep) < len(w['geometry'])
        yield name, dict(w, geometry=keep)
    for i, mounts in enumerate(SETS, 1):
        w = json.loads((HERE / 'world_demo.json').read_text())
        g = [b for b in w['geometry'] if not b['name'].startswith(('chair_', 'target_'))]
        ts = []
        for mid, (obj, side) in zip((7, 42, 103), mounts):
            if obj.startswith('table'):
                t, board = desk_edge(g, mid, obj, side, 0)
                if side in (N, S): t['mount'] = 'desk_long_side'
                g.append(board)
            else:
                col = obj.startswith('column')
                b = (dict(next(b for b in g if b['name']=='column_1'), name=obj, center=[8.65,6.48,1.6]) if col else
                     dict(name=obj, center=[5.55,4.03,.225], size=[.45,.45,.45], collision=True, color=[.55,.45,.35]))
                g.append(b)
                p, yaw = face(g,obj,side,b['center'][1 if side.endswith('x') else 0],.35 if col else .25)
                t = dict(id=mid, position=p, normal_yaw=yaw, size=SIZE, mount='interior_column' if col else 'floor_box', support=obj)
            ts.append(t)
        yield 'world_place_c%d_demo'%i, dict(w, geometry=g, targets=ts, description='Chair-free centre placement c%d; synthetic test layout.'%i)

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--check',action='store_true'); args=parser.parse_args()
    for name, expected in build():
        path=HERE/(name+'_nochair.json'); text=json.dumps(expected,indent=1)+'\n'
        if not args.check and not path.exists():
            with path.open('x') as out: out.write(text)
        actual=json.loads(path.read_text()); assert actual==expected, path
        assert not any(b['name'].startswith('chair_') for b in actual['geometry'])
        assert len({t['id'] for t in actual['targets']})==3
        print('OK',path.name)

if __name__=='__main__': main()
