"""Generate deterministic mixed-size no-chair worlds; never replace existing files."""
import argparse, copy, json, math, random
from pathlib import Path
ROOT = Path(__file__).resolve().parent
SIZES = (.05, .065, .10, .15, .19, .25)

def make(source, name, draw):
    world = copy.deepcopy(source)
    rng = random.Random(name + ':rs' + str(draw))
    targets = world['targets']
    sizes = [rng.choice(SIZES) for _ in targets]
    if draw < 3 and min(sizes) > .065:
        sizes[rng.randrange(len(sizes))] = rng.choice(SIZES[:2])
    geom = {g['name']:g for g in world['geometry']}
    for t,s in zip(targets,sizes):
        t['size'] = s
        if s <= .065:
            t.update(style='phone', screen_margin=(.15,.05,.10)[draw-1],
                     phone_body=dict(bezel_m=.006, color='black', glossy=True, vertical_margin=.35))
        b = geom.get('target_%s_board' % t['id'])
        if t.get('desk'):
            axis = int(abs(math.sin(t['normal_yaw'])) > .5)
            # Also accommodate the current paper-only renderer until B lands.
            width, height = 1.5*s, 1.5*s
            if 'phone_body' in t:
                width = max(width,s*(1+2*t['screen_margin'])+.012)
                height = max(height,1.70*s+.012)
            b['size'][1-axis] = round(width+.015,6)
            b['size'][2] = round(height+.01,6)
            b['center'][2] = t['position'][2]-.005
    return world

def validate(src,w,expected,draw):
    assert len(w['targets'])==len({t['id'] for t in w['targets']})==3
    assert w==expected, 'differs from seeded source transformation'
    assert draw==3 or any(t['size']<=.065 for t in w['targets'])
    geom={g['name']:g for g in w['geometry']}
    for t in w['targets']:
        x,y,z=t['position']; axis=int(abs(math.sin(t['normal_yaw']))>.5); tang=1-axis
        for g in geom.values():
            if g['name'].endswith('_top'):
                assert not all(abs(a-b)<=c/2 for a,b,c in zip([x,y],g['center'],g['size'])), 'on desktop'
        b=geom.get('target_%s_board'%t['id'])
        if b:
            s=t['size']; width=height=1.5*s
            if t.get('style')=='phone':
                width=max(width,s*(1+2*t['screen_margin'])+.012); height=max(height,1.7*s+.012)
            for i,span in [(tang,width),(2,height)]:
                assert abs(t['position'][i]-b['center'][i])+span/2<=b['size'][i]/2+1e-6

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--check',action='store_true'); args=ap.parse_args()
    sources=sorted(ROOT.glob('world_*_nochair.json')); assert len(sources)==14
    n=0
    for p in sources:
        src=json.loads(p.read_text())
        for draw in (1,2,3):
            w=make(src,p.stem,draw); out=p.with_name(p.stem+'_rs%d.json'%draw)
            if not args.check and not out.exists():
                validate(src,w,w,draw)
                with out.open('x') as f: json.dump(w,f,indent=2); f.write('\n')
            validate(src,json.loads(out.read_text()),w,draw); n+=1
    print('PASS',n,'worlds')
if __name__=='__main__': main()
