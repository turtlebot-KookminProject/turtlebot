#!/usr/bin/env python3
"""Number historical runs by directory birth time; preserve legacy path aliases."""
import argparse, hashlib, json, os, re, subprocess, zipfile
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results'
EX=re.compile(r'ex\d{3,}(?:_r)?')
HEX=re.compile(r'[0-9a-f]{12}')
TEXT={'.md','.json','.yaml','.yml','.csv','.txt','.py','.sh','.html','.svg'}
BINARY={'.png','.mp4','.webm','.pgm','.pdf','.zip','.gif','.data','.posegraph'}
SKIP={'.git','.sim_cache','build','install','log','__pycache__','.rename_backups'}


def birth(path):
    value=int(subprocess.check_output(['stat','-c','%W',str(path)],text=True))
    if value<=0:raise RuntimeError(f'Birth time unavailable: {path}')
    return value


def files():
    for folder,dirs,names in os.walk(ROOT,followlinks=False):
        dirs[:]=[d for d in dirs if d not in SKIP and not (Path(folder)/d).is_symlink()]
        for name in names:
            p=Path(folder)/name
            if not p.is_symlink():yield p


def write_index():
    entries=[]
    for path in sorted(RESULTS.iterdir()):
        if not EX.fullmatch(path.name) or not path.is_dir() or path.is_symlink():continue
        meta=json.loads((path/'experiment.json').read_text())
        mission=json.loads((path/'mission.json').read_text()) if (path/'mission.json').exists() else {}
        entry=dict(meta,state=mission.get('state','WAITING'),reason=mission.get('reason',''),
                   found=mission.get('found'),captured=mission.get('captured'),
                   elapsed_seconds=mission.get('elapsed_seconds'))
        entries.append(entry)
    (RESULTS/'experiment_index.json').write_text(json.dumps(entries,indent=2,ensure_ascii=False)+'\n')
    rows=['# 실험 결과 목록','',
          '생성 시각(한국 시간)이 오래된 순서로 번호를 매겼습니다. 영상 변환 등으로 바뀐 수정 시각은 정렬에 사용하지 않았습니다.',
          '새 실행은 마지막 번호 다음 `exNNN_r` 폴더에 자동 저장됩니다. 내부 `run_id`는 데이터 식별을 위해 유지합니다.',
          '새 실험 후 목록 갱신: 프로젝트 루트에서 `python3 scripts/organize_experiments.py --refresh`.',
          '이전 12자리 이름은 기존 링크·로그 경로 호환용 심볼릭 링크이며 데이터 복사본이 아닙니다. `rollouts`는 실행 보조 로그 묶음입니다.','']
    if entries:
        last=entries[-1]['experiment'];rows += [f'최근 실험: [{last}]({last}/)']
        if (RESULTS/last/'full_drive.mp4').exists():rows += [f'[전체 MP4]({last}/full_drive.mp4) · [4배속 MP4]({last}/full_drive_4x.mp4)']
        rows += ['']
    rows += ['| 실험 | 생성 시각 (KST) | 원래 run ID | 종료 사유 | 발견 | 촬영 |',
             '|---|---|---|---|---:|---:|']
    for e in entries:
        when=datetime.fromisoformat(e['created_at']).astimezone(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M:%S')
        reason=e['reason'] or ('종료 기록 없음' if e['state']=='RUNNING' else e['state'])
        found=e['found'] if e['found'] is not None else '—';captured=e['captured'] if e['captured'] is not None else '—'
        rows.append(f"| [{e['experiment']}]({e['experiment']}/) | {when} | `{e['run_id']}` | {reason} | {found} | {captured} |")
    (RESULTS/'README.md').write_text('\n'.join(rows)+'\n')
    return entries


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true');parser.add_argument('--refresh',action='store_true');args=parser.parse_args()
    if args.refresh:
        print(json.dumps({'indexed':len(write_index())}));return
    runs=[p for p in RESULTS.iterdir() if p.is_dir() and not p.is_symlink() and HEX.fullmatch(p.name)]
    runs.sort(key=lambda p:(birth(p),p.name))
    if not runs:
        print('No unnumbered experiment directories. Use --refresh to update the index.');return
    if any(EX.fullmatch(p.name) for p in RESULTS.iterdir()):raise RuntimeError('Numbered folders already exist; refusing to renumber or overwrite.')
    plan=[{'old':p.name,'new':f'ex{i:03d}','created_at':datetime.fromtimestamp(birth(p),timezone.utc).isoformat()} for i,p in enumerate(runs,1)]
    if not args.apply:
        print(json.dumps(plan,indent=2));return
    binary={str(p.relative_to(RESULTS)):hashlib.sha256(p.read_bytes()).hexdigest() for run in runs for p in run.rglob('*') if p.is_file() and p.suffix in BINARY}
    backup=RESULTS/'.rename_backups';backup.mkdir(exist_ok=True)
    archive=backup/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.zip')
    names={v['old']:v['new'] for v in plan}
    pattern=re.compile(r'(?P<prefix>(?:results/|(?:\.\./)+))(?P<id>'+ '|'.join(names) +r')(?=/|[^A-Za-z0-9_]|$)')
    updated=[]
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('rename_plan.json',json.dumps(plan,indent=2))
        for item in plan:
            old=RESULTS/item['old'];new=RESULTS/item['new'];old.rename(new);old.symlink_to(new.name,target_is_directory=True)
            (new/'experiment.json').write_text(json.dumps({'experiment':new.name,'run_id':item['old'],'renamed_from':item['old'],'created_at':item['created_at']},indent=2)+'\n')
        for path in files():
            if path.suffix not in TEXT:continue
            try:before=path.read_text()
            except (UnicodeError,OSError):continue
            after=pattern.sub(lambda m:m['prefix']+names[m['id']],before)
            if after!=before:
                z.writestr(str(path.relative_to(ROOT)),before);path.write_text(after);updated.append(str(path.relative_to(ROOT)))
    for rel,digest in binary.items():
        first,*rest=Path(rel).parts;new=RESULTS/names[first]/Path(*rest)
        assert new.is_file() and hashlib.sha256(new.read_bytes()).hexdigest()==digest,new
    for item in plan:assert (RESULTS/item['old']).resolve()==(RESULTS/item['new']).resolve()
    entries=write_index()
    report={'experiments':len(plan),'binary_files_verified':len(binary),'updated_text_files':len(updated),
            'latest':entries[-1]['experiment'],'next':f'ex{len(plan)+1:03d}',
            'legacy_aliases_verified':len(plan),'text_backup':str(archive.relative_to(ROOT)),
            'updated_files':updated,'mapping':plan}
    (RESULTS/'organization_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('updated_files','mapping')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
