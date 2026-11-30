"""Collect bounded, provenance-linked evidence from successful execution steps."""
import csv, json
from pathlib import Path

def collect_results(execution_dir, records):
    root=Path(execution_dir).resolve(); evidence={}; figures=[]; warnings=[]; seen={}
    for record in reversed(records):
        sid=record['id']; folder=root/sid
        if folder.resolve().parent != root: raise ValueError('Invalid step path')
        log=root/(sid+'.log')
        if log.is_file():
            lines=[x.strip() for x in log.read_text(errors='replace').splitlines() if any(w in x.lower() for w in ('warning','error','overflow','invalid value','divide by zero'))]
            if lines: warnings.append({'step':sid,'messages':list(dict.fromkeys(lines))[:20]})
        if record['status']!='success': continue
        for p in sorted(folder.rglob('*')):
            if not p.is_file() or not p.resolve().is_relative_to(root): continue
            key=p.relative_to(root).as_posix()
            if p.suffix=='.png': figures.append(key); continue
            if p.stat().st_size>500_000: continue
            try:
                if p.suffix=='.json': value=json.loads(p.read_text())
                elif p.name=='training_history.csv':
                    with p.open() as f: value=list(csv.DictReader(f))
                else: continue
                canonical=json.dumps(value,sort_keys=True,allow_nan=False)
            except (ValueError,OSError) as exc:
                warnings.append({'step':sid,'messages':[f'{key}: {exc}']}); continue
            if canonical in seen: evidence[seen[canonical]]['duplicates'].append(key)
            else: seen[canonical]=key; evidence[key]={'data':value,'duplicates':[]}
    return {'evidence':evidence,'figures':figures,'warnings':warnings,'execution_records':records}
