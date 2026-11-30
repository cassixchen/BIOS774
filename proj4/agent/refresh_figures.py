"""Refresh existing embedding figures from saved coordinates, without fitting models."""
import argparse, json, re, shutil
from pathlib import Path
import pandas as pd
from analysis.common.data_utils import plot_embedding


def refresh(root):
    root=Path(root); steps=root/'steps'
    plan=json.loads((root/'proposed_plan.json').read_text())
    audit=json.loads((root/'artifact_audit.json').read_text())
    names=audit.get('modality_names',{})
    by_id={s['id']:s for s in plan['steps']}
    manifest=root/'visualizations.json'; figures=json.loads(manifest.read_text())
    replacements={}
    for s in plan['steps']:
        method=s['tool']
        if method not in ('pca','umap'): continue
        source=steps/s['inputs'][0]; dest=steps/s['id']
        schema=json.loads((source/'schema.json').read_text())
        view=schema.get('view',s['inputs'][0]); display=names.get(view,view)
        if view=='integrated': display='–'.join(names.get(k,k) for k in ('mod1','mod2'))+' Integration'
        slug=re.sub(r'[^a-z0-9]+','_',display.lower()).strip('_')
        for split,partition in [('train','Training'),('eval','Evaluation')]:
            coords=dest/f'{method}_{split}.csv'
            if not coords.exists(): continue
            data=pd.read_csv(source/f'{split}.csv'); emb=pd.read_csv(coords)
            if len(data)!=len(emb): raise ValueError(f'Row mismatch: {coords}')
            data.attrs['plot_categories']=schema.get('plot_categories',[])
            title=f'{display} — {method.upper()} ({partition})'
            png=dest/f'{method}_{split}_2d.png'
            plot_embedding(emb.iloc[:,:2].to_numpy(),data,schema.get('label_columns',[]),emb.columns[0],emb.columns[1],title,png)
            replacements[str(png.relative_to(steps))]=(png,f'{slug}_{method}_{split}.png',title)
    for f in figures:
        if f['source'] not in replacements: continue
        png,filename,title=replacements[f['source']]; old=root/f['path']; new=root/'figures'/filename
        shutil.copyfile(png,new)
        for report in root.glob('generated_report_*.md'):
            text=report.read_text(); text=text.replace(f"![{f['caption']}]({f['path']})",f'![{title}](figures/{filename})'); report.write_text(text)
        if old!=new and old.exists(): old.unlink()
        f.update(path=f'figures/{filename}',caption=title)
    manifest.write_text(json.dumps(figures,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output-dir',required=True); refresh(p.parse_args().output_dir)
