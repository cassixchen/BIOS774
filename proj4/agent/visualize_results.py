"""Select registered plots and existing figures using evidence, not arbitrary code."""
from pathlib import Path
from agent.reflect_results import ask_json
from analysis.common.plot_metrics import available_plots,plot_metrics

def visualize_results(results, objective, reflection, execution_dir, output_dir):
    root=Path(output_dir); root.mkdir(parents=True,exist_ok=True)
    for stale in root.glob('*.png'):
        stale.unlink()
    candidates={f'plot_{i}_{kind}':(path,kind) for i,(path,item) in enumerate(results['evidence'].items()) for kind in available_plots(item['data'])}
    existing={f'existing_{i}':path for i,path in enumerate(results['figures']) if not path.endswith(('_train_2d.png','paired_pca.png'))}
    options={**{k:{'source':v[0],'kind':v[1]} for k,v in candidates.items()},**{k:{'existing':v} for k,v in existing.items()}}
    if not options: return []
    def validate(v):
        if not isinstance(v,list) or len(v)>10 or any(not isinstance(k,str) or k not in options for k in v) or len(set(v))!=len(v): raise ValueError('Expected up to ten unique option IDs')
        return v
    selected=ask_json('Select objective-relevant visualizations from supplied options only. Return a JSON list of option IDs. Choose the minimum sufficient figures; prefer held-out embeddings and avoid duplicate plots of the same metric; do not invent plots.',dict(objective=objective,reflection=reflection,options=options),validate)
    # Retrieval and shared-space alignment are complementary evidence, not duplicates.
    if any(k in candidates and candidates[k][1]=='retrieval' for k in selected):
        for kind in ('cosine',):
            if not any(k in candidates and candidates[k][1]==kind for k in selected):
                match=next((k for k,v in candidates.items() if v[1]==kind),None)
                if match: selected.append(match)
        match=next((k for k,v in existing.items() if Path(v).name=='modality_pca.png'),None)
        if match and match not in selected: selected.append(match)
    import shutil
    figures=[]
    seen_kinds=set()
    for key in selected:
        if key in candidates and candidates[key][1] in ('cosine','variance'):
            path,kind=candidates[key]
            signature=(kind, str(results['evidence'][path]['data']) if kind=='variance' else '')
            if signature in seen_kinds: continue
            seen_kinds.add(signature)
        dest=root/(key+'.png')
        if key in candidates:
            path,kind=candidates[key]; plot_metrics(kind,results['evidence'][path]['data'],dest,results.get('evidence',{}).get('artifact_audit.json',{}).get('data',{}).get('modality_names',{})); source=path
        else:
            source=existing[key]; shutil.copyfile(Path(execution_dir)/source,dest)
        figures.append({'path':str(Path(root.name)/dest.name),'source':source,'kind':candidates[key][1] if key in candidates else 'existing','caption':candidates[key][1].replace('_',' ').capitalize() if key in candidates else source.replace('/', ' — ').replace('_',' ').removesuffix('.png')})
    return figures
