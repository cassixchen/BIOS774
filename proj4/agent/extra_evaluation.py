"""Post-hoc diagnostics on saved embeddings; no model fitting except display PCA."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples
from sklearn.neighbors import NearestNeighbors
from agent.reflect_results import ask_json


def label_metrics(x, labels, k=15):
    labels=pd.Series(labels); keep=labels.notna().to_numpy(); x=np.asarray(x,dtype=float)[keep]; y=labels[keep].astype(str).to_numpy()
    counts=pd.Series(y).value_counts(); eligible=np.isin(y,counts[counts>=2].index); x=x[eligible]; y=y[eligible]
    if len(set(y))<2 or len(x)<=len(set(y)): return {'status':'insufficient repeated categories'}
    k=min(k,len(x)-1)
    s=silhouette_samples(x,y); nn=NearestNeighbors(n_neighbors=k).fit(x).kneighbors(return_distance=False); purity=(y[nn]==y[:,None]).mean(axis=1)
    return {'n_cells':len(y),'excluded_missing_or_singleton':int(len(labels)-len(y)),'k':k,'silhouette':float(s.mean()),'knn_label_purity':float(purity.mean()),'limitation':'Descriptive association with supplied annotations, not independent biological validation; purity depends on class prevalence.'}


def augment(root, plan, records, objective, execution_dir):
    root=Path(root); steps=Path(execution_dir); success={r['id'] for r in records if r['status']=='success'}; candidates={}
    for s in plan['steps']:
        folder=steps/s['id']
        for stale in ('annotation_metrics.json','paired_pca.png'):
            (folder/stale).unlink(missing_ok=True)
        if s['id'] not in success: continue
        folder=steps/s['id']
        if s['tool'] in ('pca','umap','isomap','lle','kernelpca'):
            source=steps/s['inputs'][0]; schema=source/'schema.json'; coords=folder/f"{s['tool']}_eval.csv"
            if schema.exists() and coords.exists():
                cols=json.loads(schema.read_text()).get('label_columns',[])
                for col in cols[:1]:
                    candidates[f"{s['id']}:{col}"]={'kind':'labels','step':s['id'],'source':str(source),'coords':str(coords),'column':col}
        if s['tool']=='representation' and (folder/'eval_embeddings.csv').exists(): candidates[s['id']]={'kind':'paired','step':s['id']}
    if not candidates:return
    def validate(v):
        if not isinstance(v,list) or any(not isinstance(i,str) or i not in candidates for i in v) or len(set(v))!=len(v):raise ValueError('Invalid diagnostic selection')
        return v
    selected=ask_json('Select optional post-hoc diagnostics relevant to objective. For paired alignment select a single modality-colored shared PCA when useful. Select only the minimum sufficient diagnostics. For comparing annotated embeddings select the same categorical label across all comparable views; avoid confidence columns and identifiers. Return JSON list of candidate IDs.',{'objective':objective,'candidates':candidates},validate)
    # A selected retrieval pipeline needs a shared-space visual diagnostic.
    if any(s['tool']=='representation' and s['id'] in success for s in plan['steps']) and any(s['tool']=='evaluate_retrieval' and s['id'] in success for s in plan['steps']):
        for key,c in candidates.items():
            if c['kind']=='paired' and key not in selected: selected.append(key)
    for key in selected:
        c=candidates[key]; folder=steps/c['step']
        if c['kind']=='labels':
            data=pd.read_csv(Path(c['source'])/'eval.csv'); x=pd.read_csv(c['coords']).to_numpy(float)
            if len(data)!=len(x):raise ValueError('Embedding/annotation row mismatch')
            result=label_metrics(x,data[c['column']]); result.update(annotation=c['column'],partition='eval',sample_ids=data['sample_id'].astype(str).tolist() if 'sample_id' in data else None)
            (folder/'annotation_metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        else:
            df=pd.read_csv(folder/'eval_embeddings.csv'); cfg=json.loads((folder/'training_config.json').read_text()); d=cfg['latent_dim']; a=df[[f'z{i}' for i in range(2*d)]].to_numpy(float); n=len(a); xy=PCA(n_components=2).fit_transform(np.vstack([a[:,:d],a[:,d:]])); names=['Modality 1','Modality 2']; audit=json.loads((root/'artifact_audit.json').read_text()).get('modality_names',{}); names=[audit.get('mod1',names[0]),audit.get('mod2',names[1])]
            for paired in (False,):
                fig,ax=plt.subplots(figsize=(7,5)); idx=np.random.default_rng(42).choice(n,min(n,30),replace=False) if paired else np.arange(n)
                if paired:
                    for i in idx:ax.plot(xy[[i,n+i],0],xy[[i,n+i],1],color='gray',alpha=.35,lw=.7)
                for j in range(2):ax.scatter(*xy[idx+j*n].T,s=15,alpha=.7,label=names[j])
                ax.set(xlabel='PC1',ylabel='PC2',title='Shared PCA — '+('30 or fewer matched evaluation pairs' if paired else 'Evaluation embeddings by modality')); ax.legend(); fig.tight_layout(); fig.savefig(folder/('paired_pca.png' if paired else 'modality_pca.png'),dpi=160); plt.close(fig)
            (folder/'embedding_pca.png').unlink(missing_ok=True)
