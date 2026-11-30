"""Schema-driven plot functions; no dataset-name assumptions."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def available_plots(data):
    if isinstance(data,list):
        return ['loss'] if data and all(isinstance(r,dict) and 'epoch' in r and any('loss' in k for k in r) for r in data) else []
    if not isinstance(data,dict): return []
    out=[]
    if all(k in data for k in ('mod1_to_mod2','mod2_to_mod1','random_recall_baseline')): out.append('retrieval')
    if all(k in data for k in ('positive_cosine_mean','negative_cosine_mean')): out.append('cosine')
    if any(isinstance(v,dict) and 'explained_variance_ratio_sum' in v for v in data.values()): out.append('variance')
    return out

def plot_metrics(kind,data,dest,modality_names=None):
    names=modality_names or {}
    if kind not in available_plots(data): raise ValueError('Incompatible plot')
    fig,ax=plt.subplots(figsize=(7,4.3))
    try:
        if kind=='loss':
            for k in data[0]:
                if 'loss' in k and all(r.get(k) not in ('',None) for r in data): ax.plot([float(r['epoch']) for r in data],[float(r[k]) for r in data],label='Training loss' if k=='loss' else k)
            ax.set(xlabel='Epoch',ylabel='Loss'); ax.legend()
        elif kind=='retrieval':
            for key in ('mod1_to_mod2','mod2_to_mod1','random_recall_baseline'):
                pairs=sorted((int(k.split('_')[-1]),v) for k,v in data[key].items() if k.startswith('recall_at_'))
                ax.plot(*zip(*pairs),marker='o',label=key.replace('mod1',names.get('mod1','mod1')).replace('mod2',names.get('mod2','mod2')).replace('_',' '))
            ax.set(xlabel='K',ylabel='Recall',ylim=(0,1)); ax.legend()
        elif kind=='cosine': ax.bar(['Matched','Unmatched'],[data['positive_cosine_mean'],data['negative_cosine_mean']]); ax.set_ylabel('Mean cosine similarity')
        elif kind=='variance':
            vals={k:v['explained_variance_ratio_sum'] for k,v in data.items() if isinstance(v,dict) and 'explained_variance_ratio_sum' in v}; ax.bar(vals.keys(),vals.values()); ax.set(ylabel='Explained variance fraction',ylim=(0,1))
        ax.set_title('Explained variance retained by modality' if kind=='variance' else kind.replace('_',' ').capitalize()); fig.tight_layout(); fig.savefig(dest,dpi=150)
    finally: plt.close(fig)
