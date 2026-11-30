"""Audit saved artifacts without refitting or changing analytical outcomes."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

def audit_results(execution_dir, records):
    root=Path(execution_dir); result={'partitions':{},'alignment':{},'arrays':{},'modality_names':{}}
    for rec in records:
        if rec['status']!='success': continue
        folder=root/rec['id']; tool=rec['tool']
        if tool in ('prepare_rna_atac','prepare_image_text'):
            result['modality_names']={'mod1':'RNA','mod2':'ATAC'} if tool=='prepare_rna_atac' else {'mod1':'Image','mod2':'Text'}
        for parent in [folder]+[p for p in folder.iterdir() if p.is_dir()]:
            ids={}
            for split in ('train','validation','eval'):
                p=parent/f'{split}.csv'
                if not p.is_file(): continue
                cols=pd.read_csv(p,nrows=0).columns
                key=next((k for k in ('sample_id','id','cell_id','image_id') if k in cols),None)
                if key:
                    s=pd.read_csv(p,usecols=[key],dtype=str)[key]; ids[split]=s.tolist()
                    result['partitions'][str(p.relative_to(root))]={'rows':len(s),'missing_ids':int(s.isna().sum()),'duplicate_ids':int(s.duplicated().sum())}
            if ids:
                result['alignment'][str(parent.relative_to(root))]={'partition_overlaps':{a+'_'+b:len(set(ids[a])&set(ids[b])) for i,a in enumerate(ids) for b in list(ids)[i+1:]}}
        if tool=='adapt_features':
            for split in ('train','eval'):
                p=folder/f'{split}.csv'
                if p.is_file():
                    df=pd.read_csv(p); schema=json.loads((folder/'schema.json').read_text())
                    x=df.drop(columns=schema['id_columns']+schema['label_columns']+schema.get('metadata_columns',[])).to_numpy(dtype=float)
                    result['arrays'][str(p.relative_to(root))]={'shape':list(x.shape),'finite':bool(np.isfinite(x).all())}
    views=[root/r['id'] for r in records if r['status']=='success' and r['tool']=='adapt_features']
    for split in ('train','eval'):
        seq=[]
        for folder in views:
            schema=json.loads((folder/'schema.json').read_text()); keys=schema['id_columns']
            if keys: seq.append(pd.read_csv(folder/f'{split}.csv',usecols=keys,dtype=str)[keys].values.tolist())
        if len(seq)>1: result['alignment']['adapted_views_'+split]={'matched_id_order':all(s==seq[0] for s in seq)}
    result['limitations']='Only saved artifacts are audited; finite arrays do not establish numerical accuracy or explain runtime warnings. Missing checks are not evidence of validity.'
    return result
