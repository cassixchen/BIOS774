"""Extract raw RNA counts from a feature-annotated 10x HDF5 matrix."""
import argparse,json
from pathlib import Path
import h5py,numpy as np,pandas as pd
from scipy import sparse

def prepare(source,output,train_size=1000,eval_size=200,n_features=1000,seed=42,validation_size=0):
    source,output=Path(source),Path(output)
    if source.is_dir():
        candidates=[p for p in source.rglob('*') if p.is_file() and p.suffix in ('.h5','.hdf5')]
        if len(candidates)!=1: raise ValueError('Expected one HDF5 matrix')
        source=candidates[0]
    if min(train_size,eval_size,n_features)<2 or (train_size+eval_size+validation_size)*n_features>20_000_000: raise ValueError('Invalid count preparation budget')
    with h5py.File(source) as h:
        m=h['matrix']; shape=tuple(m['shape'][:]); ids=m['barcodes'].asstr()[:]; types=m['features']['feature_type'].asstr()[:]; genes=m['features']['id'].asstr()[:]
        x=sparse.csc_matrix((m['data'][:],m['indices'][:],m['indptr'][:]),shape=shape).T.tocsr()
    if len(set(ids))!=len(ids) or train_size+eval_size+validation_size>len(ids): raise ValueError('Invalid cell IDs or sample count')
    ix=np.flatnonzero(types=='Gene Expression'); x=x[:,ix];genes=genes[ix]
    if not len(ix) or len(set(genes))!=len(genes) or set(genes)&{'sample_id','cell_type'} or not np.isfinite(x.data).all() or (x.data<0).any() or not np.equal(x.data,np.floor(x.data)).all(): raise ValueError('Invalid RNA counts or gene IDs')
    chosen=np.random.default_rng(seed).permutation(len(ids))[:train_size+eval_size+validation_size];tr=chosen[:train_size];ev=chosen[train_size:train_size+eval_size];va=chosen[train_size+eval_size:]
    score=np.asarray((x[tr]>0).sum(axis=0)).ravel(); selected=np.argsort(-score,kind='stable')[:min(n_features,int((score>0).sum()))]
    if len(selected)<2: raise ValueError('Insufficient detected genes')
    output.mkdir(parents=True,exist_ok=True)
    for split,idx in [('train',tr),('eval',ev),('validation',va)]:
        if not len(idx): continue
        df=pd.DataFrame(x[idx][:,selected].toarray(),columns=genes[selected]);df.insert(0,'sample_id',ids[idx]);df.to_csv(output/f'{split}.csv',index=False)
    (output/'schema.json').write_text(json.dumps(dict(id_columns=['sample_id'],label_columns=[],modality='scrna',selection='training detection frequency',seed=seed),indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    for k,v in [('train-size',1000),('eval-size',200),('n-features',1000),('seed',42),('validation-size',0)]:p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args();prepare(a.source,a.output,a.train_size,a.eval_size,a.n_features,a.seed,a.validation_size)
if __name__=='__main__':main()
