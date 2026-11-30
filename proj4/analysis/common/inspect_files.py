"""Content-based discovery and bounded descriptive inspection."""
from pathlib import Path
import re
import h5py
import numpy as np
import pandas as pd
from PIL import Image
from analysis.common.annotations import is_label, is_confidence

IMAGE_EXT = {'.jpg','.jpeg','.png','.tif','.tiff','.bmp','.webp'}

def summary(x):
    x=np.asarray(x,dtype=float); x=x[np.isfinite(x)]
    return dict(min=float(x.min()),median=float(np.median(x)),max=float(x.max())) if len(x) else None

def inspect_files(path, limit=1000, seed=42):
    path=Path(path); files=sorted(p for p in path.rglob('*') if p.is_file() and not p.name.startswith('.')) if path.is_dir() else [path]
    if not files: raise ValueError('No files found')
    rng=np.random.default_rng(seed); tables=[]; images=[]; arrays=[]; unsupported=[]; errors=[]; ids={}; batches=[]; labels=[]; annotations={}; batch_checks=[]
    for p in files:
        if p.suffix.lower() in IMAGE_EXT: images.append(p); continue
        try:
            if p.suffix.lower() in {'.csv','.tsv'}:
                d=pd.read_csv(p,sep='\t' if p.suffix.lower()=='.tsv' else ','); key=str(p)
                t=dict(path=key,rows=len(d),columns=[],structure='structured'); tables.append(t)
                for c in d:
                    s=d[c]; v=s.dropna(); name=str(c); norm=re.sub(r'[^a-z0-9]+','_',name.lower()); role='numeric' if pd.api.types.is_numeric_dtype(s) else 'categorical'
                    if re.search(r'(^|_)(id|barcode|identifier|filename|file_name)(_|$)',norm) or norm=='cui': role='identifier'
                    elif re.search(r'(^|_)(batch|scanner|run|site|hospital|donor|library|plate)(_|$)',norm): role='potential_batch'; batches.append(dict(path=key,column=name,counts={str(k):int(n) for k,n in v.value_counts().head(30).items()}))
                    elif is_confidence(norm): role='annotation_confidence'
                    elif is_label(norm) or norm in {'cuis','label','labels','class','target','cell_type','diagnosis','concepts'}: role='annotation'; labels.append(dict(path=key,column=name, provenance='predicted' if 'predicted' in norm else 'unspecified'))
                    elif len(v) and (norm in {'caption','text','description','report'} or (role=='categorical' and v.astype(str).str.split().str.len().median()>=5)): role='text'
                    a=dict(name=name,role=role,dtype=str(s.dtype),missing=int(s.isna().sum()),unique=int(v.nunique()))
                    if role=='identifier': ids[(key,name)]=set(v.astype(str).map(lambda x:Path(x).stem)); a['duplicates']=int(v.duplicated().sum())
                    elif role in ('numeric','annotation_confidence'): a['distribution']=summary(v); a['zero_fraction']=float((v==0).mean()) if len(v) else None
                    elif role=='text': a['word_count']=summary(v.astype(str).str.split().str.len()); a['blank']=int(v.astype(str).str.strip().eq('').sum())
                    elif role=='annotation':
                        tokens=v.astype(str).map(lambda x: sorted(set(t.strip() for t in x.split(';') if t.strip()))); counts=tokens.explode().dropna().value_counts(); annotations[(key,name)]=set(counts.index); a.update(label_cardinality=len(counts),labels_per_sample=summary(tokens.str.len()),top_labels={str(k):int(n) for k,n in counts.head(30).items()})
                    else: a['top_values']={str(k):int(n) for k,n in v.value_counts().head(20).items()}
                    t['columns'].append(a)
                for b in [c['name'] for c in t['columns'] if c['role']=='potential_batch']:
                    for c in [c['name'] for c in t['columns'] if c['role']=='numeric']:
                        z=pd.DataFrame({'group':d[b],'value':pd.to_numeric(d[c],errors='coerce')}).dropna(); z=z[np.isfinite(z.value)]
                        g=z.groupby('group').value; sizes=g.size(); total=((z.value-z.value.mean())**2).sum()
                        if 2<=len(sizes)<=100 and sizes.min()>=2 and total>0:
                            eta=float((sizes*(g.mean()-z.value.mean())**2).sum()/total); batch_checks.append(dict(path=key,batch=b,feature=c,n=len(z),groups=len(sizes),eta_squared=eta))
            elif h5py.is_hdf5(p):
                with h5py.File(p) as f:
                    a=dict(path=str(p),datasets=[]); arrays.append(a)
                    def visit(n,o):
                        if isinstance(o,h5py.Dataset): a['datasets'].append(dict(name=n,shape=list(o.shape),dtype=str(o.dtype)))
                    f.visititems(visit)
                    if 'matrix/features/feature_type' in f and 'matrix/shape' in f:
                        m=f['matrix']; shape=[int(x) for x in m['shape'][:]]; types=pd.Series(m['features/feature_type'].asstr()[:]).value_counts(); a.update(samples=shape[1],features={str(k):int(v) for k,v in types.items()},stored_entries=int(m['data'].size),shape=shape)
                        data=m['data']; invalid=negative=zeros=0
                        for start in range(0,data.size,1000000):
                            v=data[start:start+1000000]; invalid+=int((~np.isfinite(v)).sum()); negative+=int((v<0).sum()); zeros+=int((v==0).sum())
                        ptr=m['indptr'][:]; a['count_quality']=dict(nonfinite=invalid,negative=negative,explicit_zeros=zeros,empty_observations=int((np.diff(ptr)==0).sum()))
                        if 'barcodes' in m:
                            b=pd.Series(m['barcodes'].asstr()[:]); ids[(str(p),'matrix/barcodes')]=set(b.astype(str)); a['barcode_duplicates']=int(b.duplicated().sum()); a['barcode_suffix_counts']={str(k):int(v) for k,v in b.str.rsplit('-',n=1).str[-1].value_counts().items()}
                    for ds in a['datasets']:
                        name=ds['name'].split('/')[-1].lower()
                        if name in {'batch','batch_id','donor','sample_id','library_id'}: batches.append(dict(path=str(p),column=ds['name']))
                        if name in {'label','labels','cell_type','cell_types','class','target'}: labels.append(dict(path=str(p),column=ds['name']))
            else: unsupported.append(str(p))
        except Exception as e: errors.append(dict(path=str(p),error=str(e)))
    groups={}
    for p in images: groups.setdefault(str(p.parent),[]).append(p)
    image_info=[]
    for folder,ps in groups.items():
        sample=rng.choice(len(ps),min(limit,len(ps)),replace=False); dims=[]; bad=0; modes={}
        for i in sample:
            try:
                with Image.open(ps[i]) as im:
                    dims.append(im.size); modes[im.mode]=modes.get(im.mode,0)+1; im.verify()
            except Exception: bad+=1
        image_info.append(dict(directory=folder,count=len(ps),sampled=len(sample),corrupt_sampled=bad,width=summary([x[0] for x in dims]),height=summary([x[1] for x in dims]),modes=modes))
        ids[(folder,'image_stem')]=set(p.stem for p in ps)
    relationships=[]
    keys=list(ids)
    for i,k in enumerate(keys):
        for j in keys[i+1:]:
            x,y=ids[k],ids[j]; overlap=len(x&y)
            if overlap: relationships.append(dict(left=list(k),right=list(j),shared=overlap,left_only=len(x-y),right_only=len(y-x)))
    annotation_links=[]
    for k,x in annotations.items():
        for j,y in ids.items():
            if k[0]!=j[0] and x & y: annotation_links.append(dict(annotation=list(k),lookup=list(j),matched=len(x&y),unmapped=len(x-y)))
    return dict(batch_checks=batch_checks,annotation_lookup_candidates=annotation_links,file_count=len(files),total_bytes=sum(p.stat().st_size for p in files),tables=tables,images=image_info,arrays=arrays,relationships=relationships,label_candidates=labels,batch_candidates=batches,unsupported_count=len(unsupported),unsupported_examples=unsupported[:20],errors=errors[:20])
