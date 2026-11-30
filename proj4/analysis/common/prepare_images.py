"""Prepare RGB image tables from folders, preserving recognized train/eval partitions."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from PIL import Image,ImageOps

def prepare(source,output,train_size=1000,eval_size=200,size=32,seed=42,validation_size=0):
    source,output=Path(source),Path(output)
    if size not in (28,32,64) or min(train_size,eval_size)<2: raise ValueError('Invalid size or sample count')
    if (train_size+eval_size+validation_size)*size*size*3>30_000_000: raise ValueError('Prepared pixel budget exceeded')
    files=sorted(p for p in source.rglob('*') if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png','.tif','.tiff','.bmp','.webp'))
    def partition(p):
        parts={x.lower() for x in p.relative_to(source).parts[:-1]}
        return 'train' if 'train' in parts else 'test' if 'test' in parts else 'eval' if parts & {'valid','validation','eval'} else 'unknown'
    groups={k:[p for p in files if partition(p)==k] for k in ('train','eval','test','unknown')}
    rng=np.random.default_rng(seed)
    if groups['train'] or groups['eval'] or groups['test']:
        if not groups['train'] or not (groups['eval'] or groups['test']): raise ValueError('Incomplete recognized partitions')
        pools=[groups['train'],groups['test'] or groups['eval']]
        if groups['test'] and groups['eval']: validation_pool=groups['eval']
        else: validation_pool=None
    else:
        shuffled=[files[i] for i in rng.permutation(len(files))]; pools=[shuffled[:train_size],shuffled[train_size:]]; validation_pool=None
    if validation_size:
        if validation_pool is None:
            pool=pools[1]; order=rng.permutation(len(pool)); validation_pool=[pool[i] for i in order[:validation_size]]; pools[1]=[pool[i] for i in order[validation_size:]]
        pools.append(validation_pool)
    output.mkdir(parents=True,exist_ok=True)
    for split,pool,n in zip(('train','eval','validation'),pools,(train_size,eval_size,validation_size)):
        rows=[];ids=[]
        for i in rng.permutation(len(pool)):
            p=pool[i]
            try:
                with Image.open(p) as im: arr=np.asarray(ImageOps.pad(ImageOps.exif_transpose(im).convert('RGB'),(size,size)),dtype=np.uint8).ravel()
            except (OSError,ValueError): continue
            rows.append(arr);ids.append(str(p.relative_to(source)))
            if len(rows)==n: break
        if len(rows)!=n: raise ValueError(f'Insufficient usable {split} images')
        df=pd.DataFrame(rows,columns=[f'pixel_{i}' for i in range(3*size*size)]);df.insert(0,'sample_id',ids);df.to_csv(output/f'{split}.csv',index=False)
    (output/'schema.json').write_text(json.dumps(dict(id_columns=['sample_id'],label_columns=[],image_size=size,modality='image',resize='aspect-preserving padding',seed=seed),indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    for k,v in [('train-size',1000),('eval-size',200),('size',32),('seed',42),('validation-size',0)]:p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args();prepare(a.source,a.output,a.train_size,a.eval_size,a.size,a.seed,a.validation_size)
if __name__=='__main__':main()
