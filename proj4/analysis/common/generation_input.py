"""Check the legacy generative models' actual input requirements."""
import json
import numpy as np
import pandas as pd

def image_size(path):
    schema=json.loads((path/"schema.json").read_text())
    size=schema.get("image_size",28)
    if type(size) is not int or size not in (28,32,64): raise ValueError("Unsupported image size")
    return size

def validate_generation_input(path, modality):
    schema=json.loads((path/'schema.json').read_text())
    excluded=set(schema.get('id_columns',[])+schema.get('label_columns',[]))
    expected=None
    for split in ('train','eval'):
        df=pd.read_csv(path/f'{split}.csv')
        if modality=='image':
            cols=[f'pixel_{i}' for i in range(3*image_size(path)**2)]
            if not set(cols)<=set(df): raise ValueError('Image generation requires flattened RGB pixels matching schema image_size')
        else:
            cols=[c for c in df if c not in ('sample_id','cell_type')]
            if excluded.intersection(cols) or any(c.startswith(('mod1__','mod2__')) for c in cols):
                raise ValueError('RNA generation requires raw gene counts, not metadata or encoded multimodal features')
        if not cols or (expected is not None and cols!=expected): raise ValueError('Inconsistent generation features')
        expected=cols
        x=df[cols].to_numpy(dtype=float)
        if not len(x) or not np.isfinite(x).all() or (x<0).any(): raise ValueError('Invalid generation values')
        if modality=='image' and (x>255).any(): raise ValueError('Pixel values must be in [0,255]')
        if modality=='scrna' and not np.equal(x,np.floor(x)).all(): raise ValueError('RNA generation requires integer counts')
