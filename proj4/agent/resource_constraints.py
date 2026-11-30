"""Shared preflight policy. Limits are conservative project budgets, not hardware benchmarks."""
PIXEL_LIMIT=30_000_000
COUNT_LIMIT=20_000_000
IMAGE_ENCODING_LIMIT=10_000
DEFAULTS={'prepare_images':(1000,0,200),'prepare_counts':(1000,0,200),'prepare_image_text':(8000,1000,1000),'prepare_rna_atac':(2500,0,500)}

def check_preparation(tool,p,profile,resources):
    if tool not in DEFAULTS: return
    tr,va,ev=(p.get(k,d) for k,d in zip(('train_size','validation_size','eval_size'),DEFAULTS[tool]))
    total=tr+va+ev
    if min(tr,ev)<2: raise ValueError(f'{tool}: train and eval require at least two observations')
    if tool=='prepare_image_text' and (tr<4 or va<2): raise ValueError('Image-text preparation requires train >=4 and validation >=2')
    if tool=='prepare_image_text' and total>IMAGE_ENCODING_LIMIT: raise ValueError(f'Image encoding project budget: total <= {IMAGE_ENCODING_LIMIT}, requested {total}')
    entries=None
    if tool=='prepare_images':
        entries=total*3*p.get('size',32)**2
        if entries>PIXEL_LIMIT: raise ValueError(f'Pixel budget: {entries} exceeds {PIXEL_LIMIT}')
    if tool=='prepare_counts':
        features=p.get('n_features',1000)
        if features<2: raise ValueError('At least two RNA features required')
        entries=total*features
        if entries>COUNT_LIMIT: raise ValueError(f'Count budget: {entries} exceeds {COUNT_LIMIT}')
    if entries is not None:
        # Lower bound only; CSV parsing and model overhead can require more.
        if resources.get('memory_bytes') and entries*4>resources['memory_bytes']: raise ValueError('Float32 prepared data alone exceeds physical memory')
        if resources.get('disk_free_bytes') is not None and entries*2>resources['disk_free_bytes']: raise ValueError('Insufficient disk for even minimal numeric CSV storage')
    if p.get('device')=='mps' and resources.get('mps_available') is False: raise ValueError('MPS unavailable on execution host')
    if profile.get('n_samples') is not None and total>profile['n_samples']: raise ValueError('Requested more observations than dataset contains')
    splits=profile.get('splits',{})
    if tool in ('prepare_image_text','prepare_images') and 'train' in splits and 'valid' in splits:
        paired=tool=='prepare_image_text'
        key='usable_observations' if paired else 'total_observations'
        train=splits['train'].get(key,splits['train'].get('n_samples'))
        valid=splits['valid'].get(key,splits['valid'].get('n_samples'))
        if train is not None and tr+(va if paired else 0)>train: raise ValueError('Requested training-source partition exceeds available observations')
        if valid is not None and ev+(0 if paired else va)>valid: raise ValueError('Requested held-out source partition exceeds available observations')
    if tool=='prepare_rna_atac' and any(p.get(k,64)>=tr for k in ('rna_components','atac_components')): raise ValueError('SVD components must be smaller than training sample count')
