"""Format-driven, read-only dataset profiling for the analysis planner."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import h5py
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def detect_format(path):
    path = Path(path)
    h5 = path if path.is_file() else path / 'filtered_feature_bc_matrix.h5'
    if h5.is_file() and h5py.is_hdf5(h5):
        with h5py.File(h5) as f:
            if 'matrix/features/feature_type' in f:
                types = set(f['matrix/features/feature_type'].asstr()[:])
                if {'Gene Expression', 'Peaks'} <= types:
                    return 'rna_atac'
    if path.is_dir():
        if all((path / f'{s}_captions.csv').is_file() for s in ('train', 'valid')):
            return 'image_text'
        if all((path / s).is_file() for s in ('train.csv', 'eval.csv')):
            cols = pd.read_csv(path / 'train.csv', nrows=0).columns
            if all(any(c.startswith(m+'__') for c in cols) for m in ('mod1','mod2')):
                return 'prepared_multimodal'
            if (path / 'schema.json').is_file():
                return 'tabular'
    raise ValueError(f'Unsupported dataset layout: {path}')


def infer_modalities(discovery):
    """Infer observed modalities independently of legacy pipeline conventions."""
    result = []
    if any(i['sampled'] > i['corrupt_sampled'] for i in discovery['images']):
        result.append(dict(name='image', type='image', n_features=None))
    if any(c['role']=='text' for t in discovery['tables'] for c in t['columns']):
        result.append(dict(name='text', type='text', n_features=None))
    for a in discovery['arrays']:
        for name, count in a.get('features', {}).items():
            if count:
                result.append(dict(name={'Gene Expression':'RNA','Peaks':'ATAC'}.get(name,name), type='sparse_counts', n_features=count, source=a['path']))
    for t in discovery['tables']:
        cols=[c for c in t['columns'] if c['role']=='numeric']
        if cols:
            result.append(dict(name='numeric',type='numeric',n_features=len(cols),source=t['path']))
    return result


def inspect_dataset(path, sample_size=1000, seed=42):
    path = Path(path).resolve()
    if sample_size < 1:
        raise ValueError('sample_size must be positive')
    from analysis.common.inspect_files import inspect_files
    discovery = inspect_files(path, sample_size, seed)
    try:
        kind = detect_format(path)
    except ValueError:
        kind = "unregistered"
    profile = dict(format=kind, source=str(path), paired=None, modalities=[],
                   splits={}, labels=None, batch_metadata=None, warnings=[])
    if kind in ('image_text', 'rna_atac'):
        cmd = [sys.executable, '-m', 'analysis.multimodal.inspect_multimodal',
               '--source', str(path), '--kind', 'rocov2' if kind=='image_text' else 'multiome',
               '--sample-size', str(sample_size), '--seed', str(seed)]
        raw = json.loads(subprocess.check_output(cmd, cwd=ROOT, text=True))
        profile['source_inspection'] = raw
        if kind == 'image_text':
            profile['modalities'] = [dict(name='image', type='image', n_features=None),
                                     dict(name='text', type='text', n_features=None)]
            ids = {}
            for split in ('train','valid'):
                df = pd.read_csv(path / f'{split}_captions.csv', dtype={'ID':str})
                valid = df.dropna(subset=['ID','Caption'])
                valid = valid[valid.Caption.str.strip().ne('')].drop_duplicates('ID')
                ids[split] = set(df.ID.dropna())
                missing = sum(not (path / split / split / (i+'.jpg')).is_file() for i in set(valid.ID))
                profile['splits'][split] = dict(n_samples=len(valid)-missing, caption_rows=len(df), missing_images=missing, invalid_or_duplicate_rows=len(df)-len(valid))
                if missing or len(df)!=len(valid):
                    profile['warnings'].append(f'{split}: incomplete or duplicate pairs; preparation requires validation')
            overlap = len(ids['train'] & ids['valid'])
            profile['cross_split_id_overlap']=overlap
            for split in ('train','valid'):
                st=profile['splits'][split]; image_ids={p.stem for p in (path/split/split).glob('*.jpg')}; st.update(total_observations=len(ids[split]|image_ids),matched_observations=len(ids[split]&image_ids),usable_observations=st['n_samples'],unmatched_ids=len(ids[split]^image_ids))
            if overlap: profile['warnings'].append(f'{overlap} image IDs overlap across source splits')
            profile['paired'] = True
            profile['pairing_verified'] = not overlap and all(not s['unmatched_ids'] for s in profile['splits'].values())
            profile['n_samples'] = sum(s['total_observations'] for s in profile['splits'].values())
            profile['usable_observations']=sum(s['usable_observations'] for s in profile['splits'].values())
            profile['matched_observations']=sum(s['matched_observations'] for s in profile['splits'].values())
        else:
            n = raw['cells']; dims = raw['features']
            profile.update(n_samples=n, paired=True, pairing_verified=None, labels=False)
            profile['modalities'] = [dict(name=name,type='sparse_counts',n_features=dims[key]) for name,key in [('RNA','Gene Expression'),('ATAC','Peaks')]]
            total = n*sum(dims.values())
            profile['stored_entry_fraction'] = raw['sparse_nonzeros']/total if total else None
            profile['dense_float32_bytes'] = total*4
            profile['warnings'].append('Keep raw count matrices sparse')
            a=next((a for a in discovery['arrays'] if 'count_quality' in a),{})
            profile['count_quality']=a.get('count_quality')
            profile['pairing_verified']=a.get('barcode_duplicates')==0 if 'barcode_duplicates' in a else None
    elif kind in ('prepared_multimodal','tabular'):
        train = pd.read_csv(path/'train.csv'); ev = pd.read_csv(path/'eval.csv')
        profile.update(n_samples=len(train)+len(ev), splits={'train':{'n_samples':len(train)},'eval':{'n_samples':len(ev)}})
        if kind=='prepared_multimodal':
            from analysis.common.inspect_prepared_multimodal import inspect
            profile['source_inspection'] = inspect(path)
            groups = {m:[c for c in train if c.startswith(m+'__')] for m in ('mod1','mod2')}
            profile.update(paired=True, pairing_verified=None, labels=bool('label' in train and 'label' in ev))
        else:
            from analysis.common.data_utils import get_feature_columns
            schema=json.loads((path/'schema.json').read_text())
            cols, labels=get_feature_columns(train,schema)
            groups={'tabular':cols}; profile['labels']=bool(labels and all(c in ev for c in labels))
        for name,cols in groups.items():
            if not cols or not set(cols)<=set(ev): raise ValueError(f'Invalid feature columns: {name}')
            x=train[cols].to_numpy(dtype=float)
            profile['modalities'].append(dict(name=name,type='numeric',n_features=len(cols),missing_fraction=float(np.isnan(x).mean()),nonfinite_fraction=float((~np.isfinite(x)).mean()),zero_fraction=float((x==0).mean())))
    profile['pipeline_format'] = kind
    profile['observed_modalities'] = infer_modalities(discovery)
    profile['discovery'] = discovery
    if discovery['label_candidates']:
        profile['labels'] = True
    elif kind == 'image_text':
        profile['labels'] = False
    profile['batch_metadata'] = discovery['batch_candidates'] or None
    profile['batch_assessment'] = {'status': 'candidate_metadata_requires_validation' if discovery['batch_candidates'] else 'insufficient_information', 'reason': 'Technical batch effects cannot be established without verified batch groups.'}
    if kind == 'unregistered':
        profile['modalities'] = profile['observed_modalities']
        links = [r for r in discovery['relationships'] if 'image_stem' in (r['left'][1],r['right'][1])]
        text_tables = {t['path'] for t in discovery['tables'] if any(c['role']=='text' for c in t['columns'])}
        links = [r for r in links if r['left'][0] in text_tables or r['right'][0] in text_tables]
        if len(links)==1:
            r=links[0]
            profile.update(n_samples=r['shared']+r['left_only']+r['right_only'], matched_observations=r['shared'], paired=True, pairing_verified=not (r['left_only'] or r['right_only']))
        elif len(discovery['arrays'])==1 and 'samples' in discovery['arrays'][0]:
            a=discovery['arrays'][0]; n=a['samples']; total=n*sum(a['features'].values())
            profile.update(n_samples=n, paired=True, pairing_verified=a.get('barcode_duplicates')==0 if 'barcode_duplicates' in a else None, count_quality=a.get('count_quality'), stored_entry_fraction=a['stored_entries']/total if total else None, dense_float32_bytes=total*4)
        elif len(discovery['tables'])==1 and not discovery['images'] and not discovery['arrays']:
            profile['n_samples']=discovery['tables'][0]['rows']
        profile['warnings'].append('No registered analytical pipeline for this layout; discovery results are retained.')
    if discovery['batch_checks']:
        profile['batch_assessment'].update(status='candidate_group_associations',reason='Descriptive associations only; technical group identity and biological confounding require validation.',results=discovery['batch_checks'])
    for m in profile['modalities']:
        if m['type'] in ('image','text'): m['feature_dimension_status']='variable_before_encoding'
    profile['multimodality'] = len({m['name'] for m in profile['modalities']}) > 1
    profile['structure'] = 'mixed' if discovery['images'] and discovery['tables'] else 'unstructured' if discovery['images'] else 'structured' if discovery['tables'] or discovery['arrays'] else 'unknown'
    metadata_path = path / 'annotation_provenance.json' if path.is_dir() else path.parent / 'annotation_provenance.json'
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        if not isinstance(metadata, dict):
            raise ValueError('Annotation provenance must be a JSON object')
        profile['annotation_provenance'] = metadata
    return profile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',required=True); p.add_argument('--output',required=True)
    p.add_argument('--sample-size',type=int,default=1000); p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); result=inspect_dataset(a.data_dir,a.sample_size,a.seed)
    dest=Path(a.output); dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(dest)

if __name__=='__main__': main()
