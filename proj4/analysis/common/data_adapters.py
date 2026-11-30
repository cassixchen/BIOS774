"""Convert prepared paired features into the tabular contract used by Project 1."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from analysis.common.annotations import is_label, is_confidence


def adapt_features(data_dir, output_dir, view='integrated', label_column='auto'):
    source, dest = Path(data_dir), Path(output_dir)
    if dest.resolve() == source.resolve():
        raise ValueError('Output must differ from input')
    train, ev = (pd.read_csv(source / f'{s}.csv') for s in ('train', 'eval'))
    groups = {m: [c for c in train if c.startswith(m+'__')] for m in ('mod1','mod2')}
    if view not in (*groups, 'integrated') or not all(groups.values()):
        raise ValueError('Expected two prepared modalities and a valid view')
    selected = list(groups) if view == 'integrated' else [view]
    frames = [pd.DataFrame(index=f.index) for f in (train, ev)]
    for m in selected:
        cols = groups[m]
        x, y = (f[cols].to_numpy(dtype=float) for f in (train, ev))
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Nonfinite features require preprocessing')
        scaler = StandardScaler().fit(x)
        # Equal nominal block weight, rather than favoring larger modalities.
        weight = np.sqrt(len(cols)) if view == 'integrated' else 1
        for frame, values in zip(frames, (x,y)):
            frame[cols] = scaler.transform(values)/weight
    candidates = [c for c in train if c in ev and is_label(c) and not is_confidence(c)]
    if label_column == 'auto':
        label_column = min(candidates, key=lambda c: (train[c].nunique(), c)) if candidates else 'none'
    if label_column != 'none' and label_column not in candidates:
        raise ValueError('Unknown annotation column: '+label_column)
    labels = ([label_column] if label_column != 'none' else []) + [c for c in candidates if c != label_column]
    metadata = [c for c in train if c in ev and is_confidence(c)]
    if label_column == 'none': metadata += labels; labels = []
    # Exclude every annotation and score from analytical features.
    palette = sorted(set(train[label_column].dropna().astype(str)) | set(ev[label_column].dropna().astype(str))) if labels else []
    ids = [c for c in ('id','sample_id','cell_id','image_id') if all(c in f for f in (train,ev))]
    dest.mkdir(parents=True, exist_ok=True)
    for split, frame, original in zip(('train','eval'),frames,(train,ev)):
        for c in ids+labels+metadata: frame[c] = original[c]
        frame.to_csv(dest/f'{split}.csv',index=False)
    (dest/'schema.json').write_text(json.dumps({'id_columns':ids,'label_columns':labels,'metadata_columns':metadata,'plot_categories':palette,'view':view,'preprocessing':'train-fitted standardization; integrated blocks divided by sqrt(feature count)'},indent=2))
    return dest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',required=True); p.add_argument('--output-dir',required=True)
    p.add_argument('--view',choices=['mod1','mod2','integrated'],default='integrated')
    p.add_argument('--label-column',default='auto')
    a=p.parse_args(); adapt_features(a.data_dir,a.output_dir,a.view,a.label_column)

if __name__=='__main__': main()
