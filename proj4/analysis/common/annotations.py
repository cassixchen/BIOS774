"""Discover sample annotations by identifier overlap, not file name."""
from pathlib import Path
import re
import pandas as pd


def is_label(name):
    return bool(re.search(r'(^|_)(cell_type|label|labels|class|diagnosis|target)(_|$)', name.lower()))


def is_confidence(name):
    return bool(re.search(r'(^|_)(confidence|probability|score)(_|$)', name.lower()))


def discover_annotations(folder, sample_ids):
    ids = pd.Index(sample_ids).astype(str)
    result = pd.DataFrame(index=ids)
    sources = []
    for path in sorted(Path(folder).rglob('*')):
        if path.suffix.lower() not in ('.csv', '.tsv'):
            continue
        df = pd.read_csv(path, sep='\t' if path.suffix.lower()=='.tsv' else ',')
        labels = [c for c in df if is_label(c) and not is_confidence(c)]
        if not labels:
            continue
        for key in df:
            if not re.search(r'(^|_)(id|barcode|identifier)(_|$)', key.lower()):
                continue
            values = df[key].astype(str)
            if df[key].isna().any() or not values.is_unique or not set(ids).intersection(values):
                continue
            cols = labels + [c for c in df if is_confidence(c)]
            aligned = df.assign(**{key: values}).set_index(key)[cols].reindex(ids)
            if set(cols).intersection(result.columns):
                raise ValueError('Ambiguous annotation columns across matched tables')
            result = result.join(aligned)
            sources.append({'path':str(path),'identifier':key,'columns':cols,'matched':int(ids.isin(values).sum()),'unmatched_samples':int((~ids.isin(values)).sum())})
            break
    return result, sources
