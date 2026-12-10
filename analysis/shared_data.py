"""Read saved model settings and verify the separately distributed study inputs."""
import gzip
import hashlib
import json


def verify_data(root, training=False):
    manifest=json.loads((root/'data_manifest.json').read_text())
    for name,spec in manifest['files'].items():
        if spec['needed_for']=='training' and not training:
            continue
        path=root/'data'/name
        if not path.is_file():
            extra=' --training' if training else ''
            raise ValueError(f'Missing data/{name}. Run: python setup_data.py{extra}. '
                             'Data are distributed through the Google Drive link in README.md.')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=spec['sha256']:
            raise ValueError(f'data/{name} differs from the verified release. '
                             'Restore the original file rather than silently changing an analysis input.')


def load_settings(root, with_splits=False):
    design=json.loads((root/'analysis/settings.json').read_text())
    for spec in design['analyses'].values():
        spec.update(design['feature_sets'][spec.pop('feature_set')])
        grid=spec.pop('candidate_grid')
        spec['candidates']=design['candidate_grids'][grid] if grid else None
    if with_splits:
        with gzip.open(root/'data/splits.json.gz','rt') as f:
            design['cohorts']=json.load(f)
    return design
