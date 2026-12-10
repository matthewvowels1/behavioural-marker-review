"""Optional: download the original external tables, checking the archived hashes.

Run only if you want to obtain the external source datasets under their original
terms. Nothing is uploaded. These are source tables, not a promise that every
historical feature representation or model checkpoint can be reconstructed.
"""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    sources=json.loads(Path(__file__).with_name('external_sources.json').read_text())
    for row in sources:
        path=args.output/row['path']
        if path.exists():
            content=path.read_bytes()
        else:
            with urlopen(row['source_url'],timeout=60) as response:content=response.read()
        if hashlib.sha256(content).hexdigest()!=row['sha256']:
            raise ValueError('Source differs from the archived input: '+row['path'])
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(content)
        print(row['path'],flush=True)
    print('Verified',len(sources),'external source files. Data preparation functions: external_benchmark_data.py.')
