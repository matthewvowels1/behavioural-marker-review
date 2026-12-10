"""Download or import our study data, checking every file against its release hash."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.request import Request,urlopen
import zipfile

ROOT=Path(__file__).resolve().parent


def fetch(url):
    with urlopen(Request(url,headers={'User-Agent':'behavioural-marker-review/1.0'}),timeout=120) as r:
        if 'text/html' in r.headers.get('Content-Type',''):
            raise ValueError('Google Drive returned a web page instead of a file. '
                             'Download the files in your browser, then use --from PATH.')
        return r.read()


def find_drive_file(folder_url,name):
    # The seven CSV IDs are pinned in the manifest. This lookup also supports
    # adding the separately stored original split plan to the same folder.
    with urlopen(Request(folder_url,headers={'User-Agent':'Mozilla/5.0'}),timeout=30) as r:
        text=r.read().decode('utf-8')
    for match in re.finditer(r'aria-label="'+re.escape(name)+r'[^\"]*"',text):
        candidates=re.findall(r'auSv138:([A-Za-z0-9_-]{20,})-0',text[match.end():match.end()+350])
        if candidates:return candidates[0]
    return None


def import_file(source,name):
    if source.is_dir():
        candidates=[p for p in [source/name,source/'data'/name] if p.is_file()]
        if len(candidates)>1:raise ValueError('Ambiguous input: '+name)
        if candidates:return candidates[0].read_bytes()
        return None
    with zipfile.ZipFile(source) as z:
        # Read only named members; never extract arbitrary ZIP paths or code.
        candidates=[n for n in z.namelist() if n==name or n.endswith('/data/'+name) or n=='data/'+name]
        if len(candidates)>1:raise ValueError('Ambiguous archive input: '+name)
        if candidates:return z.read(candidates[0])
    return None


def store_verified(path,blob,expected):
    if hashlib.sha256(blob).hexdigest()!=expected:
        raise ValueError('Checksum mismatch for '+path.name+'. Nothing was installed for this file.')
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.partial')
    tmp.write_bytes(blob);tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--from',dest='source',type=Path,help='A downloaded data folder or ZIP; older full releases provide the report CSVs only.')
    p.add_argument('--training',action='store_true',help='Require the original splits as well as report data.')
    p.add_argument('--output',type=Path,default=ROOT/'data',help='Destination data folder (default: ./data).')
    args=p.parse_args()
    manifest=json.loads((ROOT/'data_manifest.json').read_text());missing=[]
    for name,spec in manifest['files'].items():
        dest=args.output/name
        if dest.is_file():
            if hashlib.sha256(dest.read_bytes()).hexdigest()!=spec['sha256']:
                raise ValueError(str(dest)+' exists but differs from the release; move it aside before importing.')
            print('Verified',name);continue
        if args.source:
            blob=import_file(args.source.resolve(),name)
        else:
            fid=spec['drive_id']
            if not fid:fid=find_drive_file(manifest['drive_folder'],name)
            blob=fetch('https://drive.google.com/uc?export=download&id='+fid) if fid else None
        if blob is None:
            if spec['needed_for']=='training' and not args.training:
                missing.append(name);continue
            raise ValueError(f'{name} is not available in the selected source. '
                             'Fresh training needs this original split file. Check the data folder linked in README.md.')
        store_verified(dest,blob,spec['sha256']);print('Installed',name,flush=True)
    print('Report data verified. Run: python run.py')
    if missing:print('Fresh training also needs '+', '.join(missing)+'. Add it to data/ and rerun with --training.')
    else:print('Original training/test splits verified; listed analyses can also be refitted.')


if __name__=='__main__':
    try:main()
    except (ValueError,OSError,zipfile.BadZipFile) as e:raise SystemExit(str(e))
