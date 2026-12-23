"""Verify local artifacts. Add --download to fetch missing files only."""
import argparse
import hashlib
import json
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('root',type=Path)
p.add_argument('--download',action='store_true')
args=p.parse_args()
info=json.loads(Path(__file__).with_suffix('.json').read_text())
for entry in info['files']:
    file=args.root/entry['path']
    if not file.is_file() and args.download:
        from huggingface_hub import hf_hub_download
        hf_hub_download(repo_id=info['id'],revision=info['revision'],filename=entry['path'],local_dir=args.root)
    with file.open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if digest!=entry['sha256'] or file.stat().st_size!=entry['bytes']:
        raise ValueError(f'file mismatch: {file}')
    print('verified',entry['path'])
