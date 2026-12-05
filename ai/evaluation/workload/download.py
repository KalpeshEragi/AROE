"""Download the pinned CASTILLO sanitized subset; raw data stays outside git."""
import argparse
import hashlib
from pathlib import Path
import urllib.request
from train import REVISION
CHECKSUMS={'train':'116f885020cee150efd34afc2dae643deea939b0b4d33410c00ed558edbd0a71','validate':'001c754a3af7183e8806d368ccd953fdbcbe9d051b4f9b1b804962620652cb29','test':'9cd048110076a22693f73e4813bae21a66bfb366b93cfc2641566896fe196726'}
def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--data-dir',required=True); args=parser.parse_args()
    root=Path(args.data_dir); root.mkdir(parents=True,exist_ok=True)
    for split,expected in CHECKSUMS.items():
        p=root/f'{split}.json'
        if not p.exists():
            temporary=p.with_suffix('.partial')
            urllib.request.urlretrieve(f'https://huggingface.co/datasets/danfperam/castillo/resolve/{REVISION}/sanitized/sanitized_{split}.json',temporary)
            temporary.rename(p)
        h=hashlib.sha256()
        with p.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''): h.update(chunk)
        if h.hexdigest()!=expected: raise ValueError(f'Checksum mismatch: {p}')
        print(f'{split}: verified {p.stat().st_size} bytes',flush=True)
if __name__=='__main__': main()
