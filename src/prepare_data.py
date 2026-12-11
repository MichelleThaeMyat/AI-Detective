"""Prepare the official AwA2 class-attribute knowledge base (no images)."""
import argparse, json, pathlib, zipfile, urllib.request, io
import numpy as np

URL='https://cvml.ista.ac.at/AwA2/AwA2-base.zip'

def prepare(archive=None, out='datasets/animals.json'):
    # Read only the three required files, without extracting arbitrary archive paths.
    data=pathlib.Path(archive).read_bytes() if archive else urllib.request.urlopen(URL, timeout=90).read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        def read(name):
            matches=[n for n in z.namelist() if n.rsplit('/',1)[-1]==name]
            if len(matches)!=1: raise ValueError(f'Expected exactly one {name}')
            return z.read(matches[0]).decode('utf-8')
        def names(name):
            return [line.strip().split(maxsplit=1)[1].replace('+',' ') for line in read(name).splitlines() if line.strip()]
        animals=names('classes.txt'); attrs=names('predicates.txt')
        matrix=np.loadtxt(io.StringIO(read('predicate-matrix-binary.txt')),dtype=int)
    if matrix.shape!=(50,85) or len(animals)!=50 or len(attrs)!=85 or not np.isin(matrix,[0,1]).all():
        raise ValueError('Unexpected AwA2 dimensions or values')
    p=pathlib.Path(out); p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps({'animals':animals,'attributes':attrs,'matrix':matrix.tolist()},indent=2))
    print(f'Saved {p}: {matrix.shape}')

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--archive'); ap.add_argument('--out',default='datasets/animals.json'); a=ap.parse_args(); prepare(a.archive,a.out)
