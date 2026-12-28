"""Marker gene panels of the four tissues from the scMapNet marker database, which is not redistributed (see DATA.md).

Needs pkg/provenance/marker_location.csv and pkg/provenance/ensemble_ID_transfer_new.csv. pkg/panel_rows.json holds the row numbers
of the marker genes of every cell type in marker_location.csv (first row below the header = 0).
Writes panel.csv (gene symbols) and prior.json (marker genes of each cell type)  -> pkg/data/MacParland, data/{lung,pancreas,pbmc}"""
import hashlib, io, json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / 'pkg'
OUT = {'liver': PKG / 'data/MacParland', **{t: ROOT / 'data' / t for t in ('lung', 'pancreas', 'pbmc')}}
SHA256 = {'marker_location.csv': '980bdf53a9e06c424082b5dbd6df379da575160a4266cf6e50231df35be3477a',             # with LF line ends
          'ensemble_ID_transfer_new.csv': '08719e9929548b00a7c0946004345894b6da16117e3a4d95a61a85098a409145'}


def read(name):
    b = (PKG / 'provenance' / name).read_bytes().replace(b'\r\n', b'\n')
    assert hashlib.sha256(b).hexdigest() == SHA256[name], f'{name} is not the version used in the paper (see DATA.md)'
    return pd.read_csv(io.BytesIO(b))


if __name__ == '__main__':
    ids = read('ensemble_ID_transfer_new.csv').dropna(subset=['SYMBOL', 'NCBI_Gene_ID']).drop_duplicates('NCBI_Gene_ID')
    genes = read('marker_location.csv')['id'].map(ids.set_index('NCBI_Gene_ID').SYMBOL)
    for tissue, rows in json.loads((PKG / 'panel_rows.json').read_text()).items():
        prior = {c: genes.iloc[r].tolist() for c, r in rows.items()}
        panel = sorted(set().union(*prior.values()))
        OUT[tissue].mkdir(parents=True, exist_ok=True)
        pd.DataFrame({'SYMBOL': panel}).to_csv(OUT[tissue] / 'panel.csv', index=False)
        (OUT[tissue] / 'prior.json').write_text(json.dumps(prior, indent=1))
        print(f'{tissue}: {len(panel)} genes, {len(prior)} cell types -> {OUT[tissue].relative_to(ROOT).as_posix()}')
