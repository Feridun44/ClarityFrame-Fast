"""Collect only local CC0/CC BY camera frames, independent of evaluation IDs."""
import json
from pathlib import Path
import numpy as np
from hizli.v2_real import ROOT as OLD, TRAIN, TEST, moving

ROOT = Path('veri/v2koru')
SOURCES = TRAIN+(7,21,22,23,24,26,27,28,29,31)
RESERVED = TEST+(17,18,19)


def collect():
    ROOT.mkdir(exist_ok=True,parents=True)
    assert not set(SOURCES).intersection(RESERVED)
    manifest = {}
    for k in SOURCES:
        directory = 'veri' if k<21 else 'veri/ham4k'
        entry = json.loads(Path(directory,'kaynaklar.json').read_text())[f'v{k:02}.webm']
        assert entry['lisans'] in ('CC0','CC BY 3.0','CC BY 4.0')
        manifest[k] = entry
        dst = ROOT/f'train{k}.npy'
        if dst.exists():
            continue
        if k in TRAIN:
            with np.load(OLD/f'real{k}.npz') as data:
                low = data['low']
        else:
            low = moving(k)[0]
        np.save(dst,low)
        print(k,low.shape,flush=True)
    (ROOT/'sources.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':
    collect()
