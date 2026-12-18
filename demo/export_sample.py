import argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(); p.add_argument('--processed',required=True); p.add_argument('--index',type=int,default=1062); p.add_argument('--output',default='demo/sample.npz'); a=p.parse_args()
root=Path(a.processed); out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
np.savez_compressed(out,**{k:np.load(root/f'{k}_test.npy',mmap_mode='r')[a.index] for k in ('X','y','mask')})
print(out)
