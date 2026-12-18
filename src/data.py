import json, random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .config import FEATURES, TRAIN_BATCH, EVAL_BATCH, NUM_WORKERS

class AblationFireData(Dataset):
    def __init__(self, root, split, retained, augment=False):
        root = Path(root)
        cfg = json.loads((root / 'processing_config.json').read_text())

        self.features = cfg['features']
        assert self.features == FEATURES, 'Unexpected feature order'

        self.stats = cfg['normalization']

        self.X, self.y, self.mask = [np.load(root/'processed'/f'{p}_{split}.npy', 
                                             mmap_mode='r') for p in ('X','y','mask')]
        
        self.keep_indices = [self.features.index(f) for f in retained]

        self.augment = augment

    def __len__(self): return len(self.X)
    
    def __getitem__(self, idx):
        X, y, m = self.X[idx].copy(), self.y[idx].copy(), self.mask[idx].copy()

        TH, FIRE = self.features.index('th'), self.features.index('PrevFireMask')

        STATS = self.stats

        # Reproduce baseline raw 12ch left-right / up-down flip augmentation.
        missing = (X[TH] == 0)

        deg = X[TH] * STATS['th']['std'] + STATS['th']['mean']

        if self.augment:
            if random.random() < 0.5:
                X, y, m, deg, missing = (a[..., ::-1].copy()
                                           for a in (X, y, m, deg, missing))
                deg = (360 - deg) % 360

            if random.random() < 0.5:
                X, y, m, deg, missing = (a[..., ::-1, :].copy()
                                           for a in (X, y, m, deg, missing))
                deg = (180 - deg) % 360

            X[TH] = np.where(missing, 0,
                             (deg - STATS['th']['mean']) / STATS['th']['std'])

        # Preserve original previous-fire labels for metric masking ONLY.
        # The model never receives this channel in without_PrevFireMask.
        prev_for_metrics = X[FIRE:FIRE+1].copy()
        input_x = np.ascontiguousarray(X[self.keep_indices], dtype=np.float32)
        
        return (torch.from_numpy(input_x), torch.from_numpy(y),
                torch.from_numpy(m), torch.from_numpy(prev_for_metrics))


def loader(root, split, retained, train=False):
    return DataLoader(AblationFireData(root, split, retained, train), batch_size=TRAIN_BATCH if train else EVAL_BATCH, shuffle=train, num_workers=NUM_WORKERS)
