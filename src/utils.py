import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import average_precision_score, precision_recall_curve
from .config import POS_WEIGHT, DICE_WEIGHT

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def model_loss(logits, y, mask):
    z, t = logits[mask], y[mask]
    if t.numel() == 0: return logits.sum() * 0
    loss = F.binary_cross_entropy_with_logits(z, t,
                                               pos_weight=z.new_tensor(POS_WEIGHT))
    if DICE_WEIGHT:
        p = torch.sigmoid(z)
        loss += DICE_WEIGHT * (1 - (2 * (p*t).sum() + 1) / (p.sum() + t.sum() + 1))
    return loss


@torch.no_grad()
def collect_predictions(model, loader):
    DEVICE = next(model.parameters()).device
    model.eval()
    probabilities, targets, new_flags = [], [], []
    for X, y, m, prev in loader:
        pred = torch.sigmoid(model(X.to(DEVICE))).cpu()
        valid = m.bool() & ((prev == 0) | (prev == 1))
        probabilities.append(pred[valid].numpy())
        targets.append((y[valid] == 1).numpy())
        new_flags.append((prev[valid] == 0).numpy())
    return (np.concatenate(probabilities), np.concatenate(targets),
            np.concatenate(new_flags))


def score_ap(pred, true, new):
    return {'AP': float(average_precision_score(true, pred)),
            'New-fire AP': float(average_precision_score(true[new], pred[new]))}


def optimal_f1_threshold(pred, true):
    precision, recall, thresholds = precision_recall_curve(true, pred)
    f1 = 2*precision*recall / np.maximum(precision+recall, 1e-9)
    i = int(np.argmax(f1[:-1]))
    return float(thresholds[i]), float(f1[i])


def binary_scores(pred, true, threshold):
    active = pred >= threshold
    tp = int((active & true).sum())
    fp = int((active & ~true).sum())
    fn = int((~active & true).sum())
    return {'Precision': tp/max(tp+fp,1), 'Recall': tp/max(tp+fn,1),
            'F1': 2*tp/max(2*tp+fp+fn,1), 'IoU': tp/max(tp+fp+fn,1)}