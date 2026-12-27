"""Candidate shared planner/loss for a fresh-initialization study, not a trainer.
No metric-based selection; no labels in the teacher-only branch.
"""
import random

import torch
from torch.nn import functional as F

from cpu_sentiment.repr_model import distill_loss
from cpu_sentiment.repr_train import schedule
from cpu_sentiment.scratch_plus import batches

SEEDS = (503, 509, 521)
ARMS = ('replay', 'edit', 'anneal')
PER_PASS = 690
EXTRA = 12


def paired_pass(gold, lengths, seed, epoch):
    """All eligible labeled rows once. Add 12 views, matched to batch width rank.

    Each clean/edit pair has a stable index in `lengths`. Rotate a fixed
    permutation across seven passes; no pair is repeated within one pass.
    """
    if seed not in SEEDS or type(epoch) is not int or not 1 <= epoch <= 7:
        raise ValueError('invalid seed or pass')
    if len(gold) != 66215 or len(lengths) != 8534 or any(not 3 <= n <= 64 for n in lengths):
        raise ValueError('wrong roster')
    main = batches(gold, 96, seed*10000+epoch)
    if len(main) != PER_PASS:
        raise ValueError('wrong update count')
    pool = list(range(len(lengths)))
    random.Random(100000*seed+13).shuffle(pool)
    k = PER_PASS*EXTRA
    views = [pool[i % len(pool)] for i in range((epoch-1)*k, epoch*k)]
    views.sort(key=lengths.__getitem__)
    by_width = sorted(range(len(main)), key=lambda j: max(len(gold[i][0]) for i in main[j]))
    matched = [None]*len(main)
    for j,b in enumerate(by_width):
        matched[b] = views[j*EXTRA:(j+1)*EXTRA]
    return list(zip(main,matched))


def objective(student, middle, last, mask, head, gold, teacher, contextual, lexical, cfg, arm, step):
    """Expanded phase only. Gold has shape [n_primary], not [n_primary+12].

    lexical is a scalar cosine loss with a fixed-count random vocabulary draw.
    Teacher targets are recomputed on edited inputs. No CE for auxiliary rows.
    """
    if arm not in ARMS or type(step) is not int or not 0 <= step < 7*PER_PASS:
        raise ValueError('invalid arm or step')
    n = len(gold)
    if gold.ndim != 1 or gold.dtype != torch.long or not 0 < n <= 96 or student.shape != (n + EXTRA, 2):
        raise ValueError('gold and teacher-only boundary')
    if teacher.shape != student.shape or mask.shape[0] != len(student) or contextual.shape[:2] != mask.shape:
        raise ValueError('teacher alignment')
    if teacher.requires_grad or contextual.requires_grad or lexical.ndim != 0:
        raise ValueError('targets must be detached and lexical must be scalar')
    weight = 1.0 if arm != 'anneal' else 1.0-step/(7*PER_PASS-1)
    k = cfg['logit_weight'] * weight
    ce = F.cross_entropy(student[:n],gold,label_smoothing=cfg['smoothing'])
    primary = (1-k)*ce + k*distill_loss(student[:n],teacher[:n],cfg)
    auxiliary = distill_loss(student[n:],teacher[n:],cfg)
    features = head(middle,last,contextual,mask) + .36*lexical
    # Fixed auxiliary task ratio; do not inflate it on the short tail batch.
    loss = primary + weight*(EXTRA/96*auxiliary + schedule(1+step//PER_PASS,'expanded',cfg)*features)
    if not bool(torch.isfinite(loss)):
        raise ValueError('nonfinite loss')
    return loss
