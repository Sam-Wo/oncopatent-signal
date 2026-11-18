"""Contrastive fine-tuning on (citing, cited) pairs with MultipleNegativesRankingLoss.

A small explicit training loop around sentence-transformers' MNRL loss (the HF Trainer path needs
`datasets` + `accelerate`, which are not dependencies). Batches never contain the same family
twice, so in-batch negatives are never accidental positives.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np

log = logging.getLogger(__name__)


def no_duplicate_batches(examples: list[tuple], batch_size: int, seed: int) -> list[list[int]]:
    """Shuffle, then greedily fill batches so no family id appears twice within a batch.

    Same result as repeated passes over the shuffled list (pass k fills batch k with every remaining
    example that still fits), computed in one pass: each example goes to the earliest batch that is
    not full and shares no id with it. Full batches are skipped with a path-compressed pointer, so the
    work is ~linear (plus one step per batch that already holds one of the example's ids)."""
    rng = np.random.default_rng(seed)
    batches: list[list[int]] = []
    batch_ids: list[set] = []
    skip: list[int] = [0]  # skip[k] == k: batch k open (k == len(batches): the next new batch)

    def first_open(k: int) -> int:
        root = k
        while skip[root] != root:
            root = skip[root]
        while skip[k] != root:  # path compression
            skip[k], k = root, skip[k]
        return root

    for i in rng.permutation(len(examples)):
        ids = {x for x in examples[i] if x is not None}
        k = first_open(0)
        while k < len(batches) and not ids.isdisjoint(batch_ids[k]):
            k = first_open(k + 1)
        if k == len(batches):
            batches.append([])
            batch_ids.append(set())
            skip.append(len(skip))
        batches[k].append(int(i))
        batch_ids[k] |= ids
        if len(batches[k]) >= batch_size:
            skip[k] = k + 1
    return batches


def finetune(
    model,
    examples: list[tuple[str, str, str | None]],
    text_of: dict[str, str],
    *,
    epochs: int = 1,
    batch_size: int = 32,
    lr: float = 2e-5,
    warmup_fraction: float = 0.1,
    scale: float = 20.0,
    seed: int = 42,
    max_minutes: float | None = None,
    amp: bool = True,
) -> dict:
    """Train `model` in place on (anchor, positive, hard_negative|None) family-id triples."""
    import torch
    from sentence_transformers import losses
    from transformers import get_linear_schedule_with_warmup

    use_neg = all(e[2] is not None for e in examples)
    if not use_neg:  # keep batches rectangular: drop the column if any triple lacks a negative
        examples = [(a, p, None) for a, p, _ in examples]
    loss_fn = losses.MultipleNegativesRankingLoss(model, scale=scale)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    plan = [no_duplicate_batches(examples, batch_size, seed + ep) for ep in range(epochs)]
    total = sum(len(b) for b in plan)
    sched = get_linear_schedule_with_warmup(opt, math.ceil(warmup_fraction * total), total)
    device = model.device
    use_amp = bool(amp and device.type == "cuda")  # bf16 autocast on GPU (needed for bert-for-patents at batch 64)
    model.train()
    t0 = time.time()
    curve: list[float] = []
    step = 0
    stopped_early = False
    for batches in plan:
        running = []
        for b in batches:
            cols = [[text_of[examples[i][0]] for i in b], [text_of[examples[i][1]] for i in b]]
            if use_neg:
                cols.append([text_of[examples[i][2]] for i in b])
            feats = []
            for col in cols:
                tok = model.tokenize(col)
                feats.append({k: v.to(device) for k, v in tok.items()})
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = loss_fn(feats, None)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            running.append(float(loss.detach()))
            step += 1
            if step % max(1, total // 10) == 0:
                curve.append(float(np.mean(running[-max(1, total // 10):])))
                log.info("  step %d/%d loss %.3f (%.0fs)", step, total, curve[-1], time.time() - t0)
            if max_minutes and (time.time() - t0) > 60 * max_minutes:
                stopped_early = True
                log.warning("fine-tune time budget (%.0f min) reached at step %d/%d", max_minutes, step, total)
                break
        if stopped_early:
            break
    model.eval()
    return {"n_examples": len(examples), "hard_negatives_used": use_neg, "epochs": epochs, "steps": step,
            "planned_steps": total, "batch_size": batch_size, "lr": lr, "loss_curve": curve,
            "seconds": round(time.time() - t0, 1), "stopped_early": stopped_early}
