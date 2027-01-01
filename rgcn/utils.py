"""A directed multigraph per target time. All times below are in dataset steps."""
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Window:
    nodes: Tensor       # local -> global entity id, exactly V_T
    src: Tensor
    rel: Tensor
    dst: Tensor
    lag: Tensor         # T - t, in [1, L]
    position: Tensor    # t - (T - L), in [0, L-1]


def build_window(events: Tensor, target: int, length: int) -> Window:
    """Retain repeated directed events and gaps; never add synthetic inverse edges."""
    if length < 1 or events.ndim != 2 or events.shape[1] != 4:
        raise ValueError("Expected a positive window length and [E, 4] events")
    age = target - events[:, 3]
    selected = (age > 0) & (age <= length)
    s, r, o, t = events[selected].unbind(1)
    nodes, local = torch.unique(torch.stack((s, o)), sorted=True, return_inverse=True)
    return Window(nodes, local[0], r, local[1], target - t, t - (target - length))


def pair_targets(events: Tensor, n_relations: int) -> tuple[Tensor, Tensor, Tensor]:
    """One row per ordered pair in a single snapshot. Counts preserve eval multiplicity."""
    pairs, rows = torch.unique(events[:, [0, 2]], dim=0, return_inverse=True)
    counts = torch.bincount(rows * n_relations + events[:, 1],
                            minlength=len(pairs) * n_relations).view(-1, n_relations)
    return pairs, (counts > 0).float(), counts


def filtered_ranks(logits: Tensor, counts: Tensor) -> Tensor:
    """Rank each fact against negatives of the same (s, o, T). Use midranks for ties."""
    rows, rels = counts.nonzero(as_tuple=True)
    target = logits[rows, rels, None]
    negatives = logits.masked_fill(counts.bool(), -torch.inf)[rows]
    ranks = 1 + (negatives > target).sum(1) + 0.5 * (negatives == target).sum(1)
    return torch.repeat_interleave(ranks, counts[rows, rels])
