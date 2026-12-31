from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field


@dataclass
class Fused[K: Hashable]:
    key: K
    score: float
    ranks: dict[str, int] = field(default_factory=dict)


def reciprocal_rank_fusion[K: Hashable](
    rankings: dict[str, Sequence[K]], k: int = 60, weights: dict[str, float] | None = None
) -> list[Fused[K]]:
    """Fuse ranked lists: score(d) = sum over lists of w_list / (k + rank), rank starting at 1.

    Ties are broken by best single rank, then by first appearance, so the output is deterministic.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    fused: dict[K, Fused[K]] = {}
    order: dict[K, int] = {}
    for name, ranking in rankings.items():
        seen: set[K] = set()
        for rank, key in enumerate(ranking, start=1):
            if key in seen:
                continue
            seen.add(key)
            item = fused.setdefault(key, Fused(key, 0.0))
            order.setdefault(key, len(order))
            item.score += (weights or {}).get(name, 1.0) / (k + rank)
            item.ranks[name] = rank
    return sorted(fused.values(), key=lambda f: (-f.score, min(f.ranks.values()), order[f.key]))
