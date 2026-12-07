"""MINT, InLiER's shortlist stage, on single descriptors.

``InLiER_Matcher.shortlist`` scores a query against its whole database. These score
descriptors directly, for callers that compare scans outside a matcher: keyframe
selection (opt-key's MSA) or a server's affinity between robots.

``mint_vector`` is the compact MINT descriptor of a scan: its tokens counted over
(range, shape), height and azimuth collapsed. ``mint_l1`` is MINT's
``l1_intersection`` score (the default ``shortlist.mint_scoring``). The matcher also
prunes each pair to their shared height rows first; these do not.
"""
from __future__ import annotations

from typing import Union

import numpy as np

from inlier.core.Dataclasses import InLiER_Config
from inlier.core.reference.InLiER_Matcher import InLiER_Matcher as _RefMatcher

__all__ = ["mint_vector", "mint_l1"]


def mint_vector(token_id: np.ndarray, config: InLiER_Config) -> np.ndarray:
    """(N_r * N_s,) float64 token counts over (range bin, shape bin): the compact MINT descriptor.

    Counts, not normalised: ``mint_l1`` normalises itself.
    """
    Nh, Nr = int(config.N_h), int(config.N_r)
    Ns, Na = int(max(1, config.N_s)), int(max(1, config.N_a))
    hist = _RefMatcher._tokens_to_hist(np.asarray(token_id), Na, Nh * Nr * Ns, Nh, Nr * Ns)
    return hist.sum(axis=0).astype(np.float64)


def mint_l1(q: np.ndarray, d: np.ndarray, eps: float = 1e-9) -> Union[float, np.ndarray]:
    """MINT's score, ``sum(min(q / |q|_1, d / |d|_1))``: 1 for identical distributions.

    Row by row on 2-D inputs (``(n, D)`` against ``(n, D)``, or one row against
    ``(n, D)``), returning ``(n,)``; a float for two 1-D inputs.
    """
    s = _RefMatcher._mint_l1_intersection(np.atleast_2d(q), np.atleast_2d(d), eps)
    return float(s[0]) if np.ndim(q) == 1 and np.ndim(d) == 1 else s
