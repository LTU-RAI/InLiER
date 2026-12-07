"""Token building blocks, for keypoints and shape classes found outside the encoder.

``InLiER.encode`` goes from a point cloud to tokens in one call. A front end with
keypoints of its own (a tracker, a map) and their neighbourhood covariances builds
the same tokens from these pieces::

    T_ground = align_ground(plane_normal, plane_point)
    keypoints = InLiER_Keypoints(p=p_sensor, T_ground=T_ground)
    shape_class, _ = classify_shape(covs, valid, config.N_s)
    tokens = tokenize_with_classes(keypoints, shape_class, config)

``tokenize_with_classes`` gives the encoder's keypoint-mode tokens when handed the
classes its own shape PCA finds (``tests/test_public_api.py``).

The packing, binning and classification functions are the reference
implementation's own (``inlier.core.reference.InLiER``), exposed under public names.
"""
from __future__ import annotations

import importlib

import numpy as np

from inlier.core.Dataclasses import InLiER_Config, InLiER_Keypoints, InLiER_Tokens
from inlier.core.reference.InLiER import InLiER as _Ref

__all__ = ["pack_token_ids", "unpack_token_ids", "bin_radial", "bin_azimuth", "classify_shape",
           "align_ground", "tokenize_with_classes"]

pack_token_ids = _Ref.pack_token_ids
unpack_token_ids = _Ref.unpack_token_ids
bin_radial = _Ref._bin_radial
bin_azimuth = _Ref._bin_azimuth
classify_shape = _Ref.classify_shape


def align_ground(plane_normal: np.ndarray, plane_point: np.ndarray) -> np.ndarray:
    """(4, 4) ``T_ground``: rotates ``plane_normal`` onto +Z and puts the ground at z = 0.

    Computed by the active backend, as the encoder computes its own ``T_ground``: the
    C++ core when it is built, the numpy reference otherwise (``INLIER_FORCE_PYTHON=1``).
    """
    n = np.asarray(plane_normal, dtype=np.float64)
    p = np.asarray(plane_point, dtype=np.float64)
    enc = importlib.import_module("inlier.core.InLiER")    # reads INLIER_FORCE_PYTHON once
    if enc._BACKEND == "cpp":
        return np.asarray(enc._ip.align_ground(n, p), dtype=np.float64)
    # _align_ground only reaches the static _rodrigues through self, so the class stands in
    _, R, t = _Ref._align_ground(_Ref, np.zeros((0, 3)), n, p)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def tokenize_with_classes(keypoints: InLiER_Keypoints, shape_class: np.ndarray,
                          config: InLiER_Config) -> InLiER_Tokens:
    """One token per keypoint, with its shape class given instead of found by PCA.

    The encoder's keypoint-mode ``tokenize``: height, range and azimuth bins of
    ``keypoints.p_aligned``, and ``shape_class`` (K,) as the shape bin (clipped to
    ``[0, N_s)``; ignored when ``N_s`` is 1).
    """
    cfg = config
    Nh, Nr = int(cfg.N_h), int(cfg.N_r)
    Ns, Na = int(max(1, cfg.N_s)), int(max(1, cfg.N_a))
    pa = keypoints.p_aligned
    if pa.shape[0] == 0:
        return _Ref._empty_tokens()

    z_edges = np.linspace(cfg.z_min, cfg.z_max, Nh + 1)
    z = np.clip(pa[:, 2], cfg.z_min, cfg.z_max)
    hb = np.clip(np.searchsorted(z_edges[1:], z, side="right").astype(np.int16), 0, Nh - 1)

    xa, ya = pa[:, 0], pa[:, 1]
    r = np.sqrt(xa * xa + ya * ya).astype(np.float32)
    rb = bin_radial(r, float(min(cfg.r_max, cfg.xy_max)), Nr).astype(np.int16)
    ab = bin_azimuth(np.arctan2(ya, xa), Na).astype(np.int16)
    sb = (np.clip(np.asarray(shape_class).astype(np.int16), 0, Ns - 1) if Ns > 1
          else np.zeros(pa.shape[0], dtype=np.int16))

    dtype = np.uint64 if Nh * Nr * Ns * Na > np.iinfo(np.uint32).max else np.uint32
    return InLiER_Tokens(token_id=pack_token_ids(hb, rb, sb, ab, Nr, Ns, Na, dtype=dtype))
