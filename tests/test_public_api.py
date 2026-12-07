"""The public building blocks (``inlier.core.tokens``, ``inlier.core.mint``).

The contract: given the classes the encoder's shape PCA finds, ``tokenize_with_classes``
gives the encoder's keypoint-mode tokens bit for bit, and the codec, bins and MINT
functions equal the reference and C++ implementations they expose.
"""

from __future__ import annotations

import numpy as np
import pytest

import inlier
from inlier import _inlier_pybind as ip
from inlier import verbosity
from inlier.core import mint as mint_mod
from inlier.core import tokens as tok_mod
from inlier.core.Dataclasses import InLiER_Config, InLiER_Keypoints
from inlier.core.reference.InLiER import InLiER as RefInLiER
from inlier.core.reference.InLiER_Matcher import InLiER_Matcher as RefMatcher


@pytest.fixture(autouse=True)
def _quiet():
    verbosity.set_verbosity(verbosity.QUIET)
    yield
    verbosity.set_verbosity(verbosity.NORMAL)


def scene(rng: np.random.Generator) -> np.ndarray:
    """(N, 3) sensor-frame cloud, the sensor 1.7 m up: ground, poles, walls and clutter."""
    ground = np.c_[rng.uniform(-40, 40, (6000, 2)), np.full(6000, -1.7) + rng.normal(0, 0.02, 6000)]
    poles = np.concatenate([np.c_[np.full((150, 2), c) + rng.normal(0, 0.05, (150, 2)),
                                  rng.uniform(-1.7, 3.0, 150)] for c in rng.uniform(-30, 30, (12, 2))])
    walls = np.concatenate([np.c_[rng.uniform(-20, 20, 800), np.full(800, y) + rng.normal(0, 0.03, 800),
                                  rng.uniform(-1.7, 2.5, 800)] for y in (-15.0, 18.0)])
    clutter = rng.uniform([-30, -30, -1.7], [30, 30, 2.0], (1500, 3))
    return np.concatenate([ground, poles, walls, clutter])


def keypoints(rng, P, k=400) -> InLiER_Keypoints:
    p = P[rng.choice(len(P), k, replace=False)]
    return InLiER_Keypoints(p=p, T_ground=inlier.align_ground([0.0, 0.0, 1.0], [0.0, 0.0, -1.7]))


@pytest.mark.parametrize("n_s", [1, 3, 5, 7])
def test_tokenize_with_classes_is_the_encoders_keypoint_mode(rng, n_s):
    cfg = InLiER_Config(N_s=n_s)
    P = scene(rng)
    kp = keypoints(rng, P)
    expected = RefInLiER(cfg).tokenize_keypoints(P, kp, verbose=False)
    classes, _ = RefInLiER._compute_shape_pca(P, kp.p, radius=cfg.shape_radius,
                                              min_neighbors=cfg.shape_min_neighbors, n_classes=n_s)
    got = inlier.tokenize_with_classes(kp, classes, cfg)
    assert got.token_id.dtype == expected.token_id.dtype
    np.testing.assert_array_equal(got.token_id, expected.token_id)


def test_tokenize_with_classes_on_no_keypoints():
    kp = InLiER_Keypoints(p=np.zeros((0, 3)), T_ground=np.eye(4))
    assert inlier.tokenize_with_classes(kp, np.zeros(0), InLiER_Config()).token_id.shape == (0,)


@pytest.mark.parametrize("n_classes, line_z, line_x, plane_flat, wall, blob", [
    (3, 0, 0, 1, 1, 2),
    (5, 0, 1, 2, 3, 4),
    (7, 0, 2, 3, 5, 6),
])
def test_classify_shape_classes(n_classes, line_z, line_x, plane_flat, wall, blob):
    covs = np.stack([np.diag(d) for d in ([0.01, 0.01, 1.0],    # vertical line
                                         [1.0, 0.01, 0.01],    # horizontal line
                                         [1.0, 1.0, 0.01],     # flat plane (normal +z)
                                         [1.0, 0.01, 1.0],     # wall (normal +y)
                                         [1.0, 1.0, 1.0],      # scatter
                                         [0.01, 0.01, 1.0])])  # a line, but not valid
    valid = np.array([True, True, True, True, True, False])
    cls, lps = inlier.classify_shape(covs, valid, n_classes)
    assert cls.dtype == np.int16 and lps.shape == (6, 3)
    assert cls.tolist() == [line_z, line_x, plane_flat, wall, blob, blob]
    np.testing.assert_array_equal(lps[5], [0.0, 0.0, 1.0])


def test_classify_shape_with_no_valid_rows():
    cls, lps = inlier.classify_shape(np.ones((3, 3, 3)), np.zeros(3, dtype=bool), 7)
    assert cls.tolist() == [6, 6, 6]
    np.testing.assert_array_equal(lps[:, 2], 1.0)


def test_codec_and_bins_match_the_core(rng):
    Nr, Ns, Na = 20, 7, 16
    hb, rb = rng.integers(0, 8, 500), rng.integers(0, Nr, 500)
    sb, ab = rng.integers(0, Ns, 500), rng.integers(0, Na, 500)
    tid = inlier.pack_token_ids(hb, rb, sb, ab, Nr, Ns, Na)
    np.testing.assert_array_equal(tid, ip.pack_token_ids(hb, rb, sb, ab, 8, Nr, Ns, Na))  # core also takes N_h
    for mine, core in zip(inlier.unpack_token_ids(tid, Nr, Ns, Na), ip.unpack_token_ids(tid, Nr, Ns, Na)):
        np.testing.assert_array_equal(mine, core)
    np.testing.assert_array_equal(np.stack(inlier.unpack_token_ids(tid, Nr, Ns, Na)), np.stack([hb, rb, sb, ab]))

    r, theta = rng.uniform(0, 90, 1000), rng.uniform(-np.pi, np.pi, 1000)
    np.testing.assert_array_equal(inlier.bin_radial(r, 80.0, Nr), ip.bin_radial(r, 80.0, Nr))
    np.testing.assert_array_equal(inlier.bin_azimuth(theta, Na), ip.bin_azimuth(theta, Na))


def test_mint_vector_counts_range_and_shape_bins(rng):
    cfg = InLiER_Config()
    Nh, Nr, Ns, Na = cfg.N_h, cfg.N_r, cfg.N_s, cfg.N_a
    tid = inlier.pack_token_ids(rng.integers(0, Nh, 300), rng.integers(0, Nr, 300),
                                rng.integers(0, Ns, 300), rng.integers(0, Na, 300), Nr, Ns, Na)
    v = inlier.mint_vector(tid, cfg)
    _, rb, sb, _ = inlier.unpack_token_ids(tid, Nr, Ns, Na)
    assert v.dtype == np.float64 and v.shape == (Nr * Ns,)
    np.testing.assert_array_equal(v, np.bincount(rb * Ns + sb, minlength=Nr * Ns))
    np.testing.assert_array_equal(v, RefMatcher._tokens_to_hist(tid, Na, Nh * Nr * Ns, Nh, Nr * Ns).sum(axis=0))
    assert inlier.mint_vector(np.zeros(0, dtype=np.uint32), cfg).sum() == 0


def test_mint_l1_row_by_row(rng):
    Q, D = rng.integers(0, 50, (9, 140)).astype(float), rng.integers(0, 50, (9, 140)).astype(float)
    rows = inlier.mint_l1(Q, D)
    assert rows.shape == (9,)
    np.testing.assert_array_equal(rows, RefMatcher._mint_l1_intersection(Q, D, 1e-9))
    assert all(isinstance(inlier.mint_l1(q, d), float) for q, d in zip(Q, D))
    np.testing.assert_allclose([inlier.mint_l1(q, d) for q, d in zip(Q, D)], rows)
    np.testing.assert_allclose(inlier.mint_l1(Q[0], D), [inlier.mint_l1(Q[0], d) for d in D])  # one vs many
    assert inlier.mint_l1(Q[0], Q[0]) == pytest.approx(1.0)
    assert inlier.mint_l1(np.r_[1.0, 0.0], np.r_[0.0, 1.0]) == 0.0


@pytest.mark.parametrize("normal", [[0, 0, 1], [0, 0, -1], [0.1, -0.05, 1.0], [0.3, 0.2, 0.9]])
def test_align_ground_backends_agree(monkeypatch, normal):
    n, p = np.asarray(normal, dtype=float), np.array([0.4, -0.2, -1.7])
    T_cpp = inlier.align_ground(n, p)
    enc = __import__("inlier.core.InLiER", fromlist=["_BACKEND"])
    monkeypatch.setattr(enc, "_BACKEND", "python")
    T_np = inlier.align_ground(n, p)
    np.testing.assert_allclose(T_cpp, T_np, atol=1e-12)
    np.testing.assert_allclose(T_np[:3, :3] @ (n / np.linalg.norm(n)), [0, 0, 1], atol=1e-12)
    assert abs((T_np @ np.r_[p, 1.0])[2]) < 1e-12


def test_top_level_names_are_the_module_functions():
    assert inlier.mint_l1 is mint_mod.mint_l1 and inlier.mint_vector is mint_mod.mint_vector
    for name in tok_mod.__all__:
        assert getattr(inlier, name) is getattr(tok_mod, name)
