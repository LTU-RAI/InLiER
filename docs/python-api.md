# 🐍 Python API

← back to the [README](../README.md)

InLiER is usable as a plain library — no dataset loader, no CLI, nothing on
disk. You hand `InLiER.encode()` an `(N, 3)` float32 point cloud in the sensor
frame and get back keypoints and their tokens; `InLiER_Matcher` holds the
database and runs the three stages over those tokens: MINT for a
rotation-invariant shortlist, BEAM for yaw estimation and reranking, and
Verify for the 6-DoF pose. The example below walks through all of it once.

```python
import numpy as np
from inlier import InLiER, InLiER_Matcher, InLiER_Config, VerifyConfig

encoder = InLiER(InLiER_Config())          # defaults match config/default.yaml
matcher = InLiER_Matcher(verify_config=VerifyConfig())

# Build a database: one entry per scan (points are (N, 3) float32, sensor frame).
# Verification needs the keypoints too, so keep them alongside the matcher.
db_keypoints, db_tokens = [], []
for i, scan in enumerate(database_scans):
    keypoints, tokens = encoder.encode(scan, verbose=False)
    db_keypoints.append(keypoints)
    db_tokens.append(tokens)
    matcher.add(i, tokens)
matcher.finalize()

# Query it
q_keypoints, q_tokens = encoder.encode(query_scan, verbose=False)

s1 = matcher.shortlist(q_tokens, topk=100)          # MINT  — rotation-invariant
s2 = matcher.beam_score(q_tokens, s1.ids, topk=20)  # BEAM  — yaw + reranking

best, shift = s2.ids[0], s2.best_shifts[0]
result = matcher.verify(                            # token-guided 6-DoF pose
    q_tokens, q_keypoints,
    db_tokens[best], db_keypoints[best],
    azimuth_shift=shift,                            # or config=VerifyConfig(...)
)
if result.success:
    print(result.T_sensor)   # p_db = T_sensor @ p_query
```

## A growing database

`add()` may be called after `finalize()`. The next `finalize()` appends only
the scans added since the last one, so a database can grow one scan at a time
without rebuilding — which is what streaming loop-closure detection needs:

```python
matcher.reserve(len(stream))            # optional: keeps per-frame cost flat

for t, scan in enumerate(stream):
    keypoints, tokens = encoder.encode(scan, verbose=False)
    if t > exclusion_window:
        # search only frames older than the window, never the recent ones
        s1 = matcher.shortlist(tokens, topk=100,
                               max_db_index=t - exclusion_window)
        ...
    matcher.add(t, tokens)
```

`max_db_index` is an **exclusive bound in insertion order**, not a database ID,
and it is applied inside the scoring loop. A bounded search returns exactly
what an unbounded search over a database built from that prefix would return —
including how `topk_pct` resolves, which is relative to the bounded count.
Filtering the results afterwards instead would silently cost recall whenever
the excluded frames crowd out the top-k.

To load a configuration file instead of the dataclass defaults:

```python
from inlier.config import load, resolve

cfg = resolve(load("config/default.yaml"))
encoder = InLiER(cfg.inlier)
matcher = InLiER_Matcher(cfg.inlier, cfg.shortlist, cfg.beam)
```

See [Configuration](configuration.md) for what the individual parameters do.

Imports are lazy: `import inlier` alone loads neither the compiled extension nor
`small_gicp`, so setting `INLIER_FORCE_PYTHON=1` before the first attribute
access still selects the backend — see [C++ Core](cpp-core.md).

## Building blocks

A front end that finds its own keypoints (a tracker, a map), or compares scans
outside a matcher, uses the encoder's and the matcher's pieces directly. They
are exported at the top level next to the classes:

| function | what it does |
|---|---|
| `align_ground(plane_normal, plane_point)` | the 4×4 `T_ground` (normal onto +Z, ground at z = 0), from the active backend |
| `classify_shape(covs, valid, n_classes)` | shape classes (and linearity / planarity / scatter) from neighbourhood covariances: the second half of the encoder's shape PCA |
| `tokenize_with_classes(keypoints, shape_class, config)` | keypoint-mode tokens with the shape classes given instead of found by PCA |
| `pack_token_ids`, `unpack_token_ids` | the mixed-radix token codec |
| `bin_radial`, `bin_azimuth` | the range and azimuth bins |
| `mint_vector(token_id, config)` | the compact MINT descriptor: token counts over (range, shape), `(N_r·N_s,)` |
| `mint_l1(q, d, eps=1e-9)` | MINT's `l1_intersection` score, row by row on 2-D inputs, a float for two vectors |

```python
import inlier
from inlier import InLiER_Config, InLiER_Keypoints

cfg = InLiER_Config()
T_ground = inlier.align_ground(plane_normal, plane_point)
kp = InLiER_Keypoints(p=p_sensor, T_ground=T_ground)        # your own keypoints, sensor frame
shape_class, _ = inlier.classify_shape(covs, valid, cfg.N_s) # your own (K, 3, 3) covariances
tokens = inlier.tokenize_with_classes(kp, shape_class, cfg)

v = inlier.mint_vector(tokens.token_id, cfg)
inlier.mint_l1(v, other_v)                                   # 1.0 for identical distributions
```

Given the classes the encoder's own shape PCA finds, `tokenize_with_classes` returns
the encoder's keypoint-mode tokens bit for bit (`tests/test_public_api.py`).
`mint_l1` does not prune a pair to their shared height rows, as
`InLiER_Matcher.shortlist` does before scoring.
