"""Tests for live video coding + packet loss. Run: python -m experiments.tests.test_video"""
from __future__ import annotations

import numpy as np

from experiments.common import REPO
from experiments.compression.stills import luma709, psnr
from experiments.compression.video import EncCfg, Source, encode_ts, run_condition, transmit_ts
from experiments.network.ge_loss import loss_mask, realised_stats

SRC = Source(["-t", "6", "-i", str(REPO / "video.mp4")], 1280, 720, 180, 30.0)
WANT = set(range(0, 180, 10))


def test_ge_statistics():
    for p, b in ((0.02, 1), (0.05, 5), (0.2, 5)):
        st = realised_stats(loss_mask(1_000_000, p, b, seed=1))
        assert abs(st["loss_realised"] / p - 1) < 0.1, (p, b, st)
        assert abs(st["burst_realised"] / (1 / (1 - p) if b == 1 else b) - 1) < 0.1, (p, b, st)
    assert np.array_equal(loss_mask(1000, 0.1, 5, 3), loss_mask(1000, 0.1, 5, 3))


def test_es_lossless_and_rate():
    ref = run_condition(SRC, EncCfg("h264", 4000), WANT)
    for codec in ("h264", "h265", "av1"):
        t = run_condition(SRC, EncCfg(codec, 1000), WANT)
        assert set(t.frames) == WANT and all(f.shape == (720, 1280, 3) for f in t.frames.values())
        assert abs(t.stats["kbps_achieved"] / 1000 - 1) < 0.15, (codec, t.stats)
        q = np.mean([psnr(luma709(ref.frames[i]), luma709(t.frames[i])) for i in WANT])
        assert q > 28, (codec, q)
    lad = run_condition(SRC, EncCfg("h264", 250, height=360), WANT)
    assert all(f.shape == (720, 1280, 3) for f in lad.frames.values())


def test_ts_loss_mapping():
    clean = run_condition(SRC, EncCfg("h264", 1000), WANT, transmit=True)
    es = run_condition(SRC, EncCfg("h264", 1000), WANT)
    assert clean.stats["frozen_frac"] == 0 and clean.stats["decoded_frames"] == 180
    for i in WANT:  # TS path without loss == ES path (deterministic single-threaded encoders)
        assert np.array_equal(clean.frames[i], es.frames[i]), i
    lossy = run_condition(SRC, EncCfg("h264", 1000), WANT, loss_p=0.2, burst=5, seed=0, transmit=True)
    assert lossy.stats["frozen_frac"] > 0 and 0.12 < lossy.stats["loss_realised"] < 0.3, lossy.stats
    d = np.mean([psnr(luma709(es.frames[i]), luma709(lossy.frames[i])) for i in WANT])
    assert d < np.inf


def test_encode_cache_equivalence():
    """E3 caches one TS per EncCfg: valid only if encoding is bit-exact and transmission is pure."""
    for cfg in (EncCfg("h264", 1000), EncCfg("h265", 1000), EncCfg("h264", 1000, intra_refresh=True)):
        a, b = encode_ts(SRC, cfg), encode_ts(SRC, cfg)
        assert a.ts == b.ts and a.pts0 == b.pts0, cfg
        fresh = run_condition(SRC, cfg, WANT, loss_p=0.05, burst=5, seed=3, transmit=True)
        for _ in range(2):  # reuse of the same cached object
            t = transmit_ts(a, SRC, cfg, WANT, loss_p=0.05, burst=5, seed=3)
            assert {k: v for k, v in t.stats.items() if k != "encode_fps"} == \
                   {k: v for k, v in fresh.stats.items() if k != "encode_fps"}, cfg
            assert all(np.array_equal(t.frames[i], fresh.frames[i]) for i in WANT), cfg


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
