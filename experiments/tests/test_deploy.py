"""E4 deployment tests (CPU). Run: python -m experiments.tests.test_deploy"""
from __future__ import annotations

import json
import time

import numpy as np

from experiments.deploy.latency import N_TIMED, is_idle, time_engine
from experiments.deploy.outline import LEVELS, OutlineLevel
from spectrum_live.inference.outline import simplify_polygon, to_wire
from experiments.eval.infer import Pred


def _circ(r=100.0, c=(320, 240), n=1000):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)], 1).astype(np.float64)


def test_outline_level():
    circ, sq = _circ(), np.array([[10, 10], [100, 10], [100, 100], [10, 100]], np.float64)
    pred = Pred(boxes=np.zeros((3, 4)), scores=np.array([0.9, 0.1, 0.8]),
                classes=np.zeros(3, int), polygons=[circ, sq, None])
    h, w = 480, 640

    o0 = OutlineLevel(*LEVELS["eps0"])
    out = o0(pred, h, w)
    assert len(out) == 3 and out[2] is None                      # length + None preserved
    wire_circ = to_wire(simplify_polygon(circ, 0.0, LEVELS["eps0"][1]), w, h)
    assert np.asarray(out[0]).tolist() == [list(map(float, p)) for p in wire_circ]

    od = OutlineLevel(*LEVELS["deployed"])
    outd = od(pred, h, w)
    assert all(p is None or len(p) <= 48 for p in outd)

    # payload counts only conf >= 0.25 detections -> the circle only
    expected = len(json.dumps([wire_circ]).encode())
    assert o0.bytes[-1] == expected, (o0.bytes[-1], expected)

    rows = {r["metric"]: r["value"] for r in o0.rows(jpeg_bytes_mean=5000.0)}
    assert rows["payload_bytes_per_frame"] == expected
    assert rows["instances_per_frame@0.25"] == 1.0
    assert abs(rows["outline_CR_vs_jpeg_q70"] - 5000.0 / expected) < 1e-9
    assert rows["jpeg_q70_bytes_per_frame"] == 5000.0


def test_time_engine():
    class Dummy:
        def infer(self, im):
            time.sleep(0.002)
            return []

    res = time_engine(Dummy(), [np.zeros((8, 8, 3), np.uint8)], "cpu")
    med = res["latency_ms_median"]
    assert 2.0 <= med <= 3.5, med
    assert res["n_timed"] == N_TIMED == 500 and res["n_warmup"] == 50
    # throughput ~ 1000/median (ms -> fps); sync+loop overhead within 20%
    assert abs(res["throughput_fps"] * med - 1000.0) / 1000.0 < 0.2, res["throughput_fps"]


def test_is_idle_reports_queue():
    idle, why = is_idle()
    assert idle is False and "queue" in why.lower(), (idle, why)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
