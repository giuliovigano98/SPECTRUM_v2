"""Still-image coding for E2a (PROTOCOL.md §5.2).

Codecs: JPEG (OpenCV/libjpeg-turbo, 4:2:0), H.264 intra (libx264), H.265 intra (libx265),
AV1 intra (libsvtav1). Video codecs encode a single frame in yuv420p, BT.709 limited range,
with an explicit colour matrix in both directions. Odd sizes are padded by edge
replication to even and cropped after decoding. The rate is measured on the
*elementary stream* (Annex-B H.264/H.265, AV1 OBU), i.e. without container overhead;
for JPEG on the complete file.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from experiments.common import WORK

JPEG_Q = [95, 90, 80, 70, 60, 50, 40, 30, 20, 10, 5]
X26X_CRF = [18, 23, 28, 33, 38, 43, 48, 51]
AV1_CRF = [20, 28, 36, 44, 52, 60, 63]

TO_YUV = "scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=bicubic,format=yuv420p"
TO_BGR = "scale=in_range=tv:out_range=pc:in_color_matrix=bt709:flags=bicubic,format=bgr24"

_ENC = {
    "h264": (["-c:v", "libx264", "-threads", "1", "-preset", "medium", "-x264-params", "keyint=1:log-level=error"], "h264", "-crf"),
    "h265": (["-c:v", "libx265", "-preset", "medium", "-x265-params", "keyint=1:pools=1:frame-threads=1:log-level=error"], "hevc", "-crf"),
    "av1": (["-c:v", "libsvtav1", "-preset", "8", "-svtav1-params", "keyint=1:lp=1"], "obu", "-crf"),
}


def still_conditions() -> list[dict]:
    out = [{"family": "jpeg", "level": f"q{q}", "codec": "jpeg", "param": q} for q in JPEG_Q]
    for codec in ("h264", "h265"):
        out += [{"family": codec, "level": f"crf{c}", "codec": codec, "param": c} for c in X26X_CRF]
    out += [{"family": "av1", "level": f"crf{c}", "codec": "av1", "param": c} for c in AV1_CRF]
    return out


def _pad_even(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.copyMakeBorder(img, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE)


def _run(cmd: list[str], data: bytes) -> bytes:
    p = subprocess.run(cmd, input=data, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:8])}... failed: {p.stderr.decode()[-500:]}")
    return p.stdout


BITSTREAM_CACHE = WORK / "e2a_bitstreams"


def _cache_key(codec: str, param: int, argv: list[str], padded: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(codec.encode())
    h.update(str(param).encode())
    h.update(json.dumps(argv).encode())
    h.update(np.asarray(padded.shape).tobytes())
    h.update(padded.tobytes())
    return h.hexdigest()[:32]


def _encode_cached(codec: str, param: int, argv: list[str], padded: np.ndarray) -> tuple[bytes, float]:
    """Encode to an elementary stream, or reuse the cached one (encoders are
    bit-exact; the sidecar keeps the original measured encode seconds)."""
    cdir = BITSTREAM_CACHE / codec
    key = _cache_key(codec, param, argv, padded)
    bin_p, json_p = cdir / f"{key}.bin", cdir / f"{key}.json"
    if bin_p.exists() and json_p.exists():
        return bin_p.read_bytes(), float(json.loads(json_p.read_text())["enc_s"])
    t0 = time.perf_counter()
    stream = _run(argv, padded.tobytes())
    enc_s = time.perf_counter() - t0
    cdir.mkdir(parents=True, exist_ok=True)
    tag = f"{os.getpid()}.{threading.get_ident()}"  # unique per thread: identical images may race
    tmp_b, tmp_j = cdir / f"{key}.bin.tmp.{tag}", cdir / f"{key}.json.tmp.{tag}"
    tmp_b.write_bytes(stream)
    os.replace(tmp_b, bin_p)
    tmp_j.write_text(json.dumps({"enc_s": enc_s}))
    os.replace(tmp_j, json_p)
    return stream, enc_s


def encode_decode(bgr: np.ndarray, codec: str, param: int) -> tuple[np.ndarray, int, float]:
    """Return (decoded BGR of the same size, compressed bytes, encode seconds)."""
    h, w = bgr.shape[:2]
    if codec == "jpeg":
        t0 = time.perf_counter()
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(param),
                                             cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420])
        enc_s = time.perf_counter() - t0
        assert ok
        dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return dec, int(buf.nbytes), enc_s
    args, fmt, qflag = _ENC[codec]
    padded = np.ascontiguousarray(_pad_even(bgr))
    H, W = padded.shape[:2]
    argv = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-i", "-",
            "-frames:v", "1", "-vf", TO_YUV, *args, qflag, str(param), "-f", fmt, "-"]
    stream, enc_s = _encode_cached(codec, param, argv, padded)
    raw = _run(["ffmpeg", "-v", "error", "-f", fmt, "-i", "-", "-frames:v", "1", "-vf", TO_BGR,
                "-f", "rawvideo", "-"], stream)
    assert len(raw) == H * W * 3, f"decoded size mismatch ({len(raw)} vs {H * W * 3})"
    dec = np.frombuffer(raw, np.uint8).reshape(H, W, 3)[:h, :w]
    return np.ascontiguousarray(dec), len(stream), enc_s


def luma709(bgr: np.ndarray) -> np.ndarray:
    b, g, r = [bgr[..., i].astype(np.float64) for i in range(3)]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def ssim(x: np.ndarray, y: np.ndarray) -> float:
    """SSIM (Wang et al., 2004): 11x11 Gaussian window, sigma 1.5, K1 0.01, K2 0.03, on [0, 255]."""
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)
    mx, my = g(x), g(y)
    sxx, syy, sxy = g(x * x) - mx * mx, g(y * y) - my * my, g(x * y) - mx * my
    m = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sxx + syy + C2))
    return float(m.mean())


@dataclass
class CodecTransform:
    """Callable transform for ``EvalSpec.transform`` that records rate/distortion per image."""
    codec: str
    param: int
    stats: dict = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __call__(self, bgr: np.ndarray, stem: str) -> np.ndarray:
        dec, nbytes, enc_s = encode_decode(bgr, self.codec, self.param)
        ya, yb = luma709(bgr), luma709(dec)
        rec = {"bytes": nbytes, "pixels": bgr.shape[0] * bgr.shape[1], "enc_s": enc_s,
               "psnr_y": psnr(ya, yb), "psnr_rgb": psnr(bgr, dec), "ssim_y": ssim(ya, yb)}
        with self._lock:
            self.stats[stem] = rec
        return dec

    def summary(self) -> dict:
        r = list(self.stats.values())
        bits, pix = 8 * sum(x["bytes"] for x in r), sum(x["pixels"] for x in r)
        bpp = bits / pix
        finite = [x["psnr_y"] for x in r if np.isfinite(x["psnr_y"])]
        return {"bpp": bpp, "CR": 24.0 / bpp, "bpp_mean_per_image": float(np.mean([8 * x["bytes"] / x["pixels"] for x in r])),
                "psnr_y": float(np.mean(finite)) if finite else float("inf"),
                "psnr_rgb": float(np.mean([x["psnr_rgb"] for x in r if np.isfinite(x["psnr_rgb"])] or [np.inf])),
                "ssim_y": float(np.mean([x["ssim_y"] for x in r])),
                "encode_ms_per_image": 1000 * float(np.mean([x["enc_s"] for x in r])), "n": len(r)}
