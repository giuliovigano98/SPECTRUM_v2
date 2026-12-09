"""Live video coding (E2b/E2c) and packet-loss transmission (E3), PROTOCOL.md §5.2–5.3.

A *source* is any FFmpeg input (a video file, or a JPEG sequence at a stated frame rate).
Encoding uses live/low-latency settings (no B-frames, fixed GOP, CBR with a 1 s VBV). Encoders
run single-threaded so that bitstreams are bit-exact across runs (multi-threaded rate control is
not deterministic); reported encode speeds are therefore single-core figures.

E2: the elementary stream is decoded without loss; decoded frame n == source frame n.
E3: the stream is muxed into MPEG-TS, split into 1,316-byte datagrams (7 TS packets),
    datagrams are dropped by the loss model, and the remainder is decoded with FFmpeg's
    default error concealment. Each decoded frame is mapped to its source index through its
    PTS (relative to the first PTS of the loss-free stream). A source frame that was not
    decoded is replaced by the most recent decoded frame (freeze); if no earlier frame was
    decoded, a mid-grey frame is used.
Frames at a reduced resolution are decoded and bicubically resized back to the source
resolution, so the ground truth is unchanged.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from experiments.network.ge_loss import loss_mask, realised_stats

TS_PACKET, DGRAM_PACKETS = 188, 7
DGRAM = TS_PACKET * DGRAM_PACKETS  # 1316 bytes
NATIVE_KBPS = [4000, 2000, 1000, 500, 250, 125, 64]
LADDER_KBPS = [500, 250, 125, 64]
LADDER_HEIGHTS = [540, 360]


@dataclass
class Source:
    input_args: list[str]   # e.g. ["-i", "video.mp4"] or ["-framerate", "30", "-i", "seq/%07d.jpg"]
    width: int
    height: int
    n_frames: int
    fps: float = 30.0


@dataclass
class EncCfg:
    codec: str              # h264 | h265 | av1
    kbps: int
    height: int | None = None   # None = native
    gop_s: float = 2.0
    intra_refresh: bool = False

    def tag(self) -> str:
        s = f"{self.codec}_{self.kbps}k"
        if self.height:
            s += f"_{self.height}p"
        if self.gop_s != 2.0:
            s += f"_gop{self.gop_s:g}"
        if self.intra_refresh:
            s += "_ir"
        return s


def _encoder_args(cfg: EncCfg, fps: float) -> list[str]:
    g = max(1, round(cfg.gop_s * fps))
    r = f"{cfg.kbps}k"
    if cfg.codec == "h264":
        x = ["-c:v", "libx264", "-threads", "1", "-preset", "veryfast", "-tune", "zerolatency", "-b:v", r, "-maxrate", r,
             "-bufsize", r, "-g", str(g), "-keyint_min", str(g), "-bf", "0", "-sc_threshold", "0"]
        if cfg.intra_refresh:
            x += ["-x264-params", "intra-refresh=1"]
        return x
    if cfg.codec == "h265":
        return ["-c:v", "libx265", "-preset", "veryfast", "-tune", "zerolatency", "-x265-params",
                f"bitrate={cfg.kbps}:vbv-maxrate={cfg.kbps}:vbv-bufsize={cfg.kbps}:keyint={g}:min-keyint={g}:"
                f"bframes=0:scenecut=0:pools=1:frame-threads=1:log-level=error"]
    if cfg.codec == "av1":
        return ["-c:v", "libsvtav1", "-preset", "10", "-b:v", r, "-g", str(g),
                "-svtav1-params", "rc=2:pred-struct=1:lp=1"]
    raise ValueError(cfg.codec)


def _scale_filter(src: Source, cfg: EncCfg) -> str:
    # yuv420p needs even dimensions: crop odd-width/height sources by one pixel
    even = "scale=trunc(iw/2)*2:trunc(ih/2)*2" if (src.width % 2 or src.height % 2) else ""
    vf = "scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=bicubic"
    if cfg.height:
        vf = f"scale=-2:{cfg.height}:flags=bicubic," + vf
    return (even + "," if even else "") + vf + ",format=yuv420p"


def _run(cmd: list[str], data: bytes | None = None) -> subprocess.CompletedProcess:
    p = subprocess.run(cmd, input=data, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:10])} ... failed: {p.stderr.decode(errors='ignore')[-800:]}")
    return p


def encode(src: Source, cfg: EncCfg, container: str) -> tuple[bytes, float]:
    """Encode the whole source. container: 'es' (elementary stream) or 'ts' (MPEG-TS). Returns (bytes, wall s)."""
    fmt = {"es": {"h264": "h264", "h265": "hevc", "av1": "obu"}[cfg.codec], "ts": "mpegts"}[container]
    extra = ["-mpegts_flags", "+resend_headers", "-muxrate", "0"] if container == "ts" else []
    t0 = time.perf_counter()
    p = _run(["ffmpeg", "-v", "error", *src.input_args, "-an", "-fps_mode", "passthrough",
              "-vf", _scale_filter(src, cfg), *_encoder_args(cfg, src.fps), *extra, "-f", fmt, "-"])
    return p.stdout, time.perf_counter() - t0


def video_es_bytes(stream: bytes, fmt: str) -> int:
    """Sum of video packet sizes (elementary-stream payload, no container overhead)."""
    with tempfile.NamedTemporaryFile(suffix="." + fmt) as f:
        f.write(stream); f.flush()
        p = _run(["ffprobe", "-v", "error", "-f", fmt, "-select_streams", "v:0", "-show_entries",
                  "packet=size", "-of", "csv=p=0", f.name])
    return sum(int(x) for x in p.stdout.decode().split() if x.strip().isdigit())


def _frame_pts(stream: bytes, fmt: str) -> list[int]:
    with tempfile.NamedTemporaryFile(suffix="." + fmt) as f:
        f.write(stream); f.flush()
        p = subprocess.run(["ffprobe", "-v", "error", "-threads", "1", "-f", fmt, "-select_streams", "v:0",
                            "-show_entries", "frame=best_effort_timestamp", "-of", "csv=p=0", f.name], capture_output=True)
    out = []
    for line in p.stdout.decode().split("\n"):
        if not line.strip():
            continue
        v = line.split(",")[0].strip()
        out.append(int(v) if v.lstrip("-").isdigit() else -1)
    return out


def _decoded_pts(stream: bytes, fmt: str) -> list[int]:
    """Container PTS (in decode order) of every frame the decoder actually produces.

    ffprobe -show_frames lists demuxed frames even when their payload is undecodable,
    so under packet loss it overcounts; the showinfo filter logs pts only for frames
    that survive the same -vf chain as _decode_iter, staying aligned with the
    rawvideo decode order below."""
    with tempfile.NamedTemporaryFile(suffix="." + fmt) as f:
        f.write(stream); f.flush()
        p = subprocess.run(["ffmpeg", "-v", "info", "-threads", "1", "-copyts", "-f", fmt, "-i", f.name,
                            "-fps_mode", "passthrough",
                            "-vf", "scale=in_range=tv:out_range=pc:in_color_matrix=bt709:flags=bicubic,showinfo",
                            "-f", "null", "-"], capture_output=True)
    out = []
    for line in p.stderr.decode().split("\n"):
        if "showinfo" in line and (m := re.search(r"pts:\s*(-?\d+)\b", line)):
            out.append(int(m.group(1)))
    return out


def _decode_iter(stream: bytes, fmt: str, w: int, h: int):
    """Yield decoded BGR frames (decode order, passthrough timing) at the coded resolution w x h."""
    with tempfile.NamedTemporaryFile(suffix="." + fmt) as f:
        f.write(stream); f.flush()
        # -threads 1: frame-threaded decoding conceals packet loss non-deterministically
        proc = subprocess.Popen(["ffmpeg", "-v", "quiet", "-threads", "1", "-f", fmt, "-i", f.name,
                                 "-fps_mode", "passthrough",
                                 "-vf", "scale=in_range=tv:out_range=pc:in_color_matrix=bt709:flags=bicubic,format=bgr24",
                                 "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
        n = w * h * 3
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        proc.wait()


def coded_size(src: Source, cfg: EncCfg) -> tuple[int, int]:
    # mirrors _scale_filter: odd dims are cropped to even first, then scale=-2:H
    # rounds the computed width to the NEAREST even (not up)
    w, h = src.width - src.width % 2, src.height - src.height % 2
    if not cfg.height:
        return w, h
    return round(w * cfg.height / h / 2) * 2, cfg.height


def _restore(frame: np.ndarray, src: Source) -> np.ndarray:
    import cv2
    if frame.shape[1] == src.width and frame.shape[0] == src.height:
        return frame.copy()
    return cv2.resize(frame, (src.width, src.height), interpolation=cv2.INTER_CUBIC)


@dataclass
class Transmission:
    """Result of encoding (and optionally transmitting) a source under one condition."""
    frames: dict[int, np.ndarray]      # source index -> BGR frame (only requested indices)
    stats: dict = field(default_factory=dict)


def run_condition(src: Source, cfg: EncCfg, wanted: set[int], loss_p: float = 0.0, burst: float = 1.0,
                  seed: int = 0, transmit: bool = False) -> Transmission:
    """E2 (transmit=False): loss-free elementary stream. E3 (transmit=True): MPEG-TS + datagram loss."""
    w, h = coded_size(src, cfg)
    if not transmit:
        stream, enc_s = encode(src, cfg, "es")
        fmt = {"h264": "h264", "h265": "hevc", "av1": "obu"}[cfg.codec]
        frames, n = {}, 0
        for n, fr in enumerate(_decode_iter(stream, fmt, w, h)):
            if n in wanted:
                frames[n] = _restore(fr, src)
        n_dec = n + 1
        assert n_dec == src.n_frames, f"decoded {n_dec} frames, expected {src.n_frames}"
        es = len(stream)
        dur = src.n_frames / src.fps
        return Transmission(frames, {"kbps_achieved": 8 * es / dur / 1000, "es_bytes": es,
                                     "encode_fps": src.n_frames / enc_s, "frozen_frac": 0.0,
                                     "bpp": 8 * es / (src.n_frames * w * h)})

    return transmit_ts(encode_ts(src, cfg), src, cfg, wanted, loss_p, burst, seed)


@dataclass
class EncodedTS:
    """Loss-free MPEG-TS of one (source, EncCfg); a pure function of both (deterministic encoders)."""
    ts: bytes
    enc_s: float
    pts0: list[int]
    es_bytes: int


def encode_ts(src: Source, cfg: EncCfg) -> EncodedTS:
    ts, enc_s = encode(src, cfg, "ts")
    pts0 = _frame_pts(ts, "mpegts")
    assert len(pts0) == src.n_frames and pts0[0] >= 0, f"loss-free TS decodes {len(pts0)} frames"
    return EncodedTS(ts, enc_s, pts0, video_es_bytes(ts, "mpegts"))


def transmit_ts(enc: EncodedTS, src: Source, cfg: EncCfg, wanted: set[int], loss_p: float = 0.0,
                burst: float = 1.0, seed: int = 0) -> Transmission:
    w, h = coded_size(src, cfg)
    ts, enc_s, pts0 = enc.ts, enc.enc_s, enc.pts0
    ticks = 90000.0 / src.fps
    n_dg = -(-len(ts) // DGRAM)
    lost = loss_mask(n_dg, loss_p, burst, seed)
    rx = b"".join(ts[i * DGRAM:(i + 1) * DGRAM] for i in range(n_dg) if not lost[i])
    pts = _decoded_pts(rx, "mpegts") if rx else []
    decoded: dict[int, int] = {}  # source index -> decode-order index
    for di, p in enumerate(pts):
        if p >= 0:
            decoded.setdefault(int(round((p - pts0[0]) / ticks)), di)
    keep_order = {}
    for si in sorted(wanted):
        prior = [k for k in decoded if k <= si]
        keep_order[si] = decoded[max(prior)] if prior else None
    need = {d for d in keep_order.values() if d is not None}
    got: dict[int, np.ndarray] = {}
    n_out = 0
    if rx:
        for di, fr in enumerate(_decode_iter(rx, "mpegts", w, h)):
            n_out = di + 1
            if di in need:
                got[di] = _restore(fr, src)
    assert not rx or n_out == len(pts), \
        f"decoder produced {n_out} frames, framemd5 saw {len(pts)}"
    grey = np.full((src.height, src.width, 3), 128, np.uint8)
    frames = {si: (got[d] if d is not None else grey) for si, d in keep_order.items()}
    frozen = sum(1 for si in wanted if si not in decoded) / max(1, len(wanted))
    es = enc.es_bytes
    dur = src.n_frames / src.fps
    return Transmission(frames, {"kbps_achieved": 8 * es / dur / 1000, "ts_kbps": 8 * len(ts) / dur / 1000,
                                 "es_bytes": es, "encode_fps": src.n_frames / enc_s, "frozen_frac": frozen,
                                 "decoded_frames": len(decoded), **realised_stats(lost)})
