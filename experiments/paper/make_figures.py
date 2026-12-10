"""Generate paper figures and tables from the metrics registry.

Reads ``experiments/registry/evaluations.csv`` once, groups rows per eval_id, and emits
PDF figures + LaTeX tables into ``paper/figures/``. Rows tagged ``"gt": "audit_v2"``
(post-audit ground truth) take precedence over the original rows for the same
(model, condition) so figures always reflect the audited GT.

Usage: python -m experiments.paper.make_figures [--out paper/figures]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.common import REPO
from experiments.eval import registry

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5,
    "axes.titleweight": "bold",
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "figure.dpi": 150, "savefig.bbox": "tight", "font.family": "serif",
    "axes.axisbelow": True, "axes.edgecolor": "0.35", "axes.linewidth": 0.6,
    "grid.color": "0.88", "grid.linewidth": 0.5,
    "lines.solid_capstyle": "round",
})

# Okabe-Ito colourblind-safe palette
C_GRAY, C_BLUE, C_GREEN, C_VERM, C_PURPLE = ("#999999", "#0072B2", "#009E73",
                                            "#D55E00", "#CC79A7")
CODEC_STYLE = {"jpeg": (C_PURPLE, "s", "JPEG"), "h264": (C_BLUE, "o", "H.264"),
               "h265": (C_GREEN, "^", "H.265"), "av1": (C_VERM, "d", "AV1")}


def despine(ax, which=("top", "right")):
    for s in which:
        ax.spines[s].set_visible(False)
DET_MODELS = ["DS2R_yolo26n_det", "DS2R_yolo26s_det", "DS2R_yolo26m_det", "DS2R_rtdetrl_det"]
SEG_MODELS = ["DS2R_yolo26n_seg", "DS2R_yolo26s_seg", "DS2R_yolo26m_seg"]
MODEL_SHORT = {"DS2R_yolo26n_det": "Y26n", "DS2R_yolo26s_det": "Y26s",
               "DS2R_yolo26m_det": "Y26m", "DS2R_rtdetrl_det": "RT-DETR",
               "DS2R_yolo26n_seg": "Y26n-seg", "DS2R_yolo26s_seg": "Y26s-seg",
               "DS2R_yolo26m_seg": "Y26m-seg", "DS2R_yolo11s_det": "Y11s",
               "DS2R_yolo11s_seg": "Y11s-seg"}


# ------------------------------------------------------------------ registry access
def load_evals() -> dict[str, dict]:
    """eval_id -> {model_id, dataset, split, iou_type, family, level, arm, cond, metrics{}}"""
    ev: dict[str, dict] = {}
    csv_path = registry.EVAL_CSV
    if not csv_path.exists():
        gz = csv_path.with_suffix(csv_path.suffix + ".gz")
        if gz.exists():
            import gzip
            f = gzip.open(gz, "rt")
        else:
            raise FileNotFoundError(f"no registry CSV at {csv_path} or {gz}")
    else:
        f = open(csv_path)
    with f:
        for r in csv.DictReader(f):
            e = ev.setdefault(r["eval_id"], {
                "model_id": r["model_id"], "dataset": r["dataset"], "split": r["split"],
                "iou_type": r["iou_type"], "family": r["condition_family"],
                "level": r["condition_level"], "arm": r["arm"],
                "n_images": int(r["n_images"] or 0),
                "cond": json.loads(r["condition_json"]), "metrics": {}})
            key = (r["class"], r["metric"])
            try:
                e["metrics"][key] = float(r["value"])
            except ValueError:
                pass
    # prefer audit_v2 rows for the same (model,dataset,family,level,arm,iou)
    keep = {}
    for eid, e in ev.items():
        k = (e["model_id"], e["dataset"], e["split"], e["iou_type"],
             e["family"], e["level"], e["arm"],
             tuple(sorted((kk, vv) for kk, vv in e["cond"].items() if kk not in ("gt",))))
        if k not in keep or e["cond"].get("gt") == "audit_v2":
            keep[k] = e
    return {id(e): e for e in keep.values()}


def sel(evals, *, dataset="DS2R", split="test", family=None, model=None, iou="bbox",
        arm=None, cond_key=None, cond_val=None, native=True):
    out = []
    for e in evals.values():
        if dataset is not None and e["dataset"] != dataset:
            continue
        if split is not None and e["split"] != split:
            continue
        if iou is not None and e["iou_type"] != iou:
            continue
        if family is not None:
            fams = family if isinstance(family, (list, tuple)) else [family]
            if e["family"] not in fams:
                continue
        if model is not None and e["model_id"] != model:
            continue
        if arm is not None and e["arm"] != arm:
            continue
        if cond_key is not None and e["cond"].get(cond_key) != cond_val:
            continue
        if native and e["cond"].get("nms_mode"):
            continue  # nms_mode rows are the NMS reference variant, not the headline
        out.append(e)
    return out


def mval(e, metric, cls="all"):
    return e["metrics"].get((cls, metric))


# ------------------------------------------------------------------ figures
def fig_rate_accuracy(ev, out: Path):
    """E2a: AP50 vs bpp per codec, one panel per model (det + seg)."""
    models = DET_MODELS + SEG_MODELS
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.6), sharey=True)
    for ax in axes.flat[len(models):]:
        ax.set_visible(False)
    for col, model in enumerate(models):
        ax = axes[col // 4][col % 4]
        clean = sel(ev, family="clean", model=model, arm="none")
        c_ap = [mval(e, "AP50") for e in clean if mval(e, "AP50") is not None]
        if c_ap:
            ax.axhline(np.mean(c_ap), color="0.55", lw=0.8, ls=":")
        for codec, (color, mk, name) in CODEC_STYLE.items():
            pts = []
            for e in sel(ev, family=codec, model=model):
                ap, bpp = mval(e, "AP50"), mval(e, "bpp")
                if ap is None or bpp is None:
                    continue
                lvl = e["level"]
                q = int(re.search(r"\d+", lvl).group()) if re.search(r"\d+", lvl) else 0
                pts.append((bpp, ap, q))
            pts.sort()
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, marker=mk,
                        ms=3, lw=1.1, label=name)
        ax.set_title(MODEL_SHORT[model])
        ax.set_xscale("log")
        ax.set_xlim(0.008, 3)
        if col % 4 == 0:
            ax.set_ylabel("AP$_{50}$")
        ax.set_xlabel("bits per pixel")
        ax.grid()
        despine(ax)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", frameon=False,
               bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out / "fig_rate_accuracy.pdf")
    plt.close(fig)


def fig_lighting(ev, out: Path):
    """E1: AP50 per lighting family/level, arms none vs spectrum_enh (+adaptive)."""
    fams = ["exposure", "lowlight", "haze", "nonuniform", "colortemp", "luminance_bin"]
    arms = [("none", "none", C_GRAY), ("spectrum_enh", "spectrum_enh", C_BLUE),
            ("adaptive", "adaptive", C_VERM), ("zerodce_pp", "Zero-DCE++", C_PURPLE)]
    model = "DS2R_yolo26s_det"
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.4), sharey=True)
    for ax, fam in zip(axes.flat, fams):
        lvls = sorted({e["level"] for e in sel(ev, family=fam, model=model)})
        x = np.arange(len(lvls))
        w = 0.2
        for i, (arm, name, color) in enumerate(arms):
            vals = []
            for lv in lvls:
                es = [e for e in sel(ev, family=fam, model=model, arm=arm)
                      if e["level"] == lv]
                v = [mval(e, "AP50") for e in es if mval(e, "AP50") is not None]
                vals.append(np.mean(v) if v else np.nan)
            ax.bar(x + (i - 1.5) * w, vals, w, color=color, edgecolor="white",
                   linewidth=0.5, label=name if fam == fams[0] else None)
        ax.set_xticks(x)
        ax.set_xticklabels([l.replace("lowlight_", "").replace("haze_", "") for l in lvls],
                           rotation=40, ha="right")
        ax.set_title(fam)
        ax.grid(axis="y")
        despine(ax)
    axes[0][0].set_ylabel("AP$_{50}$")
    axes[1][0].set_ylabel("AP$_{50}$")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out / "fig_lighting.pdf")
    plt.close(fig)


def fig_arms(ev, out: Path):
    """E1 enhancement arms summary: mean AP50 across conditions; haze-only incl. DCP."""
    fams = ["exposure", "lowlight", "haze", "nonuniform", "colortemp", "luminance_bin"]
    model = "DS2R_yolo26s_det"
    order = [("none", "unmodified", C_GRAY), ("sat_only", "sat only", C_GREEN),
             ("clahe_only", "CLAHE", C_BLUE), ("spectrum_enh", "spectrum_enh", C_BLUE),
             ("adaptive", "adaptive", C_VERM), ("zerodce_pp", "Zero-DCE++", C_PURPLE)]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharex=True)
    means = []
    for arm, name, color in order:
        vals = []
        for e in sel(ev, family=fams, model=model, arm=arm):
            v = mval(e, "AP50")
            if v is not None:
                vals.append(v)
        means.append(np.mean(vals) if vals else np.nan)
    axes[0].barh([n for _, n, _ in order], means,
                 color=[c for _, _, c in order], edgecolor="white")
    axes[0].set_title("all lighting conditions")
    axes[0].set_xlabel("mean AP$_{50}$")
    axes[0].grid(axis="x")
    despine(axes[0])
    haze_order = order + [("dcp", "DCP dehaze", "#E69F00")]
    hmeans = []
    for arm, name, color in haze_order:
        vals = []
        for e in sel(ev, family="haze", model=model, arm=arm):
            v = mval(e, "AP50")
            if v is not None:
                vals.append(v)
        hmeans.append(np.mean(vals) if vals else np.nan)
    axes[1].barh([n for _, n, _ in haze_order], hmeans,
                 color=[c for _, _, c in haze_order], edgecolor="white")
    axes[1].set_title("haze conditions only")
    axes[1].set_xlabel("mean AP$_{50}$")
    axes[1].grid(axis="x")
    despine(axes[1])
    fig.tight_layout()
    fig.savefig(out / "fig_arms.pdf")
    plt.close(fig)


def fig_packet_loss(ev, out: Path):
    """E3: AP50 vs packet-loss p; random vs bursty for h264/h265 (mean±sd over seeds)."""
    model = "DS2R_yolo26s_det"
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    for ax, codec in zip(axes, ("h264", "h265")):
        for b, (color, name) in {1: (C_BLUE, "random loss"),
                                 5: (C_VERM, "bursty loss")}.items():
            ps, means, sds = [], [], []
            for p_ in [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]:
                vals = []
                for e in sel(ev, dataset="SPECTRUM-video", family="packet_loss",
                             model=model):
                    c = e["cond"]
                    if c.get("codec") != codec or c.get("burst") != b:
                        continue
                    if abs(c.get("loss_p", -1) - p_) > 1e-9:
                        continue
                    v = mval(e, "AP50")
                    if v is not None:
                        vals.append(v)
                if vals:
                    ps.append(p_); means.append(np.mean(vals)); sds.append(np.std(vals))
            if ps:
                ax.errorbar(ps, means, yerr=sds, color=color, marker="o", ms=3.5,
                            lw=1.2, elinewidth=0.8, capsize=2.5, label=name)
        ax.set_title({"h264": "H.264", "h265": "H.265"}[codec])
        ax.set_xscale("symlog", linthresh=0.001)
        ax.set_xlabel("packet-loss probability $p$")
        ax.grid()
        despine(ax)
    axes[0].set_ylabel("AP$_{50}$")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_packet_loss.pdf")
    plt.close(fig)


def fig_video_codec(ev, out: Path):
    """E2b: AP50 vs achieved kbps; one panel per codec, marker = resolution."""
    model = "DS2R_yolo26s_det"
    RES_MK = {720: "o", 540: "^", 360: "s"}
    codecs = ["h264", "h265", "av1"]
    src = sel(ev, dataset="SPECTRUM-video", family="source", model=model)
    s_ap = [mval(e, "AP50") for e in src if mval(e, "AP50") is not None]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2), sharey=True)
    for ax, codec in zip(axes, codecs):
        color, _, name = CODEC_STYLE[codec]
        if s_ap:
            ax.axhline(np.mean(s_ap), color="0.55", lw=0.8, ls=":")
        by_res: dict[int, list] = defaultdict(list)
        for e in sel(ev, dataset="SPECTRUM-video", family="video_codec", model=model,
                     cond_key="codec", cond_val=codec):
            ap, kb = mval(e, "AP50"), mval(e, "kbps_achieved")
            res = e["cond"].get("height", 720)
            if ap is None or kb is None:
                continue
            by_res[res].append((kb, ap))
        for res in sorted(by_res, reverse=True):
            pts = sorted(by_res[res])
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color,
                    marker=RES_MK.get(res, "o"), ms=4, lw=1.1,
                    label=f"{res}p" if codec == codecs[0] else None)
        ax.set_xscale("log")
        ax.set_title(name)
        ax.set_xlabel("achieved video bitrate (kbps)")
        ax.grid()
        despine(ax)
    axes[0].set_ylabel("AP$_{50}$")
    handles, labels = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles.append(Line2D([], [], color="0.55", lw=0.8, ls=":"))
    labels.append("source")
    fig.legend(handles, labels, ncol=4, loc="upper center", frameon=False,
               bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out / "fig_video_codec.pdf")
    plt.close(fig)


def fig_outline(ev, out: Path):
    """E4: segm AP50 vs outline simplification + payload bytes."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2), sharey=True)
    for ax, model in zip(axes, SEG_MODELS):
        plain, caps, dep = [], [], None
        for e in sel(ev, family="outline", model=model, iou="segm"):
            ap = mval(e, "AP50")
            eps = e["cond"].get("eps_px")
            cap = e["cond"].get("max_vertices", 0)
            pay = mval(e, "payload_deflate_bytes_per_frame") or \
                  mval(e, "payload_bytes_per_frame")
            if ap is None or eps is None:
                continue
            if e["level"] == "deployed":
                dep = (eps, ap, pay)
            elif cap >= 10**8:
                plain.append((eps, ap, pay))
            else:
                caps.append((cap, ap))
        plain.sort()
        if not plain and not caps:
            continue
        if plain:
            ax.plot([p[0] for p in plain], [p[1] for p in plain], "o-", ms=3.5,
                    lw=1.2, color=C_BLUE)
            ax2 = ax.twinx()
            pay = [(p[0], p[2]) for p in plain if p[2] is not None]
            if pay:
                ax2.semilogy([p[0] for p in pay], [p[1] for p in pay], "s--", ms=3,
                             lw=1, color=C_VERM)
                if ax is axes[-1]:
                    ax2.set_ylabel("payload bytes/frame", color=C_VERM)
                ax2.tick_params(axis="y", colors=C_VERM)
                despine(ax2, ("top",))
        for cap, ap in caps:
            ax.plot(1.5, ap, "D", ms=4, color=C_GREEN)
            ax.annotate(f"v{cap}", (1.5, ap), textcoords="offset points",
                        xytext=(6, -2), fontsize=5.5, color=C_GREEN)
        if dep:
            ax.plot(dep[0], dep[1], "*", ms=9, color=C_GREEN)
        ax.set_title(MODEL_SHORT[model])
        ax.set_xlabel("simplification $\\varepsilon$ (px)")
        ax.grid()
        despine(ax, ("top",))
    axes[0].set_ylabel("mask AP$_{50}$")
    from matplotlib.lines import Line2D
    fig.legend(handles=[
        Line2D([], [], color=C_BLUE, marker="o", ms=3.5, lw=1.2,
               label="mask AP$_{50}$"),
        Line2D([], [], color=C_GREEN, marker="*", ms=9, lw=0, label="deployed"),
        Line2D([], [], color=C_VERM, marker="s", ms=3, lw=1, ls="--",
               label="payload")],
        ncol=3, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.06),
        fontsize=6.5)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out / "fig_outline.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ tables
def tab_clean(ev, out: Path):
    """E0: clean-test headline table (bbox + segm AP/AP50/AR100)."""
    rows = []
    for model in DET_MODELS + SEG_MODELS + ["DS2R_yolo11s_det", "DS2R_yolo11s_seg"]:
        es = sel(ev, family="clean", model=model, iou=None, arm="none")
        if not es:
            continue
        by = {}
        for e in es:
            extra = {k for k in e["cond"] if k not in ("family", "level", "arm", "gt")}
            if extra:
                continue  # canonical rows only: skip nms_mode/tau variant rows
            by[e["iou_type"]] = e
        cells = []
        for t in ("bbox", "segm"):
            e = by.get(t)
            cells += [mval(e, "AP"), mval(e, "AP50")] if e else [None, None]
        rows.append((MODEL_SHORT[model], cells))
    with open(out / "tab_clean.tex", "w") as f:
        f.write("\\begin{tabular}{lcccc}\n\\toprule\n")
        f.write("Model & AP$_{\\rm box}$ & AP$_{50,\\rm box}$ & AP$_{\\rm mask}$ & "
                "AP$_{50,\\rm mask}$ \\\\\n\\midrule\n")
        for name, cells in rows:
            f.write(name + " & " + " & ".join("--" if v is None else f"{v:.3f}"
                                              for v in cells) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def tab_latency(ev, out: Path):
    """E4: median latency + throughput per model x backend."""
    backends = ["torch-mps", "torch-cpu", "onnx-cpu", "coreml-fp16", "coreml-w8a16"]
    models = DET_MODELS + SEG_MODELS
    with open(out / "tab_latency.tex", "w") as f:
        f.write("\\begin{tabular}{llrrr}\n\\toprule\n")
        f.write("Model & backend & med.\ (ms) & p95 (ms) & fps \\\\\n\\midrule\n")
        for model in models:
            first = True
            for b in backends:
                es = [e for e in sel(ev, family="latency", model=model, split=None, iou=None)
                      if e["level"] == b or e["cond"].get("backend") == b]
                if not es:
                    continue
                e = es[0]
                med = mval(e, "latency_ms_median")
                p95 = mval(e, "latency_ms_p95")
                fps = mval(e, "throughput_fps")
                f.write(f"{MODEL_SHORT[model] if first else ''} & {b} & "
                        f"{med:.1f} & {p95:.1f} & {fps:.1f} \\\\\n")
                first = False
            if not first:
                f.write("\\midrule\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def tab_profiles(ev, out: Path):
    """E3 link profiles: AP50 per profile x codec (mean±sd over seeds)."""
    model = "DS2R_yolo26s_det"
    with open(out / "tab_profiles.tex", "w") as f:
        f.write("\\begin{tabular}{lcc}\n\\toprule\n")
        f.write("Profile & H.264 AP$_{50}$ & H.265 AP$_{50}$ \\\\\n\\midrule\n")
        for pid in ("P1", "P2", "P3", "P4", "P5a", "P5b"):
            cells = []
            for codec in ("h264", "h265"):
                vals = [mval(e, "AP50")
                        for e in sel(ev, dataset="SPECTRUM-video",
                                     family="link_profile", model=model,
                                     cond_key="profile", cond_val=pid)
                        if e["cond"].get("codec") == codec and mval(e, "AP50") is not None]
                cells.append(f"{np.mean(vals):.3f}$\\pm${np.std(vals):.3f}" if vals else "--")
            f.write(f"{pid} & {cells[0]} & {cells[1]} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def _model_specs() -> dict[str, dict]:
    """base model_id -> params/gflops from the registry model catalogue
    (metadata is stored on export rows; identical across formats)."""
    path = REPO / "experiments" / "registry" / "models.csv"
    out = {}
    for r in csv.DictReader(open(path)):
        base = r["model_id"].split("@")[0]
        if base in out:
            continue
        try:
            out[base] = {"arch": r["architecture"], "size": r["size"],
                         "task": r["task"], "params": float(r["params"]) / 1e6,
                         "gflops": float(r["gflops"])}
        except (KeyError, ValueError):
            continue
    # base models never exported -> not in models.csv; specs measured with
    # ultralytics get_flops@640 / parameter count on runs_v2 weights (Dec 2026)
    out.setdefault("DS2R_rtdetrl_det", {"arch": "rtdetr", "size": "l", "task": "det",
                                       "params": 32.8, "gflops": 109.9})
    out.setdefault("DS2R_yolo11s_det", {"arch": "yolo11", "size": "s", "task": "det",
                                       "params": 9.4, "gflops": 21.7})
    out.setdefault("DS2R_yolo11s_seg", {"arch": "yolo11", "size": "s", "task": "seg",
                                       "params": 10.1, "gflops": 33.2})
    return out


def fig_models(ev, out: Path):
    """E0: clean AP50 vs GFLOPs per model; colour = family, marker = task."""
    specs = _model_specs()
    fam_color = {"yolo26": C_BLUE, "yolo11": C_GREEN, "rtdetr": C_VERM}
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for model, s in specs.items():
        es = sel(ev, family="clean", model=model, iou="bbox", arm="none")
        ap = [mval(e, "AP50") for e in es if mval(e, "AP50") is not None]
        if not ap:
            continue
        color = next((c for k, c in fam_color.items() if s["arch"].startswith(k)),
                     C_GRAY)
        mk = "o" if s["task"] == "det" else "s"
        ax.plot(s["gflops"], ap[0], marker=mk, ms=6, color=color,
                mec="white", mew=0.6, zorder=3)
        short = MODEL_SHORT.get(model, model.replace("DS2R_", ""))
        ax.annotate(short, (s["gflops"], ap[0]), textcoords="offset points",
                    xytext=(5, 3), fontsize=6)
    ax.set_xscale("log")
    ax.set_ylim(0.54, 0.645)
    ax.set_xlabel("GFLOPs @640px")
    ax.set_ylabel("clean AP$_{50}$ (DS2-R test)")
    ax.grid()
    despine(ax)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, marker="o", lw=0, ms=6,
                      label={"yolo26": "YOLO26", "yolo11": "YOLO11",
                             "rtdetr": "RT-DETR"}[k])
               for k, c in fam_color.items()]
    handles += [Line2D([], [], color="0.4", marker="o", lw=0, ms=6, label="detection"),
                Line2D([], [], color="0.4", marker="s", lw=0, ms=6, label="segmentation")]
    ax.legend(handles=handles, frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig_models.pdf")
    plt.close(fig)


def tab_models(ev, out: Path):
    """Model catalogue table: arch, task, params, GFLOPs, file size, clean AP50."""
    specs = _model_specs()
    with open(out / "tab_models.tex", "w") as f:
        f.write("\\begin{tabular}{lllrrrrr}\n\\toprule\n")
        f.write("Model & arch. & task & params (M) & GFLOPs & AP$_{50}$ & "
                "fps (MPS) & fps (CoreML) \\\\\n\\midrule\n")
        for model in DET_MODELS + SEG_MODELS + ["DS2R_yolo11s_det",
                                                "DS2R_yolo11s_seg"]:
            s = specs.get(model)
            if not s:
                continue
            es = sel(ev, family="clean", model=model, iou="bbox", arm="none")
            ap = [mval(e, "AP50") for e in es if mval(e, "AP50") is not None]
            fps = {}
            for b in ("torch-mps", "coreml-fp16"):
                le = [e for e in sel(ev, family="latency", model=model,
                                     split=None, iou=None)
                      if e["level"] == b or e["cond"].get("backend") == b]
                v = mval(le[0], "throughput_fps") if le else None
                fps[b] = f"{v:.0f}" if v else "--"
            ap_str = f"{ap[0]:.3f}" if ap else "--"
            f.write(f"{MODEL_SHORT[model]} & {s['arch']} & {s['task']} & "
                    f"{s['params']:.1f} & {s['gflops']:.1f} & {ap_str} & "
                    f"{fps['torch-mps']} & {fps['coreml-fp16']} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def tab_visdrone_seq(ev, out: Path):
    """Per-sequence VisDrone-VID replication table: clean AP50 and AP50 at the
    harshest loss cell (p=0.2) per codec x burst regime, mean over seeds 0--2."""
    seqs: dict[str, dict] = {}
    for e in sel(ev, dataset="VisDrone-VID", split=None, iou=None):
        seq = e["cond"].get("sequence")
        if not seq:
            continue
        s = seqs.setdefault(seq, {"cells": {}})
        if e["family"] == "source":
            s["clean"] = mval(e, "AP50")
            s["n"] = e["n_images"]
        elif e["family"] == "packet_loss" and abs(e["cond"].get("loss_p", -1) - 0.2) < 1e-9:
            s["cells"].setdefault((e["cond"]["codec"], e["cond"]["burst"]), []).append(
                mval(e, "AP50"))
    import statistics as st
    keys = [("h264", 1), ("h264", 5), ("h265", 1), ("h265", 5)]
    means = {s: {k: st.mean(v["cells"][k]) for k in keys if v["cells"].get(k)}
             for s, v in seqs.items()}
    with open(out / "tab_visdrone_seq.tex", "w") as f:
        f.write("\\begin{tabular}{lrrrrrr}\n\\toprule\n")
        f.write("Sequence & $n$ & Clean & \\multicolumn{2}{c}{H.264} & "
                "\\multicolumn{2}{c}{H.265} \\\\\n")
        f.write(" & & & rand. & burst & rand. & burst \\\\\n\\midrule\n")
        for s in sorted(seqs):
            v = seqs[s]; m = means[s]
            short = s.replace("uav", "").rstrip("_v").replace("_", "\\_")
            f.write(f"\\texttt{{{short}}} & {v['n']} & {v['clean']:.3f} & " +
                    " & ".join(f"{m[k]:.3f}" for k in keys) + " \\\\\n")
        f.write("\\midrule\n")
        n = sum(v["n"] for v in seqs.values())
        f.write("Mean & %d & %.3f & " % (n, st.mean(v["clean"] for v in seqs.values())) +
                " & ".join("%.3f" % st.mean(means[s][k] for s in seqs) for k in keys) +
                " \\\\\n\\bottomrule\n\\end{tabular}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=REPO / "paper" / "figures")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ev = load_evals()
    print(f"[figs] {len(ev)} evaluations loaded")
    fig_rate_accuracy(ev, a.out)
    fig_lighting(ev, a.out)
    fig_arms(ev, a.out)
    fig_packet_loss(ev, a.out)
    fig_video_codec(ev, a.out)
    fig_outline(ev, a.out)
    fig_models(ev, a.out)
    tab_clean(ev, a.out)
    tab_models(ev, a.out)
    tab_latency(ev, a.out)
    tab_profiles(ev, a.out)
    tab_visdrone_seq(ev, a.out)
    print(f"[figs] written to {a.out}")


if __name__ == "__main__":
    main()
