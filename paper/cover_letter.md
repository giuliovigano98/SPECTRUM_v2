# Cover Letter — Defence Technology

**To:** The Editor-in-Chief, Defence Technology

**Manuscript title:** AUSTERE: End-to-end evaluation of UAV object detection
and segmentation under degraded imaging, video compression and packet loss
over tactical uplinks

**Corresponding author:** Giulio Stefano Maria Viganò — giuliosmvigano@gmail.com

Dear Editor-in-Chief,

We submit the above manuscript for consideration in Defence Technology. It
reports the first end-to-end, task-driven evaluation of what happens to deep
object detection and segmentation when UAV imagery must cross a contested
tactical uplink — degraded sensing, video compression and packet loss — rather
than the clean imagery assumed by existing benchmarks.

Military perception systems are almost universally evaluated on clean
benchmarks, implicitly assuming that model rankings and accuracy survive the
downlink. We tested that assumption with a frozen, pre-registered protocol:
12 YOLO-based models across two military datasets, three codec families
(JPEG, H.264, H.265, AV1), a Gilbert–Elliott packet-loss channel and a
physically parameterised lighting suite — 5,770 evaluations in total, all
recomputable from a public metrics registry.

The results overturn several engineering assumptions used in the field:

- **Codec rankings invert under loss**: H.265, superior on clean imagery,
  collapses under bursty loss while H.264 degrades gracefully (replicated on
  all 17 external VisDrone-VID sequences).
- **Bursty loss is less damaging than uniform loss** at equal mean rate — the
  opposite of the common "worst case" assumption.
- **A neural enhancer reduces detection accuracy** under the conditions where
  it is most needed, while a two-line tone-mapping stage recovers it.
- Below ~0.2 bpp no codec preserves usable accuracy; a lightweight outline
  (polygon) mode retains situational information at near-zero bandwidth.

Methodological rigour is a core part of the contribution: the protocol was
frozen before test access, all headline claims carry bootstrap confidence
intervals, human label audit is reported as a quality bound, robustness was
replicated on an external dataset (17/17 sequences), and the headline model
was retrained under a second seed to bound training-run variability
(ΔAP50 = 0.3 pt).

We believe the work fits Defence Technology's scope on both the sensor
(military ISR perception) and the communications side (austere/contested
link operation), and that it provides the quantitative basis for codec,
network and enhancement decisions in fielded UAV systems — an evaluation
dimension the literature has so far left unmeasured.

This manuscript is original, has not been published previously, and is not
under consideration by any other journal. All authors have approved the
submission and declare no competing interests. Code, protocol and the full
metrics registry are released with the article (repository anonymised for
review).

Yours sincerely,

Giulio Stefano Maria Viganò, on behalf of all authors
London South Bank University, London, UK

---

## Suggested reviewers (discuss with co-authors before submission)

Candidate profile: (i) military/defence ISR and UAV perception,
(ii) video coding for machines / task-oriented compression,
(iii) robustness evaluation of computer vision.
Add names + emails here after consulting Prof. El Boudani / Dagiuklas.
