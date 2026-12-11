# Submission Checklist — Defence Technology (double-anonymized review)

## 1. Anonymized manuscript (main file)

Compile with the anonymous switch — one-line change in `main.tex`:

```latex
\anonymoustrue   % line ~14 (was \anonymousfalse)
```

then `tectonic main.tex`. This automatically removes:
- author names, emails, affiliation (frontmatter)
- the `github.com/giuliovigano98` repository footnote → replaced by
  "anonymized for double-blind review" text
- Acknowledgements, CRediT statement, Declaration of Competing Interest
  (all move to the title page file, per journal rules)

Residual self-check before upload:
- [ ] Search PDF for: Vigan, giulio, lsbu, london south bank, github.com —
      must return nothing
- [ ] Figure files: none contain names (generated .tex/.png — verified)
- [ ] References: no self-citations phrased "in our previous work" —
      legacy conference artefacts are cited normally, not identifying
- [ ] `spectrum_live` / `SPECTRUM-video` names are fine — they don't
      identify authors

## 2. Title page (separate file — NOT anonymized)

Must contain: article title, all author names + affiliations + ORCID,
corresponding author email + full address, acknowledgements, CRediT
statement, declaration of competing interests.

## 3. Source files

- Journal accepts `.tex` (LaTeX) or `.docx` — **PDF alone is not accepted**
  as the source file. Upload `main.tex` + `figures/` + `references.bib` +
  `main.bbl`.
- LaTeX submissions may keep the double-column/preprint layout.

## 4. Other required items

- [ ] Cover letter → `paper/cover_letter.md` (draft ready; add suggested
      reviewers after consulting co-authors)
- [ ] Highlights → `highlights.txt` exists; verify 3–5 bullets, ≤85 chars
      each (Elsevier requirement)
- [ ] Keywords: object detection, UAV, video compression, packet loss,
      tactical network, robustness evaluation
- [ ] Declaration of interests statement (in title page or separate file)

## 5. Repository anonymity options

The GitHub URL reveals the author. Options:
- (a) `anonymous.4open.science` mirror of the repo for review — keeps the
      reproducibility claim auditable while anonymized (recommended)
- (b) leave the "anonymized footnote" text as-is and de-anonymize at
      camera-ready — simplest, but reviewers cannot inspect artefacts

## 6. Known artifact notes

- `evaluations.csv` (uncompressed, ~350 MB) is gitignored; only the `.gz`
  is tracked — fine for review.
- 13 checkpoints exist; paper text says release artifacts include model
  weights — when creating the GitHub release, include
  `DS2R_yolo26s_det_seed1/weights/best.pt` and update the count if stated.
