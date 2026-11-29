# Development benchmark (public labelled data)

This is **not** the submission ground truth; that has to come from a real room. These results only check that spine
reading and counting work on shelves the system was never tuned on. To reproduce: `eval/bench.py` (datasets are
downloaded into `datasets/`, which git ignores).

## Summary against the brief's pass bars (development data, not the submission ground truth)

The graded numbers will come from the real room's ground truth. This table shows where each capability stands on the
public and synthetic data used tonight.

| # | Capability | Brief's bar | Result on development data | Data |
|---|---|---|---|---|
| 1 | Live sweep agent | Live voice, directs capture, packet within 5 min | End-to-end text-driven session: right tools (locale, shelf, owner fact, finish); packet in 74 s; summary read from the packet | `spikes/smoke_live.py` |
| 2 | Book count | Within 5% | Shelf photos: 6.7–8.1% mean error on originals (4 runs), 8.4% across 126 cases incl. blur, glare, tilt. Hand-counted crops: 16/16, 20/20 | Open Shelves |
| 2 | Titles | ≥ 70% correct, ≤ 3% wrong | Reading: 90.2% correct, 0.8% wrong (273 spines). Catalogue match: 67.3% correct, 2.0% wrong, 30.7% unidentified (150 spines) | book-spine-ocr |
| 2 | Spine dimensions | Within 15% on 20 | Not measurable without a real room (needs the marker and a tape) | — |
| 3 | Book prices | Within 25% of a hand check on 15 | Not measurable without hand checks. On 30 real books: 28/30 priced in India and 25/30 in the US, every price traceable, no used price above new | `eval/price_check.py` |
| 4 | Non-book items | ≥ 80% found, right category | 81% (25/31 labelled items, 3 homes) | ARKitScenes |
| 5 | Floor area | Within 10% | Held-out: +14.5% and +15.4% on clean rooms; +60% on open plan (flagged); −34% where a far wall was missed; 1 of 5 withheld | ARKitScenes |
| 5 | Wall area | Within 15% | Held-out: within 15% on 3 of 4 measured rooms (+1.4%, +3.2%, +3.8%) | ARKitScenes |
| 5 | Room height | — | Held-out: within 3% on 4 of 4 | ARKitScenes |
| 6 | Claim packet | Totals add up; every figure traceable | 12 of 12 saved packets pass `eval/check_packet.py`, which recomputes totals and checks frames on disk, price evidence and review references | all runs |
| — | Time to packet | Under 5 min | 15–105 s | runs |

Change history and rejected attempts: [CHANGELOG.md](CHANGELOG.md).

## Reading: one spine crop → title (quist99/book-spine-ocr, test split, all 273 crops; Sonnet 5.5)

| | correct | confidently wrong | abstained | brief's bar |
|---|---|---|---|---|
| automatic score (246 labelled spines) | 89.0% | 2.0% | 8.9% | ≥ 70% correct, ≤ 3% wrong |
| after reviewing every disagreement | **90.2%** | **0.8%** | 8.9% | |

- **Disagreements reviewed:** all 11.
  - 3 "wrong" titles are wrong labels: the author's name sits in the title field, or the label misreads the spine.
  - 5 of the 6 titles given on "unreadable" spines are legible in the image, so those labels are wrong too. The 6th crop
    shows two spines.
  - The 2 remaining errors are partial series titles ("Bulletin 111" instead of "California Department of Water
    Resources Bulletin 111"). Nothing was invented, but they are still counted as wrong.
- **Record:** `eval/bench_adjudication.json`. The review was done by Claude Code, not a human annotator.
- **Cost:** $0.61 for 273 spines.

## Counting: shelf photo → number of books (Open Shelves test split, CC BY-NC 4.0)

- **Data:** 14 held-out photos with human-drawn spine outlines; 9 versions of each = 126 cases.
- **Damaged versions:** each damage is applied in code. Degrading an image doesn't change how many books are in it, so
  the true count stays exact. The versions are blur, horizontal motion smear, glare spot, low light, perspective tilt,
  far (35% resolution) and JPEG quality 12. A hand-like blob covering part of the shelf is also included; there,
  undercounting is expected.
- **Error measure:** (predicted count − true count) ÷ true count.

| case | mean abs. error, before | after | signed error, before → after | within 5%, before → after |
|---|---|---|---|---|
| original | 10.7% | **6.7%** | +0.6 → +3.2 | 50% → 57% |
| blur | 10.1% | 6.6% | −2.3 → −0.6 | 43% → 43% |
| motion | 14.4% | 12.2% | −12.7 → −9.0 | 7% → 21% |
| glare | 9.9% | 7.2% | −1.7 → +1.4 | 50% → 50% |
| dark | 7.9% | 8.5% | −2.7 → +1.9 | 50% → 36% |
| tilt | 10.3% | 7.9% | −1.2 → +7.1 | 50% → 64% |
| far | 15.6% | 8.2% | −15.6 → +1.4 | 14% → 21% |
| jpeg | 9.2% | 8.8% | −2.4 → −0.8 | 50% → 29% |
| occluded | 12.7% | 9.3% | −7.9 → −1.4 | 36% → 50% |
| **all 126** | **11.2%** | **8.4%** | **−5.1 → +0.4** | **39% → 41%** |

Cost: $2.08 before, $3.69 after (two tiles per image instead of one). There were no failed calls in either run.

**What changed** (`claimagent/vision.py`):
1. **Upscale small images.** Images narrower than 1600 px are upscaled to that width before cutting into strips
   (`SPINE_MIN_W`), so thin spines get enough pixels. This fixed the large undercount on small and distant images
   (far: −15.6% → +1.4%).
2. **Drop slivers from the neighbouring shelf.** Upright boxes that touch the top or bottom edge and are shorter than
   55% of that shelf's typical spine are removed. These are tops of books on the shelf below, which would otherwise be
   counted twice in a real sweep. Upscaling alone caused that double count, for example a 26-book shelf counted as 43.
3. **Rejected: narrower strips.** Upscaling to 1920 px and cutting into 480 px strips overcounted (mean error 28% on
   the originals). The extra seams split spines faster than merging could repair them.

**Still outside the brief's 5% bar:**
- **Motion blur** is the clearest remaining weakness: −9%, with books still lost when the camera pans quickly. The live
  app warns about motion and asks for a re-capture, which is the practical fix.
- **Run-to-run variation is about ±1 point.** Four repeat runs of the 14 original photos gave mean errors of 6.7%,
  7.2%, 6.9% and 8.1%, so differences smaller than about 1.5 points are noise. One photo overcounts consistently (true
  count 25, read as 32–33).
- **The labels are noisy:** some photos have duplicate outlines, and annotators sometimes left out partly visible rows.

## End to end: upload → claim packet (2 hand-counted shelves, counts confirmed by the user)

Upload mode, through the HTTP endpoint the browser uses:
- **Count:** 16/16 and 20/20, exactly right after the upscaling change.
- **Identified:** 25 of 36 books matched a catalogue record. The rest are logged as unidentified.
- **Time to packet:** 15 s after upload, with the catalogue cache warm. The bar is under 5 minutes.
