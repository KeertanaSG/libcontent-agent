# Change log: measured improvements

Each entry records what changed, why, and the measured effect, including attempts that were rejected. Benchmarks are
described in [BENCHMARK.md](BENCHMARK.md).

## 2026-11-29

### Spine counting: upscale small images and drop slivers from the neighbouring shelf (f45ffdb)
- **Problem:** the system undercounted public shelf photos (Open Shelves, 126 cases) by 5.1% on average, and dense,
  distant or low-resolution shelves worst of all: one 37-book shelf was read as 16.
- **Tried:**
  - **A. Upscale to 1600 px, then cut into 800 px strips.** On the 14 originals: mean error 16.8%, now overcounting.
    The extra books were tops of the shelf below, cut off at the image edge.
  - **B. Upscale to 1920 px, then cut into 480 px strips.** Mean error 28.1%: the extra seams split spines.
    **Rejected.**
  - **A plus a filter for edge slivers.** Drop upright boxes that touch the top or bottom edge and are shorter than
    55% of the shelf's typical spine. Mean error 7.2%. **Kept.**
- **Result on all 126 cases:**

  | | Before | After |
  |---|---|---|
  | Mean error | 11.2% | 8.4% |
  | Bias | −5.1% | +0.4% |
  | Far / low-resolution photos | −15.6% | +1.4% |

  The two hand-counted test shelves are still exactly right (16 and 20).

### Benchmark additions (c668e32, f4613c0)
- **Reading:** all 273 spines. Raw score 89.0% correct, 2.0% wrong. After review: 90.2% correct, 0.8% wrong.
- **Counting:** 4 repeat runs on the originals give 6.7% to 8.1% mean error, so a difference under about 1.5 points
  is noise.

### Room measurement: tested against laser-scanned rooms (ARKitScenes)
- **New benchmark:** `eval/arkit_room.py`. Real iPad videos of homes, with a mesh of each scanned room. The true floor
  area and dimensions come from the mesh, with hallways cut off by a 1.2 m morphological opening.
- **Finding 1: the room turn could not be linked from images.**
  - Feeding 12 frames from a 335° turn, 10 of the 11 pairs failed to link, giving 50° coverage. The stage then
    correctly reported no dimensions.
  - Linking all frames (1/3 s apart) works until the camera passes blank walls or ceiling. That cause is fundamental:
    there are no features to match.
  - **Fix:**
    - **Phone sensor:** the live app now sends the phone's orientation with every frame (`deviceorientation`; on
      iPhone, permission is asked on the Start tap).
    - **Server conversion:** the server converts it to a camera rotation in
      `roomgeom.camera_to_world_from_device`. Unit tests cover portrait, turning and landscape.
    - **Without a sensor:** the room stage falls back to linking all frames, and bridges up to 4 frames that fail to
      link.
  - **Check:** the dataset's recorded rotations agree with image homographies to a median of 0.33° per frame pair.
  - **Result:** coverage on scene 42445441 went from 50° (image linking) to 320° (sensor). All 90 frames linked.
- **Finding 2: Depth Pro's absolute scale is unreliable frame to frame.**
  - Compared with distances rendered from the mesh, Depth Pro's depth was 1.3× to 17× too far, depending on the
    frame. Even within one frame the error differs: floor and walls are off by different amounts.
  - **Fix 1: solve the focal length from the turn.** With rotations known, the feature motion pins down the focal
    length. Result: 597 px, against a true 537 px and Depth Pro's guess of 711 px.
  - **Fix 2: scale each frame by the floor.** Rescale each frame so the floor sits at the camera height, with gravity
    from the sensor. Frames without floor take their scale from overlapping frames.
  - **Measured results on scene 42445441 (true size 4.33 × 3.55 m):**

    | Version | Measured size |
    |---|---|
    | Original method | 22.0 × 14.5 m |
    | With focal fix | 16.0 × 11.3 m |
    | With per-frame floor scaling | 9.4 × 8.2 m |

  - **Still about 2× too large.** The next step is testing other depth sources (below).

### Item detection: sample frames across the whole sweep (ef5187e)
- **Bug:** `choose_frames` cut the keyframes' room frames to the first `items_max_frames` (10). On an ARKitScenes
  walk-through, the item detector saw only the first ~40% of the video, which explains missed sofas, stools and tables.
- **Fix:** take the sharpest frame in each of 10 time buckets spread across the sweep. A regression test is included.

### Depth model: Depth Pro replaced by Depth Anything V2 Metric Indoor (Large)
- **New tool:** `eval/depth_check.py`. It compares model depth with true depth rendered from the laser mesh, on 30
  turn frames from 3 homes.

  | Model | Scale (model ÷ true) | Spread across frames (p90 ÷ p10) | Shape error once scale is fixed | Floor ÷ wall |
  |---|---|---|---|---|
  | Depth Pro | 3.09 | 3.17 | 33.6 (gross outliers on blank walls) | 0.77 |
  | **DAv2 Indoor Large** | **1.15** | **1.59** | **0.149** | **0.94** |
  | DAv2 Indoor Base | 1.19 | 1.70 | 0.151 | 0.93 |

- **Change:** DAv2 Large is now the default (`DEPTH_MODEL`). The 15% bias is **not** corrected by a fixed factor,
  because that would be fitting the test set. A marker or reference books correct it instead.
- **Rejected along the way:**
  - **Per-frame floor scaling with Depth Pro.** Rescaling each frame so the floor sits at camera height gave
    9.4 × 8.2 m for a 4.3 × 3.6 m room. Depth Pro's error isn't even uniform within one frame (floor off 1.3×, walls
    1.7×).
  - **Per-frame floor scaling with DAv2.** 9.9 × 9.1 m, against 7.5 × 5.1 m when DAv2's own metres are trusted.
    Detecting the floor at oblique angles is too noisy.

### Room outline: wall-plane ("Manhattan") fit replaces the point-cloud hull
- **Old method's problem:** a convex hull, or a quantile of distance in each direction, of a noisy point cloud. Clutter
  pulls the walls in and points seen through doorways push them out.
- **New method:** `roomgeom.manhattan_room`.
  - **Floor and ceiling** come from up- and down-facing surfaces (normals from the depth map). The ceiling is the
    highest strong level.
  - **Wall angle** is the dominant wall-normal direction, modulo 90°.
  - **Each wall** sits at the outermost strong peak of wall points facing the camera.
  - **Weighting:** points are weighted by the area they stand for (range²), so a far wall isn't outvoted by a near
    cabinet front.
- **Non-rectangular rooms:** if a direction-traced outline covers less than 80% of the rectangle, the room is flagged
  as possibly not rectangular.
- **Test:** a unit test on a synthetic room with a cabinet, a doorway scrap and noise recovers 5.0 × 3.5 × 2.5 m to
  within 10 cm.

### Focal length from the sensor: stable estimate
- **Problem:** adjacent frames (about 2° apart) gave 521, 617 and 744 px against a true 537 px, varying between runs
  because RANSAC is random.
- **Fix:** frame pairs 8° to 30° apart, with a seeded RANSAC. Result: 607, 607 and 617 px, repeatable. The remaining
  +13% comes from the capturer walking during the turn.
- **Rejected:** modelling the phone on an arc at arm's length (joint fit of focal length and offset). It fitted worse
  on ARKitScenes, where people walk rather than turn in place.

### Live agent: room-turn instructions
- **Change:** the agent now asks the user to:
  - prop the marker facing the middle of the room at chest height;
  - turn on one spot with a little floor in view.
- **Why:** these are the conditions the room measurement depends on. The marker is the main source of scale.

### Room: settings chosen on development rooms, then checked on held-out rooms (ARKitScenes)
- **Benchmark bug fixed first.** Repeat runs reused run folders, and `frames/index.jsonl` appends, so every repeat
  saw a growing, duplicated frame list. After the fix, repeat runs match to the decimal.
- **Wall-setting study on the 3 development rooms.** All runs use a perfect scale reference (the depth model's error
  measured against the laser mesh). "Mean area error" averages the floor and wall area errors.

  | Weighting | Strength needed vs strongest wall | Mean area error |
  |---|---|---|
  | none | 0.3 | 23.7% |
  | none | 0.5 | 22.4% |
  | area | 0.15 | 28.4% |
  | area | 0.3 | 21.6% |
  | **area** | **0.5** | **5.2%** (floor −0.2% / +2.1%, walls −4.3% / −14.3%) |

  **Chosen:** area weighting with 0.5 strength (`ROOM_WALL_REL` default 0.5).
- **Held-out test v1** (5 fresh rooms, chosen only by how much the camera turned in place):
  - **Result:** all 5 withheld, because coverage came out at 142–214°.
  - **Two bugs found:**
    1. Depth frames were spaced evenly in time. They are now picked one per 30° of heading.
    2. Coverage was measured in the first camera's tilted axes. It is now measured in the sensor's world frame.
  - The held-out rooms had been seen once, so the runs below are *informed by* the held-out set, not blind.
- **Held-out v3, after both fixes.** These are raw results, scaled by the depth model's metres only.

  | Room | Floor area | Wall area | Height | Notes |
  |---|---|---|---|---|
  | 42446137 | +15.4% | +1.4% | −0.4% | |
  | 48458735 | +14.5% | +3.8% | +2.8% | |
  | 42898849 | +60.2% | +3.2% | +0.7% | Open plan, flagged as possibly not rectangular |
  | 47333934 | −33.7% | −33.5% | +2.7% | Far wall of an 8.8 m room missed |
  | 47430490 | — | — | — | Floor or walls not found; nothing reported |

  - **Height:** 4 of 4 within 3%.
  - **Wall area:** 3 of 4 within 15%.
  - **Floor area:** 0 of 4 within the 10% bar.
  - **Note on the truth:** the scan-derived floor of the clean rooms fills only about 81% of their bounding
    rectangle, which accounts for part of the +15%.

### Identification: abbreviations no longer split titles (bench: identify)
- **New benchmark:** `eval/bench.py run identify`. It runs each spine through reading and then the catalogue match,
  and scores the result against the labelled title.
- **Result on 150 labelled spines:** 67.3% correct, 2.0% wrong, 30.7% left unidentified (logged with dimensions).
- **Real bug found:** "How the U.S. Government Works" was matched to "How The U-boats Were Defeated". The period in
  "U.S." was treated as the start of a subtitle, so the title was cut to "How the U", which is a prefix of the wrong
  book.
- **Fix:**
  - A period starts a subtitle only after a real word followed by a space.
  - At equal scores, an exact full-title match beats a prefix match.
- **Test:** a regression test was added. Of the other 2 "wrong" cases, 1 is a label error (the spine reads "German
  Foreign Policy") and 1 has an author name in the label's title field.

### Items: recall after the frame-spread fix (ARKitScenes, 3 homes, 17 labelled classes)
- **Result:** 25 of 31 labelled movable items found with the right category, **81%** (by home: 100%, 67%, 80%).
  Before the fix it was 56–67%.
- **Misses:**
  - a daybed called "furniture" where the labels say "sofa";
  - two stools;
  - two tables.

### Pricing: appraisal from the new price only, used capped at replacement, import resellers set aside
- **New check:** `eval/price_check.py`. It runs 30 varied real books (Indian and global titles, textbooks, a Spanish
  classic, children's and art books) through the real price stage for India and the US.
- **Problems found in India:**
  - **Used above new:** the used price was higher than the new price for 18 of 26 priced books. International
    rare-book sellers list in INR at 2–10× local new prices.
  - **Wrong appraisals:** 3 common paperbacks went to appraisal because one collectible listing pushed the highest
    median over the threshold.
  - **Import resellers:** for example, Sapiens at ₹3,524 from ubuy.
- **Fixes:**
  - Only the new (replacement) price triggers appraisal.
  - Used value is capped at the replacement cost when used listings are above it. The cap is labelled and goes to the
    review queue.
  - Import resellers are set aside when at least two other sellers list the book.
- **Result:**

  | India | Before | After |
  |---|---|---|
  | Books priced | 26/30 | 28/30 |
  | Appraisals | 4 | 2 |
  | Used above new | 18 | 0 |

  The US is still 25/30 priced. Every price carries a source, URL and date in both countries. The median India ÷ US
  price (both in USD) is 0.34, which matches the real gap between Indian and US editions.
- **Remaining outliers:** Malgudi Days at ₹9,671 from an institutional supplier, and The Lean Startup at 4.2× the US
  price. Both rest on few listings, which the review queue flags.

### Room: walls chosen where the visible floor and ceiling end; a second, tape-style truth
- **The truth is part of the problem.** The scan outline (occupancy) truth is blobby: rounded corners, notches where
  furniture hid the walls, lobes into hallways.
  - **New truth:** wall-to-wall distances from the laser mesh's own wall planes (`mesh_wall_truth`, normals from mesh
    faces).
  - **Checked by eye** against overlays (`truth_walls.png`): good for 137, 735 and 849. Spills into a hallway (441)
    or open plan (934). L-shaped rooms (485, 490) can't be described by one rectangle.
  - **Conclusion:** on about half these scans, "floor area" is genuinely ambiguous.
- **Wall choice.** On each side the system used to take the outermost strong wall plane. It now takes the first strong
  plane at or beyond where up- and down-facing surfaces (floor, ceiling) stop: furniture can hide the floor's edge,
  but never push it past the wall.
- **Floor-area error against the wall-to-wall truth:**

  | Room | Outermost (old) | Nearest the floor edge | First beyond the floor edge (**new**) |
  |---|---|---|---|
  | 441 | +8.6% | +0.3% | +0.3% |
  | 920 | +52.2% | −5.6% | +10.4% |
  | 137 | +19.6% | −12.1% | −7.5% |
  | 735 | −13.9% | −19.6% | −2.8% |
  | 849 | +72.1% | −27.1% | +47.5% |
  | Within 10% | 1/5 | 2/5 | 3/5 |

- **Caveat:** this choice used rooms from both the development and held-out sets. No blind room is left, so these
  numbers are optimistic. The real-room tape measure is the honest test.

### Book count: what is left, and an inconclusive two-pass test
- **Worst overcount is label noise.** The photo read as 31–33 against a label of 25 (IMG_4679) was checked by overlay.
  The system's boxes sit on real separate spines with legible titles (two Comic-Con souvenir books, three Umbrella
  Academy volumes). The human labels merge several thin books into one box and skip some at the edge. This isn't
  tuned for.
- **Undercount under motion blur is the real weakness:** −9.6% signed (repeat run on 56 cases: original 6.4%, blur
  6.9%, motion 12.8%, far 7.9% mean absolute error).
- **Tried: a second reading pass** with strips shifted by half a strip, merged with the first (`SPINE_PASSES=2`).
  - On the 29 cases that finished, it was no better (10.6% against 8.5% on the same subset types).
  - The other 27 calls failed because the **Anthropic credit balance ran out**, so the test is incomplete.
  - The option stays **off** by default.
