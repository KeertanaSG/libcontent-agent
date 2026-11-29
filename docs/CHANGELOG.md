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
