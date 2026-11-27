# Library Contents Claim Agent: build plan

Received the brief: 2026-11-27. Deadline: 48 h after receipt. Budget: about 19 h of work.

## 0. Reference app: what we keep, change and throw away

Reference: `awesome-llm-apps/voice_ai_agents/insurance_claim_live_agent_team`
(FastAPI + Gemini Live `gemini-3.8-live` + ADK graph + vanilla JS front end).

| Reference piece | Decision | Why |
|---|---|---|
| FastAPI `/ws/live` proxy: browser ⇄ server ⇄ `client.aio.live.connect` | **Keep the pattern, rewrite the code** | Keeps the API key off the client. Server sees every frame and transcript line |
| `behavior=NON_BLOCKING` tools + `FunctionResponseScheduling.WHEN_IDLE / INTERRUPT` | **Keep** | The agent keeps talking while background stages run. Capture problems use INTERRUPT |
| Input/output audio transcription, `START_OF_ACTIVITY_INTERRUPTS` | **Keep** | Needed so the user can interrupt and correct by voice |
| PCM16 16 kHz mic path (`resampleToPcm16`) | **Keep** | Works as is |
| `pin_evidence_photo` re-verifies the frame with a second model (Flash + JSON schema) | **Keep the idea** | Same approach as ours: the live model never writes facts directly; a separate checked stage does |
| ADK graph of deterministic FunctionNodes around LLM extraction | **Change** | Our stages (identify, measure, price) are plain Python modules with JSON in and out, runnable from the CLI. Easier to test and to run on a saved sweep |
| Camera: 640×480 request, 512 px JPEG at **1 fps**, only the latest frame kept in memory | **Change** | Too low-resolution to read spines. Use a two-stream design (below) |
| `local_host()` / client must be 127.0.0.1 check on the websocket | **Change** | Blocks a phone. Replace with a session token so it works over an HTTPS tunnel |
| In-memory session, ZIP download | **Change** | Everything goes to disk under `runs/<sweep_id>/` so every frame_ref can be opened |
| Avatar, incident sketches, policy directory, fraud/coverage rules, FNOL prompt | **Throw away** | Not scored. The brief says not to build policy databases |
| Narrative notebook UI | **Throw away** | Replaced by a live inventory table (books / items / room / review) |

## 1. Architecture

**Model provider: Gemini for everything by default** (one key, `GOOGLE_API_KEY`).
- Voice agent: Gemini Live (reference default `gemini-3.8-live`)
- Fast reads during the sweep: Gemini Flash (`gemini-3.8-flash`)
- Accurate pass after the sweep: the current Gemini Pro model (check the name in AI Studio). Gemini can also take the whole
  sweep video, which helps with timestamps, duplicates and shelf coverage
- `vision.SpineReader` is an interface. Block 2 runs Gemini and Claude (optional `ANTHROPIC_API_KEY`) on the
  same 3 shelves and scores both against the hand-read titles. Keep whichever is more accurate and less often confidently wrong. Record the result in the failure log
- Boxes used to measure spines in cm: compare model boxes with OpenCV spine-edge detection in Block 2 and keep the tighter one

```
PHONE (browser, HTTPS via cloudflared)
 ├─ mic PCM16 ───────────────────────────────▶ server ─▶ Gemini Live (voice agent)
 ├─ low-res stream 512px @1fps ──────────────▶ server ─▶ Gemini Live (what the agent sees)
 ├─ high-res keyframes 1920px @~3fps + quality metrics ▶ server ─▶ runs/<id>/frames/*.jpg
 ├─ MediaRecorder full video (uploaded at end) ▶ runs/<id>/sweep.webm  (timestamps for frame_ref)
 └─ in-browser checks: blur (Laplacian var), glare (% saturated), pan speed (frame diff)
        └─ when tripped → server injects "[CAPTURE: blurry on shelf A2]" → agent speaks

SERVER live path (during the sweep)
 ├─ Live tools: set_shelf(id) · log_item(desc) · record_user_fact(ref, fact)
 │              request_recapture(shelf, reason) · end_sweep()
 ├─ fast reader: Gemini Flash on 1 keyframe every ~2 s → provisional spines/items → UI
 └─ coverage tracker: shelves announced vs shelves with readable frames

SLOW PATH (after end_sweep, target < 4 min, each stage = module + JSON + CLI)
 keyframes → shelves → spines → identify → measure → price → items → room → assemble → report
```

| Stage | Input → output | Model / library |
|---|---|---|
| `keyframes` | frames + metrics → best frames per shelf segment | OpenCV sharpness scores |
| `shelves` | frames per shelf → straightened panorama per shelf row | OpenCV stitcher (planar) + ArUco homography |
| `spines` | panorama → spine boxes (upright + flat/stacked), crops | Gemini Pro bbox detection (`box_2d`) |
| `identify` | crop → literal text, then catalogue match | Gemini Pro (text it sees only) → Google Books + Open Library → rapidfuzz check |
| `measure` | boxes + scale → height/thickness cm, shelf run m | ArUco px→cm; catalogue dimensions cross-check |
| `price` | identified books → new + used, sourced | Serper Shopping (gl=country), eBay Browse API (used), frankfurter.app FX |
| `items` | keyframes → deduplicated non-book items, dimensions, price range | Gemini Pro detection; Serper Shopping p25–p75 |
| `room` | keyframes → L/W/H, floor/wall/shelved area | VGGT/MASt3R point cloud + ArUco scale + RANSAC planes (fallback: Depth Pro) |
| `assemble` | all stage JSON → `claim_packet.json`, totals **in code**, review queue | Pydantic |
| `report` | packet → `report.html` with frame thumbnails and price links | Jinja2 |
| `eval` | packet + `ground_truth.yaml` → pass-bar table | Python |

## 1a. Block 2 findings (2026-11-27, Mixkit stock frames; answer key = Claude Code's reading, user to verify)

| Finding | Evidence | Decision |
|---|---|---|
| Gemini unusable for the slow path today | 3.8-flash: 503 overload, then 504 after 120 s on one frame; 2.5-pro retired; 4-* no quota | Claude for vision; Gemini only for Live voice (`gemini-3.8-live` works on `v1alpha`) |
| One call per full frame skips whole shelves | Opus 1 call: 113 spines; 4 tiles: 192 on the same frame | Tile wide images (vertical strips ≤ 800 px); live agent directs a close pan per shelf |
| Tile seams split spines; area IoU misses them | 245 raw → 192 after merging by horizontal span | `vision.merge_pieces` (x-overlap + vertical contact) |
| Haiku 5.5 gives confident wrong titles | "Amores perros" for printed "Amarres perros", plus 3 more on a 16-book crop | Haiku is not used for reading. Sonnet 5.5 reads; Opus 5.5 re-reads uncertain spines |
| Sonnet/Opus counts on single-shelf crops | 16/16 and 20/20 (Opus), 15/16 and 20/20 (Sonnet) | Spine count looks feasible per shelf; to confirm on own shelves |
| Identification (spines → identify) on 3 crops, 61 books | 29 identified, **0 confidently wrong**; misses are catalogue gaps, one author misread (rejected), and unreadable spines | Thresholds kept; catalogue coverage is the main recall limit |
| Google Books 429s without a key | 62 lookups refused; stage took > 10 min with retries | Circuit breaker + optional `GOOGLE_BOOKS_API_KEY`; Open Library alone misses Spanish translations |
| Cost / latency | Sonnet read $0.054 for 3 shelf images; Opus re-reads $0.13 for 15 spines; identify 19 s | ≈ $0.003 per book → ≈ $0.60 per 200-book sweep |
| Google Books key added | Identified 29 → 36–37 of 61; 25/33 matched volumes list a height | Catalogue heights become rulers when no marker is visible |
| Scale from catalogue-height references (no marker) | Leave-one-out height error: 3.5–4.9% on kept references; 7.2% including dropped other-edition records (e.g. *La herencia* listed 17 cm, shelf copy ~23 cm) | `scale.catalogue_scale`: median px/cm, drop refs > 15% off, ≥ 3 refs; marker homography used when visible |
| **Measured fix:** overlapping neighbour boxes inflate thickness | Before: summed box widths exceeded the visible shelf by 10–33%; thickness MAPE 12.9% (n=4 catalogue thicknesses); F03 shelf run 0.69 m in a 0.52 m view. After cutting overlaps at the strongest vertical edge: MAPE 11.3%, F03 shelf run 0.52 m | `measure.resolve_overlaps`. n=4 is too small; the real check is 20 tape-measured spines |
| Run-to-run variation | Identified count 36 vs 37 and *La búsqueda* in/out between identical runs (no temperature control on current Claude models). Spine count also varies: crop 1 read as 16 then 15 (two thin unreadable spines merged) | Report one final run as-is; note the variation. Possible fix: second detection pass or edge-based split of wide boxes |
| Pricing (Serper, IN + US) on 32–36 identified Mexican Spanish books | IN replacement 12 (6 local, 6 converted from US), used 6–7 (all converted); US replacement 8–11. Problems found and fixed: audiobook seller passed (Audiobooks.com) → digital-seller exclusion; 2-word titles dropped because listings omit authors → exact-main-title rule; single query missed books → spine + catalogue queries merged; "novela gráfica" editions → excluded. New < ½ used flagged for review (likely unlabelled ebook) | Coverage is limited by market availability of these books, not by filters; Indian-market books should do better |
| Non-book items (room clip, 10 sharpest frames, one Opus multi-frame call) | 10–11 item lines / 23–27 units: bookcases, tables, chairs, storage boxes, signs; window correctly excluded. All 10 priced as sourced p25–p75 ranges after fixes. Fixed: product noun taken from the query's last word ("holder", "vinyl") → noun synonym groups; model asked owners about counts → questions limited to value-relevant facts video cannot show; ranges on < 3 listings → review | Cross-frame grouping uncertain (chairs split into 3 groups that may overlap); no human item list for this stock room. Art → needs_appraisal path not yet exercised (no art in clip). Dimensions only with a marker in frame (none here) |
| Room geometry (Depth Pro + rotation chaining + RANSAC planes; room clip) | Single frame: camera height 0.96 m, back wall ~7 m, FOV 58.6°, plausible top-down. Stage on the clip (a forward walk, not a turn): 4 frames chained, 71° coverage → dimensions correctly left empty, confidence 0.13, 4 review reasons. Bug found: `np.linalg.svd` full matrices built a 45k × 45k U (process killed, exit 137, > 10 GB) → `full_matrices=False`, peak 0.84 GB. Depth Pro fp16 on M5: 1.9 GB, ~5 s/frame; stage 42 s | Design kept: live agent asks for one slow turn on the spot + tilt to the ceiling; rotations from images (no gyro dependency); scale from marker, else books, else flagged uncalibrated. **Not validated on any real room yet**; first real sweep is the test |
| Cold end-to-end (spines → report, 3 crops, 59–61 books, empty HTTP cache) | 91 s post-sweep (spines 10 s, identify 38 s, measure 0.02 s, price 42 s); $0.23 model + search cost | Well inside the 5-min target at this size; price stage is the slowest (sequential-ish Serper calls) |

## 1b. Locale and devices

**Devices: iPhone (Safari) and Android (Chrome).** The main path must work in both browsers with no native app:
- Camera: `getUserMedia` asks for 3840×2160 and falls back to 1920×1080. High-res keyframes are captured from a canvas
  (Safari has no ImageCapture). MediaRecorder records mp4 on iOS and webm on Android; the server accepts both.
- Audio needs a tap to start (iOS AudioContext rule). HTTPS via a `cloudflared` tunnel for both phones.
- LiDAR isn't available to Safari, so the room uses marker scale + reconstruction on both phones.
- Optional cross-check on Android only: WebXR position tracking for room size. Not on the critical path.
- Demo: whichever phone gets the higher spine-read rate in Block 2. Record `device` from the user agent.

**Main locale: India, INR. Second locale: United States, USD** (`--country IN|US`; nothing hardcoded).

| | India (IN, INR) | United States (US, USD) |
|---|---|---|
| Replacement (new) | Serper Shopping `gl=in` (Amazon.in, Flipkart, Bookswagon…) | Serper Shopping `gl=us` (Amazon, B&N, Bookshop…) |
| Used value | Used listings in Shopping `gl=in` if any; **otherwise eBay US used → INR, `converted: true`** (eBay India closed in 2021; OLX/Bookchor have no API) | eBay Browse API `EBAY_US`, condition USED (native) |
| Non-book items | Serper `gl=in` (Amazon.in, Flipkart, Pepperfry, Urban Ladder) | Serper `gl=us` |
| FX | frankfurter.app ECB rate (INR included), date recorded | same |
| Appraisal threshold | ₹10,000 per book (configurable) | US$120 (same value, converted) |

**eBay is optional** (checked 2026-11-27 with live Serper searches). Serper Shopping results have only
title/source/price/link, **no condition field**. US results include used-book sellers (ThriftBooks, AbeBooks). India results
had 0 used listings, but new Amazon.in prices were good.
- eBay keys set → used price = eBay listings with condition USED; condition is stated per listing.
- No eBay keys → used price = Serper `gl=us` listings from used-book sellers; `condition_assumed: "used – inferred from seller,
  not stated"`; every such line goes to the review queue.
- Listing filters before the median: fuzzy title match, drop ebooks / other-language editions (unless the spine is in that
  language) / outliers (median absolute deviation). The live check showed a ₹3,999 and a $500 outlier, plus Spanish, German and Bhojpuri editions.

India assumptions to state in the README:
- Replacement cost = cheapest new listing of the **same work** in India (Indian editions included), unless the spine shows a
  specific edition or publisher. Then that edition only.
- Used value in India will mostly be **converted** from US listings. That is labelled honestly, not hidden.
- Indian-publisher books have thinner catalogue coverage (Google Books / Open Library), so expect more unidentified or unpriced lines.
  Those go to the review queue, never guessed.
- Spines in Indic scripts: the literal text is kept in an extra field `spine_text` (adding fields is allowed). The book is `identified` only if a
  catalogue match passes the same fuzzy check.
- The 15 hand-checked prices must use the **same source types**: Google Shopping India for new, eBay US converted for used.

## 2. Rules that stop the system inventing facts (enforced in code)

1. **Titles:** the vision model returns only text it can see. A book is `identified` only if a catalogue hit fuzzy-matches
   that text (title ratio ≥ 85 and author match when an author is visible). Otherwise it's `unidentified` and keeps its dimensions.
2. **Edition and ISBN:** filled only when the publisher is visible on the spine and matches the catalogue record. Otherwise empty.
3. **Prices:** the only numbers come from API responses. Each stores source, url, retrieved_at, condition.
   Code takes the median of title-matched listings and cites the listing closest to the median. No local price → convert using
   dated ECB rates, `converted: true`. No price at all → empty, counted in `excluded_from_totals`.
4. **Appraisal (`needs_appraisal`, not priced, not in totals):** published before 1950, signed or first edition (from voice),
   leather or antiquarian cues, any median price > threshold (equivalent of US$150), all art unless the user says it's a print.
5. **Totals:** computed only in `assemble.py`. A unit test checks they equal the sum of the lines.
6. **Review queue:** any line with confidence < 0.7, a measured vs catalogue dimension difference > 15%, a converted price,
   an unreadable spine, or appraisal status. Each entry gets a reason.

## 3. Metric scale (in priority order, `scale_method` recorded)

1. Printed **ArUco marker** of known size (repo: `assets/marker_10cm.pdf`) on a shelf front → `solvePnP` gives
   px/cm and camera angle on the shelf face, and the scale for the room reconstruction.
2. **Catalogue dimensions** of identified books (Open Library `physical_dimensions`, Google Books `dimensions`) as a cross-check.
3. Shelf width the user says aloud / standard book formats as a fallback (low confidence, flagged).

Room: wall area = gross (perimeter × height). Openings are reported separately. Shelved wall area = sum of shelf-unit
front faces. Non-rectangular rooms: floor outline from the top-down wall projection, using the shoelace formula.

## 4. Timeline

| # | Block | h | Exit criterion |
|---|---|---|---|
| 0 | Run the reference app locally, fill in the keep/change table above | 1 | Done reading; run it to confirm |
| 1 | **Ground truth before tuning:** count, titles, 20 spines, tape-measured room, 8+ items, 15 prices on Serper/eBay source types | 2 | `ground_truth.yaml` |
| 2 | Spikes: test sweep video; Gemini spine boxes on 3 frames; marker scale; VGGT vs Depth Pro room | 2.5 | Option chosen for each risk, with numbers |
| 3 | Books: stitch → detect → measure → identify (offline on recorded sweep) | 4 | Count within 5%, titles ≥ 70% |
| 4 | Pricing + second country + appraisal rules | 2 | 15-price check |
| 5 | Items + room | 2.5 | Area pass bars |
| 6 | Live agent + UI (two-stream camera, tools, capture checks, live inventory) | 3 | End-to-end sweep |
| 7 | Assemble, report, review queue, eval | 1 | Pass-bar table |
| 8 | Real sweeps; fix worst error with before/after numbers | 1.5 | Failure log material |
| 9 | README, architecture note, failure log, cost and latency, one-take demo video | 1.5 | 6 deliverables |

Slack: about 4 h.

## 5. Risks

| Risk | Fallback |
|---|---|
| Stitching fails | Match spine-text order between neighbouring frames |
| Room measurement misses the pass bar | Depth Pro + marker; report the miss with numbers |
| Thin spines | Agent asks the user to step closer (live, same pass) |
| No local listings | Convert from US/UK, label converted |
| Packet takes > 5 min | asyncio fan-out, price cache, identify during the sweep |
