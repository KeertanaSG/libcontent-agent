# Library Contents Claim Agent

A live voice-and-vision agent that inventories and values a home library from one continuous phone camera sweep, and
produces a traceable claim packet (`claim_packet.json` + `report.html`).

One phone sweep of a home library gives you:
- **books:** each one counted, read from its spine, matched to a real catalogue record and measured in cm;
- **prices:** replacement and used value in the policyholder's currency, each with a source, URL and date;
- **other items:** furniture, lamps, art and electronics, detected and priced;
- **the room:** floor, wall and shelved-wall area;
- **a review queue:** every line the system is unsure of.

A voice agent (Gemini Live) guides the capture as it happens. Background stages then build the packet, with every
total computed in code from the lines.

Design: [PLAN.md](PLAN.md) · Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · Results:
[docs/BENCHMARK.md](docs/BENCHMARK.md) · Change log: [docs/CHANGELOG.md](docs/CHANGELOG.md)

## Results so far (public development data)

These come from public labelled datasets. The graded numbers come from a real room with tape-measured ground truth
(`ground_truth/`).

| Measure | Brief's bar | Development result |
|---|---|---|
| Book count | within 5% | 6.4% mean error on clear shelf photos, 8.5% including blur and fast panning; hand-counted shelves exact (16/16, 20/20) |
| Titles | ≥ 70% correct, ≤ 3% wrong | reading 90.2% correct / 0.8% wrong (273 spines); catalogue match 67.3% / 2.0% (150 spines) |
| Non-book items | ≥ 80% found | 81% (25/31 labelled items, 3 homes) |
| Floor area | within 10% | 3 of 5 laser-scanned rooms within 10%; not yet reliable |
| Wall area | within 15% | 3 of 4 rooms within 15% |
| Room height | — | within 3% on 4 of 4 rooms |
| Claim packet | totals add up, traceable | 12/12 packets pass `eval/check_packet.py` |
| Time to packet | under 5 min | 15–105 s |

Spine dimensions and price accuracy need the real room: a tape measure, the marker, and hand-checked prices.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env        # add GOOGLE_API_KEY (Gemini Live voice), ANTHROPIC_API_KEY (vision), SERPER_API_KEY
                            # (shopping prices), GOOGLE_BOOKS_API_KEY (catalogue; optional but strongly recommended)
uv run pytest -q            # 39 unit tests: totals, matching rules, pricing filters, scale, room geometry, phone
                            # orientation, wall fitting
```

The first room measurement downloads Depth Anything V2 Metric Indoor (Large, ~1.3 GB) from Hugging Face; allow a few
minutes once.

Print the scale marker: open `assets/marker_10cm.pdf`, print at **100% / Actual size**, measure the black square, and put
the measured value in `MARKER_SIZE_CM`. Regenerate with `uv run python assets/make_marker.py`.

### Run the live app (phone)

```bash
uv run uvicorn app.server:app --host 127.0.0.1 --port 8080
cloudflared tunnel --url http://127.0.0.1:8080     # phones need HTTPS for camera + mic; open the printed URL
```

On the phone: open the tunnel URL, tap **Start live sweep**, allow camera, microphone and (on iPhone) motion sensors,
and follow the agent.
- **Shelves:** it assigns shelf labels (A1, A2 …: bookcase letter, then shelf number from the top) and warns about
  blur, glare and unreadable spines.
- **Owner questions:** it asks about art, for example whether a portrait is an original or a print.
- **Room turn:** at the end it asks you to prop the marker facing the middle of the room, turn slowly on one spot with
  a little floor in view, and tilt up to the ceiling.

The phone's orientation sensor is sent with every frame. It tracks the turn even past blank walls, and the room's
scale comes from the marker. The packet link appears on screen when
it is ready, and the agent reads the summary aloud. Everything for the sweep lands in `runs/<sweep_id>/`.

Without a phone, `uv run python spikes/smoke_live.py` drives the same server by text with frames from a saved run.

**Upload mode** (testing, or when a live sweep is not possible): on the start screen choose *Upload photos or videos
instead*. Each file becomes one shelf (U1, U2… in the order chosen; videos are sampled at 3 frames/s), and an optional
room video is treated as the room turn. The same pipeline builds the packet. There is no voice guidance or capture
coaching in this mode, so the graded sweep uses the live flow.

### Run the offline pipeline on a saved sweep

```bash
# optional: build a run from a recorded video (for development; the demo uses the live app)
uv run python -m claimagent.ingest_video sweep.mp4 --id test1 --country IN

uv run claimagent pipeline --run test1                    # all stages
uv run claimagent stage identify --run test1              # one stage
uv run claimagent stage price --run test1 --country US    # same books, second locale
uv run claimagent stats --run test1                       # latency per stage, cost per sweep
uv run python eval/eval.py --run test1 --truth ground_truth/my-library.yaml
```

## Layout

```
app/                    live sweep server (FastAPI) + phone page
claimagent/
  config.py             settings and locales (country -> currency, shopping and eBay markets)
  schema.py             claim_packet.json model (brief's contract + additive fields)
  runs.py               on-disk layout of one sweep (runs/<id>/)
  instrument.py         latency and cost logging per stage / call
  ingest_video.py       recorded video -> run folder (development aid)
  stages/               keyframes, shelves, spines, identify, measure, price, items, room, assemble, report
  templates/            report.html template
eval/eval.py            packet vs ground truth -> pass-bar table
eval/bench.py           reading / counting / identification benchmarks (public labelled data)
eval/arkit_room.py      room + item benchmark on laser-scanned homes (ARKitScenes)
eval/depth_check.py     depth-model accuracy vs laser depth
eval/price_check.py     pricing coverage and consistency on 30 real books (IN + US)
eval/check_packet.py    packet validator: contract, totals, frames on disk, price evidence
ground_truth/           ground-truth template (fill before tuning)
assets/                 printable ArUco scale marker
tests/
```

## Rules the code enforces

- Titles come from text visible on the spine and are accepted only when a catalogue record fuzzy-matches that text.
  Unreadable spines are logged as unidentified with their dimensions.
- Prices come only from live API responses (Serper Google Shopping; eBay Browse API optional), each with source, URL, retrieval
  date and assumed condition. Conversions use dated ECB rates and are labelled `converted`. No model writes a price.
- Rare, signed, antiquarian, over-threshold books and unconfirmed art are `needs_appraisal`, never auto-priced.
- Totals are computed in `claimagent/stages/assemble.py` from the lines. A test checks they add up.

## Tools and models used

| Role | Tool |
|---|---|
| Voice agent | Gemini Live (`gemini-3.8-live`) |
| Spine reading | Claude Sonnet 5.5 |
| Re-reading uncertain spines, item detection | Claude Opus 5.5 |
| Provisional reads during the sweep | Claude Haiku 5.5 |
| Room depth | Depth Anything V2 Metric Indoor (Large), via transformers |
| Shelf stitching, ArUco scale marker, feature matching | OpenCV |
| Title matching | rapidfuzz |
| Book catalogue | Google Books, Open Library |
| Shopping prices | Serper.dev (Google Shopping) |
| Currency conversion | frankfurter.dev (ECB rates) |

Benchmarks use public data: book-spine-ocr (reading), Open Shelves (counting) and Apple ARKitScenes (rooms and items:
laser-scanned homes).

Built with help from Claude Code.

## Reference app: kept, changed, thrown away

See [PLAN.md §0](PLAN.md#0-reference-app-what-we-keep-change-and-throw-away).
