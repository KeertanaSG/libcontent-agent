# Library Contents Claim Agent

A live voice-and-vision agent that inventories and values a home library from one continuous phone camera sweep, and
produces a traceable claim packet (`claim_packet.json` + `report.html`).

> Status: work in progress. See [PLAN.md](PLAN.md) for the design, the timeline, and what is built so far.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env        # add GOOGLE_API_KEY (Gemini Live voice), ANTHROPIC_API_KEY (vision), SERPER_API_KEY
                            # (shopping prices), GOOGLE_BOOKS_API_KEY (catalogue; optional but strongly recommended)
uv run pytest -q            # 27 unit tests: totals, matching rules, pricing filters, scale and room geometry
```

The first room measurement downloads Apple Depth Pro (~1.9 GB) from Hugging Face; allow a few minutes once.

Print the scale marker: open `assets/marker_10cm.pdf`, print at **100% / Actual size**, measure the black square, and put
the measured value in `MARKER_SIZE_CM`. Regenerate with `uv run python assets/make_marker.py`.

### Run the live app (phone)

```bash
uv run uvicorn app.server:app --host 127.0.0.1 --port 8080
cloudflared tunnel --url http://127.0.0.1:8080     # phones need HTTPS for camera + mic; open the printed URL
```

On the phone: open the tunnel URL, tap **Start sweep**, allow camera and microphone, and follow the agent. It assigns
shelf labels (A1, A2 … bookcase letter + shelf from the top), warns about blur/glare/unreadable spines, asks about art,
and at the end asks for one slow turn on the spot plus a tilt to the ceiling. The packet link appears on screen when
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
ground_truth/           ground-truth template (fill before tuning)
assets/                 printable ArUco scale marker
tests/
```

## Rules the code enforces

- Titles come from text visible on the spine and are accepted only when a catalogue record fuzzy-matches that text.
  Unreadable spines are logged as unidentified with their dimensions.
- Prices come only from live API responses (Serper Google Shopping, eBay Browse API), each with source, URL, retrieval
  date and assumed condition. Conversions use dated ECB rates and are labelled `converted`. No model writes a price.
- Rare, signed, antiquarian, over-threshold books and unconfirmed art are `needs_appraisal`, never auto-priced.
- Totals are computed in `claimagent/stages/assemble.py` from the lines. A test checks they add up.

## Tools and models used

Gemini Live (voice agent), Gemini Flash / Pro (vision), OpenCV (stitching, ArUco scale), rapidfuzz (title matching),
Google Books + Open Library (catalogue), Serper.dev (Google Shopping), eBay Browse API, frankfurter.app (FX).
Built with help from Claude Code.

## Reference app: kept, changed, thrown away

See [PLAN.md §0](PLAN.md#0-reference-app-what-we-keep-change-and-throw-away).
