# Architecture: Library Contents Claim Agent

One continuous phone sweep → a traceable, priced claim packet. A live voice agent directs the capture. Separate
offline stages identify, measure and price after the sweep. Every stage writes JSON to `runs/<sweep_id>/stages/`
and can be re-run on its own (`claimagent stage <name> --run <id>`).

```mermaid
flowchart LR
  subgraph Phone["Phone browser (HTTPS tunnel)"]
    CAM[Camera + mic] --> Q[Blur / glare / motion<br/>per 0.5 s]
  end
  CAM -- "640 px @1 fps + 16 kHz audio (WS)" --> LIVE
  CAM -- "≤2560 px keyframes ~3 fps (HTTP)" --> FR[(frames/ + index)]
  Q -- quality --> MON[Capture monitor]
  subgraph Server["FastAPI server"]
    LIVE["Gemini Live<br/>voice agent + tools"] -- "set_shelf · log_item · record_user_fact<br/>skip_shelf · room turn · finish" --> EV[(events.jsonl)]
    MON -- "[CAPTURE MONITOR] notes" --> LIVE
    QR["Haiku quick read<br/>(provisional, every 3 s)"] -- "[LIVE READ] unreadable" --> LIVE
    COV[Coverage check<br/>missing/thin shelves] --> LIVE
  end
  FR --> KF[keyframes] --> SH[shelves<br/>stitch panorama] --> SP[spines<br/>Sonnet read] --> ID[identify<br/>catalogue match + Opus re-read] --> ME[measure<br/>cm from scale] --> PR[price<br/>Serper + FX, IN and US]
  FR --> IT[items<br/>Opus multi-frame + Serper] 
  FR --> RM[room<br/>Depth Pro + rotation chain]
  PR & IT & RM --> AS[assemble<br/>totals in code + review queue] --> RE[report.html]
  AS -- "summary text built in code" --> LIVE
```

## Which model does what

| Job | Model / tool | Why |
|---|---|---|
| Live conversation, directing the sweep, tool calls | Gemini Live `gemini-3.8-live` (`v1alpha`) | Real-time voice in/out with video; Claude has no real-time voice API |
| Provisional live inventory, "step closer" warnings | Claude Haiku 5.5 | Cheap (~$0.001/call). Never feeds the packet: it produced confident wrong titles in testing |
| Spine detection + literal text reading | Claude Sonnet 5.5 on ≤800 px vertical tiles | 0 confident wrong titles on test crops; tiles needed (one full-frame call skipped whole shelves) |
| Second reading of uncertain spines | Claude Opus 5.5 | Re-reads only unmatched/partial spines; disagreement → unidentified |
| Book identity | Google Books + Open Library, rapidfuzz rules **in code** | Title ≥ 92 after normalisation; visible author must match; edition/ISBN only if the spine's publisher matches |
| Non-book items | Claude Opus 5.5, one call over ~10 sweep frames | Lists each item once across frames; quantity for identical items |
| Room geometry | Apple Depth Pro (local, fp16) + OpenCV | Per-pixel depth for shape only; scale corrected below |
| Stitching, marker, rotations, planes | OpenCV (Stitcher SCANS, ArUco, ORB homography, RANSAC) | Deterministic and tested |

## Where metric scale comes from (recorded per line as `measure_method` / `scale_method`)

1. **Printed ArUco marker** (10 cm, `assets/marker_10cm.pdf`) taped to a shelf edge. A homography maps spine boxes
   to centimetres and handles camera tilt.
2. **Books of known height:** identified books whose Google Books record lists a height act as rulers (median px/cm,
   references > 15% off dropped as other editions, ≥ 3 required). A reference book is measured from the others.
   Leave-one-out height error on test shelves: 3.5–4.9%.
3. **Standard trade-paperback height** (21.5 cm) as a last resort. Flagged for review.

Room: Depth Pro gives shape. Its scale is replaced by marker distance (solvePnP vs depth) or book heights. The camera
rotations of the turn-on-the-spot pan come from image homographies (no gyroscope needed). Under 300° of coverage, or
with no ceiling in view, dimensions and areas are left empty and the reason goes to the review queue.

## Where prices come from

No language model ever produces a price. **Serper.dev Google Shopping** in the policyholder's market (`gl=in`, INR)
gives new listings. Used-book sellers (ThriftBooks, AbeBooks…) give used listings. Missing markets fall back to US
listings converted at the **ECB rate via frankfurter.dev** (dated, labelled `converted`). Filters: title match, no
ebooks, audiobooks, sets or other-language editions, outliers outside 0.4–2.5× the median. The cited amount is the
**real listing closest to the median**, so the URL shows the number. Rare, signed, pre-1950 and > US$120 books, and
unconfirmed art, are `needs_appraisal` with no price. The same books are re-priced for the US
(`stages/price_US.json`) to show locale is a setting.

## Guarantees enforced in code

Totals are computed only in `stages/assemble.py` (unit-tested). Empty means unknown. Every book and item has a
`frame_ref` to a saved frame or panorama, and every price has a URL and retrieval date. Every uncertain line is in
the review queue with its reasons. Cost and latency are logged per call (`stats.jsonl`) and shown in the report.
Measured on a cold run: **91–105 s post-sweep, about $0.23 per 60 books**.
