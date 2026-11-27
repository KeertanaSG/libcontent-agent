"""Pipeline stages, in order. Each module exposes `run(run: Run, settings: Settings) -> dict`,
reads earlier stage JSON from runs/<id>/stages/ and writes its own. They can be run one at a time from the CLI.

Book stages enrich the same book ids in separate files (spines -> identify -> measure -> price);
assemble merges them by id. That keeps each step testable against ground truth on its own.
"""

STAGE_ORDER = [
    "keyframes",   # frames/index.jsonl -> best frames per shelf segment
    "shelves",     # -> straightened panorama per shelf row + marker scale
    "spines",      # -> spine boxes (upright + flat), crops
    "identify",    # -> literal spine text, catalogue match, status
    "measure",     # -> spine height/thickness cm, shelf run
    "price",       # -> replacement + used prices with sources
    "items",       # -> non-book items with dimensions and price ranges
    "room",        # -> room dimensions and surface areas
    "assemble",    # -> claim_packet.json (totals in code)
    "report",      # -> report.html
]
