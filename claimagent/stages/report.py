"""Stage: report. Render claim_packet.json to report.html. Reads only the packet, so the report can never disagree with it.

Input:  claim_packet.json
Output: report.html (frame thumbnails link to the saved frames; prices link to their source URLs)
"""

from __future__ import annotations

from jinja2 import Environment, PackageLoader, select_autoescape

from ..config import Settings
from ..runs import Run

M2_TO_FT2 = 10.7639


def _money(value: float | None, currency: str) -> str:
    return "—" if value is None else f"{currency} {value:,.2f}"


def run(run: Run, settings: Settings) -> dict:
    packet = run.read_json("claim_packet.json")
    if packet is None:
        raise FileNotFoundError("claim_packet.json missing; run the assemble stage first")
    env = Environment(loader=PackageLoader("claimagent", "templates"), autoescape=select_autoescape())
    env.filters["money"] = lambda v: _money(v, packet["sweep"]["currency"])
    html = env.get_template("report.html.j2").render(p=packet, m2_to_ft2=M2_TO_FT2)
    (run.root / "report.html").write_text(html)
    result = {"report": "report.html", "bytes": len(html)}
    run.write_stage("report", result)
    return result
