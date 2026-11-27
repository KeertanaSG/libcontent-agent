"""Write assets/marker_10cm.pdf: one ArUco marker (DICT_4X4_50, id 0) drawn as vector squares on an A4 page.

Vector output prints at an exact physical size when "Actual size / 100%" is chosen. After printing, measure the black square
with a ruler and set MARKER_SIZE_CM in .env to the measured value.

  uv run python assets/make_marker.py [--size-cm 10] [--id 0]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

PT_PER_CM = 72 / 2.54
A4_W, A4_H = 595.28, 841.89
DICTIONARY = cv2.aruco.DICT_4X4_50


def marker_bits(marker_id: int) -> list[list[int]]:
    """Marker as a grid of 0/1 cells including the 1-cell black border (6x6 for a 4x4 dictionary)."""
    dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY)
    cells = dictionary.markerSize + 2
    img = cv2.aruco.generateImageMarker(dictionary, marker_id, cells)  # 1 px per cell
    return [[1 if img[r, c] == 0 else 0 for c in range(cells)] for r in range(cells)]  # 1 = black


def pdf_bytes(bits: list[list[int]], size_cm: float, marker_id: int) -> bytes:
    n = len(bits)
    side = size_cm * PT_PER_CM
    cell = side / n
    x0, y0 = (A4_W - side) / 2, (A4_H - side) / 2 + 60
    ops = ["0 g"]
    # Merge each row's black cells into runs and overlap neighbours slightly, so renderers leave no white
    # anti-aliasing seams between cells (seams break marker detection). Overlap stays inside black areas only.
    eps = 0.15
    for r, row in enumerate(bits):
        c = 0
        while c < n:
            if not row[c]:
                c += 1
                continue
            start = c
            while c < n and row[c]:
                c += 1
            y = y0 + side - (r + 1) * cell  # PDF origin is bottom-left; rows go downward from the marker top
            below = r + 1 < n and all(bits[r + 1][start:c])
            ops.append(f"{x0 + start * cell:.3f} {y - (eps if below else 0):.3f} "
                       f"{(c - start) * cell:.3f} {cell + (eps if below else 0):.3f} re f")
    # 5 cm check ruler under the marker
    ry = y0 - 50
    ruler = 5 * PT_PER_CM
    ops.append(f"0.8 w {x0:.3f} {ry:.3f} m {x0 + ruler:.3f} {ry:.3f} l S")
    for i in range(6):
        x = x0 + i * PT_PER_CM
        ops.append(f"{x:.3f} {ry - 6:.3f} m {x:.3f} {ry + 6:.3f} l S")
    text = [
        (y0 - 80, f"ArUco DICT_4X4_50 id {marker_id}. Black square must measure {size_cm:.1f} cm."),
        (y0 - 96, "Print at 100% / Actual size (no 'fit to page'). Ruler above = 5 cm."),
        (y0 - 112, "Place flat on a shelf edge or front, facing the camera, during the sweep."),
    ]
    for ty, line in text:
        safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        ops.append(f"BT /F1 11 Tf {x0 - 40:.3f} {ty:.3f} Td ({safe}) Tj ET")
    stream = "\n".join(ops).encode()

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {A4_W} {A4_H}] /Contents 4 0 R "
        f"/Resources << /Font << /F1 5 0 R >> >> >>".encode(),
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size-cm", type=float, default=10.0)
    ap.add_argument("--id", type=int, default=0)
    args = ap.parse_args()
    out = Path(__file__).parent / f"marker_{args.size_cm:g}cm.pdf"
    out.write_bytes(pdf_bytes(marker_bits(args.id), args.size_cm, args.id))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
