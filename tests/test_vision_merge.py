from claimagent.vision import drop_edge_slivers, merge_pieces, vertical_tiles


def _b(x0, y0, x1, y1, o="upright", legible=False, text=""):
    return {"bbox_px": [x0, y0, x1, y1], "orientation": o, "legible": legible, "spine_text": text}


def test_edge_slivers_from_neighbouring_shelf_are_dropped():
    shelf = [_b(10 * i, 100, 10 * i + 9, 400) for i in range(5)]           # full spines, 300 px tall
    below = [_b(10 * i, 560, 10 * i + 9, 600) for i in range(5)]            # tops of the next shelf, cut by the edge
    out = drop_edge_slivers(shelf + below, h=600)
    assert len(out) == 5 and all(b["bbox_px"][1] == 100 for b in out)


def test_tall_book_touching_edge_is_kept():
    shelf = [_b(10 * i, 100, 10 * i + 9, 400) for i in range(5)] + [_b(60, 0, 70, 380)]
    assert len(drop_edge_slivers(shelf, h=600)) == 6


def test_flat_books_and_small_sets_untouched():
    books = [_b(0, 580, 200, 600, o="flat"), _b(0, 100, 10, 400)]
    assert len(drop_edge_slivers(books, h=600)) == 2


def test_tiles_cover_width_and_merge_seam_duplicates():
    tiles = vertical_tiles(1600, 600, 800)
    assert tiles[0][0] == 0 and tiles[-1][2] == 1600 and len(tiles) == 2
    a, b = _b(780, 100, 800, 400, legible=True, text="X"), _b(781, 100, 801, 400)
    assert len(merge_pieces([a, b])) == 1
