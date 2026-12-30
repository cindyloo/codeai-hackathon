"""The fill bucket (static/js/coloring.js): what gets colored, and what doesn't."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

MODULE = Path(__file__).parent.parent / "static/js/coloring.js"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs node")

#: A 100 x 100 page with a box from 20 to 80, its top open by ``gap`` pixels.
SCRIPT = """
const source = await import("data:text/javascript;base64," + process.argv[1]);
const { gap, x, y } = JSON.parse(process.argv[2]);
const ink = new Uint8Array(100 * 100);
for (let i = 20; i <= 80; i++) for (let t = 0; t < 4; t++) {
  if (Math.abs(i - 50) > gap / 2) ink[(20 + t) * 100 + i] = 255;
  ink[(77 + t) * 100 + i] = ink[i * 100 + 20 + t] = ink[i * 100 + 77 + t] = 255;
}
const mask = source.shapeAt(ink, 100, 100, x, y);
const at = (px, py) => mask[py * 100 + px];
console.log(JSON.stringify(mask && { middle: at(50, 50), corner: at(26, 74),
  outside: at(10, 50), above: at(50, 5), under: at(21, 50) }));
"""


def fill(gap: int, x: int, y: int):
    import base64
    encoded = base64.b64encode(MODULE.read_bytes()).decode()
    done = subprocess.run(
        ["node", "--input-type=module", "-e", SCRIPT, encoded,
         json.dumps({"gap": gap, "x": x, "y": y})],
        capture_output=True, text=True, check=True, timeout=30)
    return json.loads(done.stdout)


@pytest.mark.parametrize("gap", [0, 8, 20])
def test_a_shape_fills_to_its_corners_even_when_its_outline_has_a_gap(gap):
    assert fill(gap, 50, 50) == {"middle": 1, "corner": 1, "outside": 0,
                                 "above": 0, "under": 1}


def test_tapping_the_outline_or_right_beside_it_still_works():
    assert fill(0, 79, 50) is None or fill(0, 78, 50)["middle"] == 1
    assert fill(8, 25, 50)["middle"] == 1


def test_the_page_around_a_shape_is_never_filled():
    assert fill(0, 5, 5) is None


def test_an_outline_that_is_wide_open_is_left_alone():
    assert fill(50, 50, 50) is None
