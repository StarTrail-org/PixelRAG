"""Every crop recipe the plugin documents must work under the installs it recommends.

`pixelshot crop` was added because the plugin's own install advice (`uv tool install`,
`pipx install`) puts Pillow in pixelshot's environment, where the system `python3` cannot
import it — so a documented `python3 -c "from PIL import Image ..."` fails for anyone who
followed that advice. The CLI landed without the three call sites being switched over, which
is the regression these tests exist to catch: nothing else reads this prose, and
`claude plugin validate` checks structure, not whether a snippet runs.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# The files that tell an agent how to crop a tile.
RECIPE_FILES = (
    "plugin/skills/pixelbrowse/SKILL.md",
    "plugin/commands/screenshot.md",
    "plugin/opencode/index.js",
)

# `python3 -c`/`python -c` anywhere near a Pillow import: the broken recipe.
BARE_PYTHON_PILLOW = re.compile(r"python3?\s+-c\b[^\n]*PIL")


@pytest.mark.parametrize("relpath", RECIPE_FILES)
def test_crop_recipe_uses_the_pixelshot_cli(relpath):
    text = (ROOT / relpath).read_text()
    assert "pixelshot crop" in text, (
        f"{relpath} documents cropping but not via `pixelshot crop`; a bare interpreter "
        "cannot import Pillow under an isolated install"
    )


@pytest.mark.parametrize("relpath", RECIPE_FILES)
def test_no_recipe_shells_out_to_a_bare_interpreter_for_pillow(relpath):
    text = (ROOT / relpath).read_text()
    found = BARE_PYTHON_PILLOW.findall(text)
    assert not found, (
        f"{relpath} still imports Pillow through a bare interpreter: {found}"
    )


# The operand order and output flag as the docs spell them; quoting differs per file.
DOCUMENTED_CALL = re.compile(r"pixelshot crop[ \t]+(.+)")


@pytest.mark.parametrize("relpath", RECIPE_FILES)
def test_the_documented_command_is_one_the_cli_accepts(relpath, tmp_path):
    """Docs -> real parser, so renaming the flag or reordering the operands fails here.

    The prose tests above would still pass if `--output` became `--out`.
    """
    from PIL import Image
    from pixelrag_render.render import _crop

    calls = DOCUMENTED_CALL.findall((ROOT / relpath).read_text())
    assert calls, f"{relpath} documents no `pixelshot crop` invocation"

    tile = tmp_path / "tile_0000.jpg"
    Image.new("RGB", (1200, 1568), (200, 40, 40)).save(tile)

    for call in calls:
        words = [w.strip("`\"'") for w in call.split()]
        flag = next((w for w in words if w in ("-o", "--output")), None)
        assert flag, f"{relpath} documents `pixelshot crop` with no output flag: {call}"
        # The documented shape is: tile, x1, y1, x2, y2, then the output flag.
        assert words[0].startswith("<") or words[0].endswith((".jpg", ".png")), (
            f"{relpath} does not pass the tile first: {call}"
        )

        out = tmp_path / "crop.png"
        _crop([str(tile), "0", "0", "800", "800", flag, str(out)])
        with Image.open(out) as cropped:
            assert cropped.size == (800, 800)
        out.unlink()
