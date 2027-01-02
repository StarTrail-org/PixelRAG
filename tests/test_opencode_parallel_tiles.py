import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_parallel_screenshots_return_their_own_tiles(tmp_path):
    plugin_dir = tmp_path / "plugin"
    plugin_dir.mkdir()
    source = Path(__file__).resolve().parents[1] / "plugin" / "opencode" / "index.js"
    shutil.copyfile(source, plugin_dir / "index.js")
    (plugin_dir / "package.json").write_text('{"type":"module"}')

    stub = plugin_dir / "node_modules" / "@opencode-ai" / "plugin"
    stub.mkdir(parents=True)
    (stub / "package.json").write_text('{"type":"module","exports":"./index.js"}')
    (stub / "index.js").write_text(
        "export const tool = (definition) => definition;\n"
        "const schema = { describe: () => schema, optional: () => schema };\n"
        "tool.schema = { string: () => schema, number: () => schema };\n"
    )

    script = plugin_dir / "test.mjs"
    script.write_text(
        r"""
import assert from "node:assert/strict"
import { mkdirSync, utimesSync, writeFileSync } from "node:fs"
import { join } from "node:path"
import { PixelbrowsePlugin } from "./index.js"

const output = process.argv[2]
const first = join(output, "first.tiles")
const second = join(output, "second.tiles")
for (const dir of [first, second]) {
  mkdirSync(dir, { recursive: true })
  writeFileSync(join(dir, "tile_0000.jpg"), "")
}
utimesSync(first, 1, 1)
utimesSync(second, 2, 2)

let finishFirst
const firstFinished = new Promise((resolve) => { finishFirst = resolve })
const $ = (strings, ...values) => ({
  async quiet() {
    if (strings[0] === "which pixelshot") return { stdout: Buffer.from("") }
    const target = values[0][0]
    if (target === "first") {
      await firstFinished
      return { stdout: Buffer.from(`log\r\n${second}\r\n${first}\r\n${output}/missing.tiles\r\ndone\r\n`) }
    }
    if (target === "second") {
      setImmediate(finishFirst)
      return { stdout: Buffer.from(`${second}\n`) }
    }
    return { stdout: Buffer.from("no tile path\n") }
  },
})

const { tool: { screenshot } } = await PixelbrowsePlugin({ $ })
const [firstResult, secondResult] = await Promise.all([
  screenshot.execute({ target: "first", output }, {}),
  screenshot.execute({ target: "second", output }, {}),
])
assert.match(firstResult, /first\.tiles[/\\]tile_0000\.jpg/)
assert.doesNotMatch(firstResult, /second\.tiles/)
assert.match(secondResult, /second\.tiles[/\\]tile_0000\.jpg/)

const fallbackResult = await screenshot.execute({ target: "fallback", output }, {})
assert.match(fallbackResult, /second\.tiles[/\\]tile_0000\.jpg/)
"""
    )
    result = subprocess.run(
        ["node", str(script), str(tmp_path / "output")],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
