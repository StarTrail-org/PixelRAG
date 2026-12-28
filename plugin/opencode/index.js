import { tool } from "@opencode-ai/plugin"
import { existsSync, readFileSync, readdirSync, statSync } from "node:fs"
import { join } from "node:path"

const DESCRIPTION = `Screenshot a web page or document with pixelshot and read it visually.

Use instead of fetching raw HTML when you need to see what a page looks like,
read visual content (charts, diagrams, infographics, tables), check layouts, or verify UI.

Runs pixelshot (Playwright/CDP) locally and returns the tile image paths — read them
with the Read tool, in order. tile_0000.jpg is the top of the page; higher numbers go
further down. Tiles are rendered at 1568px height for optimal vision-model readability.

If text or details are too small to read, crop the region of interest from a tile and
re-read at full resolution. Use pixelshot's own crop, which runs where Pillow is installed
(a bare python3 cannot import it under an isolated install), and pass the path as an
argument rather than building a program around it:
  pixelshot crop "<tile>" x1 y1 x2 y2 -o "<tile>.crop.png"
Crop to roughly 800x800 or smaller for maximum clarity. The box must stay inside the tile.`

const INSTALL_HINT =
  "`pixelshot` was not found on PATH. Install it (isolated, on PATH): " +
  "`uv tool install pixelrag` (or `pipx install pixelrag`, or `pip install pixelrag`), then retry."

// Newest *.tiles directory under `output` (pixelshot writes <output>/<name>.tiles/tile_NNNN.jpg).
function latestTilesDir(output) {
  if (!existsSync(output)) return null
  const dirs = readdirSync(output)
    .filter((name) => name.endsWith(".tiles"))
    .map((name) => join(output, name))
    .filter((path) => statSync(path).isDirectory())
  if (dirs.length === 0) return null
  return dirs.reduce((a, b) => (statSync(a).mtimeMs >= statSync(b).mtimeMs ? a : b))
}

// tiles.json is the manifest pixelshot writes beside the tiles: the ordered tile
// list, plus `complete`, which is false when the capture could not be trusted to
// cover the whole page. Returns null if it is missing or unreadable, in which case
// the caller falls back to scanning the directory.
function readManifest(tilesDir) {
  try {
    return JSON.parse(readFileSync(join(tilesDir, "tiles.json"), "utf8"))
  } catch {
    return null
  }
}

export const PixelbrowsePlugin = async ({ $ }) => {
  return {
    tool: {
      screenshot: tool({
        description: DESCRIPTION,
        args: {
          target: tool.schema
            .string()
            .describe("URL (http/https), or path to a local HTML file, PDF, or image"),
          output: tool.schema
            .string()
            .optional()
            .describe(
              "Output directory for tiles (default .opencode/pixelbrowse inside the project)"
            ),
          viewportWidth: tool.schema
            .number()
            .optional()
            .describe(
              "Viewport width in px (default 875, mobile/article width). Use 1280 for desktop layouts."
            ),
        },
        async execute(args, context) {
          // Default inside the project: tiles written outside it trip opencode's
          // external_directory permission, which auto-rejects under `opencode run`,
          // so the agent gets tile paths it is not allowed to read.
          const output =
            args.output ?? join(context.worktree ?? context.directory, ".opencode", "pixelbrowse")

          try {
            await $`which pixelshot`.quiet()
          } catch {
            return `ERROR: ${INSTALL_HINT}`
          }

          const cliArgs = [args.target, "--output", output, "--tile-height", "1568"]
          if (args.target.startsWith("http://") || args.target.startsWith("https://")) {
            cliArgs.push("--wait-network-idle")
          }
          if (args.viewportWidth) cliArgs.push("--viewport-width", String(args.viewportWidth))

          let result
          try {
            result = await $`pixelshot ${cliArgs}`.quiet()
          } catch (err) {
            return `ERROR: pixelshot failed:\n${err.stderr?.toString() ?? err.message}`
          }

          const tilesDir = result.stdout
            .toString()
            .split(/\r?\n/)
            .reverse()
            .find((line) => line.endsWith(".tiles") && existsSync(line)) ?? latestTilesDir(output)
          if (!tilesDir) {
            return `ERROR: pixelshot ran but produced no tiles in ${output}.\n${result.stdout.toString()}`
          }

          const manifest = readManifest(tilesDir)
          const names = manifest?.tiles?.length
            ? manifest.tiles
            : readdirSync(tilesDir)
                .filter((name) => /^tile_\d+\.(jpg|png)$/.test(name))
                .sort()
          const tiles = names.map((name) => join(tilesDir, name))

          if (tiles.length === 0) return `ERROR: no tile images found in ${tilesDir}`

          const lines = [
            `Rendered ${args.target} to ${tiles.length} tile(s). Read them with the Read tool, in this order:`,
            ...tiles,
          ]
          if (manifest?.complete === false) {
            lines.push(
              "",
              "WARNING: the manifest reports complete: false — pixelshot could not confirm " +
                "it measured the whole page, so these tiles may be only the top of it. " +
                "Report that alongside what you saw rather than presenting it as the full page."
            )
          }
          return lines.join("\n")
        },
      }),
    },
  }
}
