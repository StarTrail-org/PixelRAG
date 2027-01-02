/**
 * @typedef {import("./types").Hit} Hit
 * @param {Pick<Hit, "article_id" | "tile_index" | "chunk_index">[]} tiles
 * @param {{ hits: Pick<Hit, "article_id" | "url">[] }[]} [searches]
 * @returns {Hit[]}
 */
export function galleryHits(tiles, searches = []) {
  // The agent may read another page of a hit. Since article_id is an index
  // position, look up the source in this answer's searches.
  const sources = new Map()
  for (const { hits } of searches) {
    for (const { article_id, url } of hits) {
      if (url?.trim()) sources.set(article_id, url)
    }
  }

  return tiles.map((tile) => ({
    ...tile,
    score: 0,
    url: sources.get(tile.article_id) ?? "",
    tile_height: 0,
    vector_id: tile.article_id * 10000 + tile.tile_index * 100 + tile.chunk_index,
    y_offset: 0,
    path: "",
  }))
}
