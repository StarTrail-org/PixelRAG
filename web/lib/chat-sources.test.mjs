import test from "node:test"
import assert from "node:assert/strict"
import { galleryHits } from "./chat-sources.mjs"

test("viewing another page keeps the article source across searches in one answer", () => {
  const url = "https://en.wikipedia.org/wiki/Alpha_Centauri"
  const searches = [
    { hits: [{ article_id: 0, tile_index: 0, chunk_index: 0, url }] },
    { hits: [{ article_id: 4, url: "Beta_Centauri" }] },
  ]
  const tiles = [
    { article_id: 4, tile_index: 1, chunk_index: 0 },
    { article_id: 0, tile_index: 2, chunk_index: 1 },
  ]
  const hits = galleryHits(tiles, searches)

  assert.equal(hits[0].url, "Beta_Centauri")
  assert.equal(hits[1].url, url)
  assert.equal(hits[1].tile_index, 2)
  assert.equal(hits[1].chunk_index, 1)
})

test("an unknown source never inherits a link from another answer or article", () => {
  const tiles = [{ article_id: 0, tile_index: 0, chunk_index: 0 }]
  const search = { hits: [{ article_id: 0, url: "Sirius" }] }
  const empty = { hits: [{ article_id: 0, url: "" }, { article_id: 1, url: "Vega" }] }

  assert.equal(galleryHits(tiles, [search, empty])[0].url, "Sirius")
  assert.equal(galleryHits(tiles, [empty])[0].url, "")
  assert.equal(galleryHits(tiles)[0].url, "")
})
