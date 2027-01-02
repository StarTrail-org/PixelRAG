import test from "node:test"
import assert from "node:assert/strict"

import { createTools } from "./agent-tools.mjs"
import { codexTool } from "./codex-backend.mjs"
import {
  RETRIEVAL_OK,
  RETRIEVAL_BACKEND_DOWN,
  RETRIEVAL_BAD_REQUEST,
  classifyStatus,
  classifyThrow,
  createRetrievalHealth,
  recordRetrieval,
  isUngrounded,
  backendDownInstruction,
} from "./retrieval-health.mjs"

test("2xx passes the status check", () => {
  assert.equal(classifyStatus(200), RETRIEVAL_OK)
  assert.equal(classifyStatus(204), RETRIEVAL_OK)
})

test("5xx and 429 mean the index was not reached", () => {
  for (const status of [500, 502, 503, 504, 429]) {
    assert.equal(classifyStatus(status), RETRIEVAL_BACKEND_DOWN, `status ${status}`)
  }
})

test("4xx is the call's own fault, not the backend's", () => {
  for (const status of [400, 404, 422]) {
    assert.equal(classifyStatus(status), RETRIEVAL_BAD_REQUEST, `status ${status}`)
  }
})

test("a fetch throw is always an unreached index", () => {
  assert.equal(classifyThrow(new TypeError("fetch failed")), RETRIEVAL_BACKEND_DOWN)
})

test("a turn whose only search hit a dead backend is ungrounded", () => {
  const health = createRetrievalHealth()
  recordRetrieval(health, RETRIEVAL_BACKEND_DOWN, "connection refused")
  assert.equal(isUngrounded(health), true)
  assert.equal(health.lastError, "connection refused")
})

test("empty results from a live backend are grounded, not degraded", () => {
  // The regression this guards: "no hits" must stay an ordinary answer.
  const health = createRetrievalHealth()
  recordRetrieval(health, RETRIEVAL_OK)
  assert.equal(isUngrounded(health), false)
})

test("a failure followed by a success is still grounded", () => {
  const health = createRetrievalHealth()
  recordRetrieval(health, RETRIEVAL_BACKEND_DOWN, "502")
  recordRetrieval(health, RETRIEVAL_OK)
  assert.equal(isUngrounded(health), false)
})

function mockSearch(t, ...replies) {
  t.mock.method(globalThis, "fetch", async () => replies.shift())
  const events = []
  const health = createRetrievalHealth()
  const [search] = createTools((event) => events.push(event), null, health, codexTool, "http://localhost")
  return { search, health, events }
}

test("a complete hit grounds a search even without optional page ranges", async (t) => {
  const hit = { url: "Taj_Mahal", score: 0.9, article_id: 1, tile_index: 0, chunk_index: 0 }
  const { search, health, events } = mockSearch(t, Response.json({ results: [{ hits: [hit] }] }))
  const result = await search.call({ query: "Taj Mahal" })
  assert.equal(JSON.parse(result.content[0].text).results[0].title, "Taj Mahal")
  assert.deepEqual(events, ["searching", "search_results"])
  assert.equal(health.ok, 1)
})

for (const [failure, response] of [
  ["an interrupted body", new Response(new ReadableStream({
    pull(controller) { controller.error(new Error("connection reset")) },
  }))],
  ["truncated JSON", new Response('{"results":[')],
  ["missing hits", Response.json({ results: [{}] })],
  ["a malformed hit", Response.json({ results: [{ hits: [null] }] })],
]) {
  test(`a 200 with ${failure} cannot ground a search`, async (t) => {
    const empty = Response.json({ results: [{ hits: [] }] })
    const { search, health, events } = mockSearch(t, response, empty)

    const failed = await search.call({ query: "Taj Mahal" })
    assert.equal(failed.isError, true)
    assert.match(failed.content[0].text, /Do NOT answer/)
    assert.deepEqual(events, ["searching", "search_unavailable"])
    assert.equal(health.ok, 0)
    assert.equal(health.backendDown, 1)
    assert.equal(isUngrounded(health), true)

    // A later, complete response with no hits still grounds this turn.
    const retry = await search.call({ query: "Agra" })
    assert.equal(JSON.parse(retry.content[0].text).count, 0)
    assert.equal(events.at(-1), "search_results")
    assert.equal(health.ok, 1)
    assert.equal(isUngrounded(health), false)
  })
}

test("a malformed call alone does not mark the turn ungrounded", () => {
  const health = createRetrievalHealth()
  recordRetrieval(health, RETRIEVAL_BAD_REQUEST, "400")
  assert.equal(isUngrounded(health), false)
})

test("a clean turn is grounded", () => {
  assert.equal(isUngrounded(createRetrievalHealth()), false)
})

test("the model is instructed to stop, not merely informed", () => {
  const text = backendDownInstruction("connection refused")
  assert.match(text, /connection refused/)
  assert.match(text, /Do NOT answer from your own knowledge/)
  assert.match(text, /temporarily unavailable/)
})
