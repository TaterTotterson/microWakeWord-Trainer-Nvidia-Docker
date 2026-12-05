import assert from "node:assert/strict";
import { test } from "node:test";
import { mkdtemp, readFile, writeFile, rm } from "node:fs/promises";
import { fileURLToPath, pathToFileURL } from "node:url";
import ts from "typescript";
import "vue";
import { harness, flush } from "./testSupport.mjs";

async function setup(t, { deferStartup = false } = {}) {
  const env = harness();
  t.mock.method(Date, "now", env.now);
  const initial = { running: false, exit_code: null, log_lines: [] };
  const backend = {
    session: { raw_phrase: "hey tater", safe_word: "hey_tater", language: "en", english_accent: "mixed", tts_mode: "hybrid", training: initial },
    training: initial,
    overview: { stages: [], running: false },
    samples: { personal: [], negative: [], personal_count: 0, negative_count: 0 },
    captures: { items: [{ saved_as: "clip.wav", capture_scope: "hey_tater", review_wake_word: "hey_tater" }], captured_count: 1 },
    auto: { config: { enabled: false, wake_phrase: "hey tater", schedule_hours: 24 }, state: {} },
    words: [{ safe_word: "hey_tater", phrase: "hey tater", run_count: 1, published_run_id: "old", latest_run: { run_id: "old" }, dataset_size_bytes: 123 }],
    runs: [{ run_id: "old", safe_word: "hey_tater", is_current: true, completed_at: "2026-11-18" }],
    catalog: [],
    pocket: { ready: true },
    rejectSuggestions: ["day tater", "ray tater", "hey gator", "hey later", "hey tailor"],
  };
  const calls = [];
  env.host.confirm = () => true;
  globalThis.window = env.host;
  globalThis.document = env.page;
  t.mock.method(globalThis, "fetch", async (path, options) => {
    calls.push({ path, options });
    if (backend.delay) await backend.delay(path);
    let payload = {};
    if (path === "/api/session") payload = backend.session;
    else if (path.startsWith("/api/pocket/status?")) payload = backend.pocket;
    else if (path === "/api/train") payload = { ok: true };
    else if (path.startsWith("/api/reject_phrase_suggestions?")) payload = { phrases: backend.rejectSuggestions };
    else if (path === "/api/train_status") payload = { training: backend.training };
    else if (path === "/api/training_overview") {
      if (backend.legacy) return new Response(JSON.stringify({ detail: "Not Found" }), { status: 404, headers: { "Content-Type": "application/json" } });
      payload = { overview: backend.overview };
    }
    else if (path === "/static/training-overview.json") payload = { overview: backend.overview, generated_at: backend.generated_at ?? Date.now() };
    else if (path === "/api/samples") payload = backend.samples;
    else if (path === "/api/captured_audio") payload = backend.captures;
    else if (path === "/api/auto_train") payload = backend.auto;
    else if (path.startsWith("/api/wake_word_library?")) payload = { words: backend.words.map(({ dataset_size_bytes, ...word }) => word) };
    else if (path === "/api/wake_word_library") payload = { words: backend.words };
    else if (path === "/api/wake_word_library/hey_tater" && options?.method === "DELETE") {
      backend.words = []; backend.runs = []; backend.catalog = [];
      backend.session = { ...backend.session, raw_phrase: null, safe_word: "" };
      payload = { ok: true };
    }
    else if (path.endsWith("/history")) payload = { runs: backend.runs };
    else if (path === "/api/trained_wake_words/catalog") payload = { wake_words: backend.catalog };
    else throw Error(`Unexpected API request: ${path}`);
    return new Response(JSON.stringify(payload), { headers: { "Content-Type": "application/json" } });
  });
  const directory = await mkdtemp(fileURLToPath(new URL(".compiled-", import.meta.url)));
  for (const name of ["api", "liveUpdates", "trainerStore"]) {
    const input = await readFile(new URL(`../src/${name}.ts`, import.meta.url), "utf8");
    const output = ts.transpileModule(input, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 } }).outputText;
    await writeFile(`${directory}/${name}.js`, output.replace(/from "(\.\/[^".]+)"/g, 'from "$1.js"'));
  }
  const store = await import(pathToFileURL(`${directory}/trainerStore.js`).href);
  t.after(async () => { store.disposeTrainer(); await rm(directory, { recursive: true, force: true }); delete globalThis.window; delete globalThis.document; });
  let source;
  if (!deferStartup) {
    await store.initializeTrainer(); await flush();
    source = env.streams[0]; source.open(); await flush();
  }
  return { ...env, backend, calls, store, source };
}

test("startup opens the active run while other panels are still loading", async t => {
  const { backend, store, calls, streams } = await setup(t, { deferStartup: true });
  const { promise: panels, resolve: releasePanels } = Promise.withResolvers();
  const delayed = new Set(["/api/samples", "/api/training_overview", "/api/wake_word_library?include_usage=false"]);
  backend.delay = path => delayed.has(path) ? panels : undefined;
  backend.session.training = backend.training = { running: true, safe_word: "hey_tater", exit_code: null, log_lines: [] };

  const startup = store.initializeTrainer();
  try {
    await flush();
    assert.equal(store.trainer.initialized, true);
    assert.equal(store.trainer.activeView, "training");
    assert.equal(store.trainer.session.safe_word, "hey_tater");
    assert.equal(store.trainer.libraryLoaded, false);
    assert.equal(streams.length, 1, "live training updates have started");
    assert.ok(calls.some(call => call.path === "/api/wake_word_library?include_usage=false"));
    assert.ok(!calls.some(call => call.path === "/api/wake_word_library"), "startup skips scanning dataset storage");
  } finally {
    releasePanels();
  }
  await startup;
  await flush();
  assert.equal(store.trainer.libraryLoaded, true);
  assert.equal(store.trainer.modelHistory[0].run_id, "old");
});

test("satellite captures, recordings, saved versions and external training update without navigation", async t => {
  const { backend, store, source, calls } = await setup(t);
  await store.refreshWakeWordLibrary(true);
  backend.training = { running: true, exit_code: null, log_lines: ["Training from another tab"], safe_word: "hey_tater", progress: { stage: "features", label: "Features", percent: 35 } };
  backend.samples.personal_count = 2;
  backend.captures.items.push({ saved_as: "sat.wav", capture_scope: "", review_wake_word: "" }); backend.captures.captured_count = 2;
  backend.words[0].run_count = 2; backend.words[0].published_run_id = "new"; backend.words[0].latest_run = { run_id: "new" };
  backend.runs.unshift({ run_id: "new", safe_word: "hey_tater", is_current: true, completed_at: "2026-11-19" });
  source.event("trainer", { training: backend.training, revision: "server:1" }); await flush();
  assert.equal(store.trainer.activeView, "home");
  assert.equal(store.trainer.training.progress.percent, 35);
  assert.equal(store.trainer.captured.captured_count, 2);
  assert.equal(store.personalCount.value, 2);
  assert.equal(store.trainer.modelHistory.length, 2);
  assert.equal(store.trainer.wakeWordLibrary[0].dataset_size_bytes, 123, "lightweight refresh retains measured storage");
  assert.ok(calls.some(call => call.path === "/api/wake_word_library?include_usage=false"));
  assert.ok(calls.every(call => call.options.cache === "no-store"));
});

test("live refresh preserves setup drafts, auto settings and clip assignments", async t => {
  const { store, source, backend } = await setup(t);
  store.trainer.phrase = "a new draft"; store.trainer.language = "de";
  store.trainer.autoForm.schedule_hours = 72;
  store.trainer.captured.items[0].review_wake_word = "another_word";
  backend.auto.config.schedule_hours = 48; backend.auto.config.enabled = true;
  backend.session.raw_phrase = "changed elsewhere";
  source.event("trainer", { training: backend.training, revision: "server:2" }); await flush();
  assert.equal(store.trainer.phrase, "a new draft"); assert.equal(store.trainer.language, "de");
  assert.equal(store.trainer.session.raw_phrase, "changed elsewhere");
  assert.equal(store.trainer.autoForm.schedule_hours, 72);
  assert.equal(store.trainer.autoForm.enabled, true, "untouched settings follow the server");
  assert.equal(store.trainer.captured.items[0].review_wake_word, "another_word");
  source.event("trainer", { training: backend.training, revision: "server:3" }); await flush();
  assert.equal(store.trainer.captured.items[0].review_wake_word, "another_word", "assignment remains a draft across repeated refreshes");
});

test("completion refreshes results once and stale session status cannot undo streamed progress", async t => {
  const { store, source, backend, calls } = await setup(t);
  source.event("trainer", { training: { running: true, exit_code: null, log_lines: ["working"] }, revision: "server:1" }); await flush();
  assert.equal(store.trainer.training.running, true, "the older /api/session training field is ignored during live sync");
  const historyCalls = calls.filter(call => call.path.endsWith("/history")).length;
  source.event("trainer", { training: { running: false, exit_code: 0, log_lines: ["done"] }, revision: "server:1" }); await flush();
  assert.match(store.trainer.toast.message, /finished successfully/);
  const serial = store.trainer.toast.serial;
  source.event("trainer", { training: { running: false, exit_code: 0, log_lines: ["done"] }, revision: "server:1" }); await flush();
  assert.equal(store.trainer.toast.serial, serial);
  assert.equal(calls.filter(call => call.path.endsWith("/history")).length, historyCalls, "unchanged histories are reused");
});

test("polling continues detecting new jobs and inbox data when SSE is unavailable", async t => {
  const env = await setup(t);
  env.source.fail(); await flush();
  env.backend.training = { running: true, exit_code: null, log_lines: ["scheduled job"] };
  env.backend.captures.captured_count = 3;
  await env.advance(6500);
  assert.equal(env.store.trainer.training.running, true);
  assert.equal(env.store.trainer.captured.captured_count, 3);
  assert.equal(env.store.trainer.liveState, "reconnecting");
});


test("overall stages and accepted samples refresh independently of the batch percentage", async t => {
  const { store, backend, calls } = await setup(t);
  store.trainer.training = { running: true, exit_code: null, log_lines: [], safe_word: "hey_tater", run_id: "run1", progress: { label: "Checking speech", percent: 80 } };
  backend.overview = { running: true, safe_word: "hey_tater", run_id: "run1", completed: 1, remaining: 1,
    stages: [{ stage: "setup", title: "Prepare", label: "", status: "complete" }, { stage: "speech", title: "Speech", label: "", status: "running" }, { stage: "features", title: "Features", label: "", status: "pending" }],
    speech: { accepted: 25, target: 100, percent: 25, complete: false } };
  t.mock.method(Date, "now", () => 200000);
  await store.refreshTrainingOverview();
  assert.equal(store.trainer.trainingOverview.speech.accepted, 25);
  assert.equal(store.trainer.trainingOverview.stages[2].status, "pending");
  assert.equal(store.trainer.training.progress.percent, 80);
  const before = calls.filter(call => call.path === "/api/training_overview").length;
  await store.refreshTrainingOverview();
  assert.equal(calls.filter(call => call.path === "/api/training_overview").length, before, "large directories are not scanned on every live tick");
});

test("a response from the previous run cannot replace the active overview", async t => {
  const { store, backend } = await setup(t);
  store.trainer.training = { running: true, exit_code: null, log_lines: [], safe_word: "hey_tater", run_id: "new" };
  store.trainer.trainingOverview = null;
  backend.overview = { running: true, safe_word: "hey_tater", run_id: "old", stages: [] };
  t.mock.method(Date, "now", () => 200000);
  await store.refreshTrainingOverview();
  assert.equal(store.trainer.trainingOverview, null);
});

test("an already-running server accepts fresh observer snapshots and ignores stale ones", async t => {
  const { store, backend, calls } = await setup(t);
  backend.legacy = true;
  backend.overview = { running: false, stages: [{ stage: "setup", title: "Prepare", label: "", status: "complete" }] };
  t.mock.method(Date, "now", () => 200000);
  await store.refreshTrainingOverview();
  assert.equal(store.trainer.trainingOverview.stages.length, 1);
  assert.ok(calls.some(call => call.path === "/static/training-overview.json"));
  store.trainer.trainingOverview = null;
  backend.generated_at = 100000;
  t.mock.method(Date, "now", () => 220000);
  await store.refreshTrainingOverview();
  assert.equal(store.trainer.trainingOverview, null);
});


test("lightweight mode routes Piper and Pocket and migrates modern-only selections", async t => {
  const { backend, store } = await setup(t);
  store.trainer.languages = [{ code: "en", label: "English", quality: "recommended", engines: ["qwen3", "pocket", "piper"] }];
  store.trainer.ttsMode = "piper_pocket";
  store.ensureSupportedTtsMode();
  assert.equal(store.ttsRoute.value, "Pocket TTS + Piper · Lightweight cloning");
  assert.equal(store.ttsRoute.value.includes("Qwen"), false);
  backend.session.tts_mode = "modern";
  await store.refreshSession();
  assert.equal(store.trainer.ttsMode, "piper_pocket");
  store.trainer.ttsMode = "hybrid";
  assert.match(store.ttsRoute.value, /Qwen3/);
});

test("Pocket training opens guided setup before starting when cloning is not ready", async t => {
  const { backend, store, calls } = await setup(t);
  backend.pocket.ready = false;
  store.trainer.ttsMode = "piper_pocket";
  await store.startTraining();
  assert.equal(store.trainer.pocketSetupOpen, true);
  assert.equal(store.trainer.training.running, false);
  assert.equal(calls.some(call => call.path === "/api/train"), false);
});

test("verified Pocket setup allows the requested training to start", async t => {
  const { backend, store, calls } = await setup(t);
  backend.samples.personal_count = 1;
  await store.startTraining();
  assert.equal(calls.some(call => call.path === "/api/train"), true);
  assert.equal(store.trainer.training.running, true);
  assert.equal(store.trainer.pocketSetupOpen, false);
});

test("Piper-only training does not require Pocket agreement or login", async t => {
  const { backend, store, calls } = await setup(t);
  backend.pocket.ready = false;
  backend.samples.personal_count = 1;
  backend.session.tts_mode = "piper";
  store.trainer.ttsMode = "piper";
  await store.startTraining();
  assert.equal(calls.some(call => call.path.startsWith("/api/pocket/")), false);
  assert.equal(calls.some(call => call.path === "/api/train"), true);
});


test("training with no personal recordings starts without a confirmation", async t => {
  const { backend, store, calls } = await setup(t);
  assert.equal(backend.samples.personal_count, 0);
  t.mock.method(window, "confirm", () => assert.fail("Personal recordings are optional"));
  await store.startTraining();

  const start = calls.find(call => call.path === "/api/train");
  assert.ok(start);
  assert.equal(JSON.parse(start.options.body).allow_no_personal, true);
  assert.equal(store.trainer.training.running, true);
});

test("reject suggestions fill once, preserve edits, and keep drafts scoped to the wake phrase", async t => {
  const { backend, calls, store } = await setup(t);
  const { trainer, suggestRejectPhrases } = store;
  await suggestRejectPhrases({ automatic: true });
  assert.equal(trainer.generatedNegativePhrases, backend.rejectSuggestions.slice(0, 3).join("\n"));

  trainer.generatedNegativePhrases = "Okay Waiter\nDay Tater";
  await suggestRejectPhrases({ automatic: true });
  assert.equal(trainer.generatedNegativePhrases, "Okay Waiter\nDay Tater");
  assert.equal(calls.filter(call => call.path.startsWith("/api/reject_phrase_suggestions?")).length, 1);

  await suggestRejectPhrases();
  assert.equal(trainer.generatedNegativePhrases,
    "Okay Waiter\nDay Tater\nray tater");
  const firstDraft = trainer.generatedNegativePhrases;
  trainer.session = { ...trainer.session, raw_phrase: "Hello Orbit" };
  backend.rejectSuggestions = ["hello orchid"];
  await suggestRejectPhrases({ automatic: true });
  assert.equal(trainer.generatedNegativePhrases, "hello orchid");

  trainer.session = { ...trainer.session, raw_phrase: "hey tater" };
  await suggestRejectPhrases({ automatic: true });
  assert.equal(trainer.generatedNegativePhrases, firstDraft);
});


test("training and schedule save block a fourth reject phrase", async t => {
  const { store, calls } = await setup(t);
  const overLimit = "hey later\nhey gator\nray tater\nday tater";
  store.trainer.generatedNegativePhrases = overLimit;
  await store.startTraining();
  assert.equal(calls.some(call => call.path === "/api/train"), false);

  store.trainer.autoForm.generated_negative_phrases = overLimit;
  await store.saveAuto();
  assert.equal(calls.some(call => call.path === "/api/auto_train" && call.options?.method === "PUT"), false);
});


test("deleting a saved wake word requires typing the exact phrase", async t => {
  const { backend, store, calls } = await setup(t);
  const word = backend.words[0];
  store.trainer.selectedWord = word.safe_word;
  store.trainer.activeView = "word";
  window.prompt = () => "something else";
  await store.deleteSavedWord(word);
  assert.equal(calls.some(call => call.options?.method === "DELETE"), false);
  assert.equal(store.trainer.selectedWord, word.safe_word);

  window.prompt = () => word.phrase;
  await store.deleteSavedWord(word);
  const request = calls.find(call => call.options?.method === "DELETE");
  assert.equal(request.path, "/api/wake_word_library/hey_tater");
  assert.deepEqual(JSON.parse(request.options.body), { confirmation: word.phrase });
  assert.deepEqual(store.trainer.wakeWordLibrary, []);
  assert.deepEqual(store.trainer.modelHistory, []);
  assert.equal(store.trainer.activeView, "firmware");
  assert.equal(store.trainer.selectedWord, "");
  assert.equal(store.trainer.session.safe_word, "");
});
