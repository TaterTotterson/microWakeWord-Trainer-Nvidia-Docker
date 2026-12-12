<script setup lang="ts">
import { computed, nextTick, ref, watch } from "vue";
import { copyWakeWord, deleteSavedVersion, deleteSavedWord, formatTimestamp, isBusy, publishSavedVersion, trainer } from "../trainerStore";
import type { TrainingRun, TrainingSummaryModel, WakeWordLibraryItem } from "../types";
import UiIcon from "./UiIcon.vue";

const props = defineProps<{ word: WakeWordLibraryItem }>();
defineEmits<{ retrain: [word: WakeWordLibraryItem]; recordings: [word: WakeWordLibraryItem] }>();
const tabs = [
  { id: "results", label: "Results & JSON" },
  { id: "versions", label: "Versions" },
  { id: "recordings", label: "Recordings" },
  { id: "manage", label: "Manage" },
] as const;
const tab = ref<(typeof tabs)[number]["id"]>("results");
const tabList = ref<HTMLElement>();
const selectedId = ref<string | null>(null);
const compareId = ref("");
const publishDialog = ref<HTMLDialogElement>();
const publishTarget = ref<TrainingRun>();
const versionPicker = ref<HTMLSelectElement>();
const runs = computed(() => trainer.modelHistory.filter(run => run.safe_word === props.word.safe_word));
const current = computed(() => runs.value.find(run => props.word.published_run_id
  ? run.run_id === props.word.published_run_id
  : run.is_current));
const catalog = computed(() => trainer.wakeWords.find(word => word.key === props.word.safe_word));
const hasPublication = computed(() => props.word.has_published_bundle || !!current.value || !!catalog.value);
const selected = computed(() =>
  runs.value.find(run => run.run_id === selectedId.value) ?? current.value ?? (hasPublication.value ? undefined : runs.value[0]),
);
const viewedVersion = computed({
  get: () => selected.value?.run_id ?? "",
  set: id => {
    selectedId.value = id === current.value?.run_id ? null : id;
    tab.value = "results";
    compareId.value = "";
  },
});
const language = computed(() => trainer.languages.find(item => item.code === props.word.language)?.label || props.word.language);
const summary = computed(() => selected.value?.summary);
const wakeModels = computed(() => (summary.value?.models || []).filter(model => model.id !== "wake_verifier"));
const liveModelRows = computed(() => {
  const word = catalog.value;
  if (selected.value || !word) return [];
  const rows: { label: string; detail?: string; quality?: string }[] = [];
  const engines = word.available_engines || [];
  if (engines.includes("micro_wake_word") || word.model_url) {
    const { calibration_recall: recall, calibration_false_accepts_per_hour: falseAccepts } = word;
    const metrics = [
      typeof recall === "number" ? `${(recall * 100).toFixed(1)}% recall` : "",
      typeof falseAccepts === "number" ? `${falseAccepts.toFixed(2)} false accepts/hr` : "",
    ];
    rows.push({ label: "MicroWakeWord", detail: metrics.filter(Boolean).join(" · ") });
  }
  if (engines.includes("open_wake_word") || word.openwakeword_model_url) {
    rows.push({ label: "openWakeWord", quality: word.openwakeword_quality_status });
  }
  for (const architecture of word.nanowakeword_architectures || Object.keys(word.nanowakeword_models || {})) {
    rows.push({
      label: `NanoWakeWord ${architecture.toUpperCase()}`,
      quality: word.nanowakeword_quality_status?.[architecture],
    });
  }
  if (word.wake_boundary_available) {
    const threshold = word.wake_boundary_threshold;
    rows.push({
      label: "Wake boundary",
      detail: typeof threshold === "number" ? `Threshold ${threshold.toFixed(2)}` : "",
    });
  }
  return rows;
});
const verifier = computed(() => selected.value ? versionVerifier(selected.value) : catalog.value?.wake_verifier);
const roomMetrics = computed(() => (verifier.value?.metrics || []).filter(metric =>
  metric.label === "Genuine wakes kept in room mixes" || metric.label === "False wakes blocked in room mixes"));
const verifierHighlights = computed(() => (roomMetrics.value.length ? roomMetrics.value : verifier.value?.metrics.slice(0, 2)) || []);
const remainingVerifierMetrics = computed(() => (verifier.value?.metrics || []).filter(metric => !verifierHighlights.value.includes(metric)));
const liveLinks = computed(() => ({
  bundle: String(catalog.value?.json_url || catalog.value?.url || catalog.value?.jsonUrl || ""),
  esphome: String(catalog.value?.esphome_json_url || catalog.value?.esphomeJsonUrl || ""),
}));
const liveJson = computed(() => [
  { label: "Tater bundle JSON", url: liveLinks.value.bundle },
  { label: "ESPHome JSON", url: liveLinks.value.esphome },
].filter(item => item.url));
const canChangePublication = computed(() => !trainer.training.running && !isBusy("version-publish") && !isBusy("version-delete"));
const compare = computed(() => runs.value.find(run => run.run_id === compareId.value));
const comparisonModels = computed(() => new Map(
  [...versionModels(current.value), ...versionModels(compare.value)].map(model => [model.id, model.label]),
));
function versionVerifier(run?: TrainingRun) {
  return run?.wake_verifier ?? run?.summary?.wake_verifier ?? run?.summary?.models?.find(model => model.id === "wake_verifier");
}
function versionModels(run?: TrainingRun) {
  const models = (run?.summary?.models || []).filter(model => model.id !== "wake_verifier");
  const verifierResult = versionVerifier(run);
  return verifierResult ? [...models, verifierResult] : models;
}
function comparisonResult(run: TrainingRun | undefined, id: string) {
  return versionModels(run).find(model => model.id === id);
}
watch(() => props.word.safe_word, () => {
  selectedId.value = null;
  tab.value = "results";
  compareId.value = "";
  publishDialog.value?.close();
  publishTarget.value = undefined;
});
function version(run?: TrainingRun): string { return run ? `v${run.version || runs.value.length - runs.value.indexOf(run)}` : "Live bundle"; }
function isLive(run: TrainingRun): boolean { return run.run_id === current.value?.run_id; }
function showRun(run: TrainingRun): void { viewedVersion.value = run.run_id; }
function navigateTabs(event: KeyboardEvent, index: number): void {
  const destination: Record<string, number> = {
    ArrowLeft: (index + tabs.length - 1) % tabs.length,
    ArrowRight: (index + 1) % tabs.length,
    Home: 0,
    End: tabs.length - 1,
  };
  const next = tabs[destination[event.key]];
  if (!next) return;
  event.preventDefault();
  tab.value = next.id;
  tabList.value?.querySelector<HTMLButtonElement>(`#word-tab-${next.id}`)?.focus();
}
const modelMetricLabels: Record<string, string[]> = {
  micro: ["Recall", "False accepts"],
  open: ["Recall", "Generated stress triggers"],
  nano_cnn: ["Recall", "False-trigger test"],
  nano_gru: ["Recall", "False-trigger test"],
  boundary: ["Endpoint recall", "False endpoints"],
};
function modelHighlights(model: TrainingSummaryModel): string {
  const keyMetrics = modelMetricLabels[model.id];
  const metrics = keyMetrics ? model.metrics.filter(metric => keyMetrics.includes(metric.label)) : model.metrics.slice(0, 2);
  return metrics.map(metric => `${metric.value} ${metric.label.toLowerCase()}`).join(" · ");
}
async function openPublish(run: TrainingRun): Promise<void> {
  if (!run.restorable || isLive(run) || !canChangePublication.value) return;
  publishTarget.value = run;
  await nextTick();
  publishDialog.value?.showModal();
}
async function confirmPublish(): Promise<void> {
  const word = props.word;
  const run = publishTarget.value;
  if (!run?.restorable || run.safe_word !== word.safe_word || isLive(run) || !canChangePublication.value) return;
  publishDialog.value?.close();
  await publishSavedVersion(word, run);
  if (props.word.safe_word === word.safe_word && isLive(run)) {
    showRun(run);
    await nextTick();
    versionPicker.value?.focus();
  }
}
function artifactUrls(): Record<string, string> {
  if (selected.value) return selected.value.artifact_urls || {};
  const word = catalog.value;
  if (!word) return {};
  const entries: Array<[string, string]> = [["MicroWakeWord", String(word.model_url || "")], ["openWakeWord", String(word.openwakeword_model_url || "")], ["Wake boundary", String(word.wake_boundary_model_url || "")]];
  for (const [architecture, url] of Object.entries(word.nanowakeword_models || {})) entries.push([`NanoWakeWord ${architecture.toUpperCase()}`, url]);
  return Object.fromEntries(entries.filter(([, url]) => url));
}
</script>

<template>
  <button type="button" class="workspace-back" @click="trainer.activeView = 'home'"><UiIcon name="back" />Back to start</button>
  <header class="workspace-heading word-heading">
    <div>
      <h2>{{ word.phrase }}</h2>
      <p v-if="language">{{ language }}</p>
    </div>
    <button type="button" class="primary" :disabled="trainer.training.running || isBusy('session')" @click="$emit('retrain', word)"><UiIcon name="plus" />Train a new version</button>
  </header>

  <section class="panel word-live-bundle" aria-labelledby="word-live-title">
    <div class="row space">
      <div class="word-live-intro">
        <span class="word-live-icon"><UiIcon name="link" /></span>
        <div>
          <div class="row">
            <h3 id="word-live-title">Live bundle</h3>
            <span v-if="hasPublication" class="pill success" aria-live="polite">{{ current ? `${version(current)} · Live` : "Live" }}</span>
          </div>
          <p v-if="hasPublication">Stable links for Tater, the Home Assistant bridge, and ESPHome</p>
          <p v-else>Train a version to publish JSON links for this wake word.</p>
        </div>
      </div>
      <div v-if="liveJson.length" class="row">
        <button v-if="liveLinks.bundle" type="button" class="primary" @click="copyWakeWord(liveLinks.bundle)"><UiIcon name="copy" />Copy Tater link</button>
        <button v-if="liveLinks.esphome" type="button" @click="copyWakeWord(liveLinks.esphome)"><UiIcon name="copy" />Copy ESPHome link</button>
      </div>
    </div>
    <details v-if="liveJson.length" class="word-json">
      <summary>Show live URLs</summary>
      <div v-for="item in liveJson" :key="item.label" class="word-json-row">
        <div><strong>{{ item.label }}</strong><code>{{ item.url }}</code></div>
        <a class="button" :href="item.url" target="_blank" rel="noreferrer" :aria-label="`View live ${item.label}`"><UiIcon name="external" />View JSON</a>
      </div>
    </details>
  </section>

  <div v-if="runs.length" class="version-toolbar">
    <div class="row">
      <label v-if="runs.length > 1 || (runs.length && hasPublication && !current)" class="row">
        Viewing version
        <select ref="versionPicker" v-model="viewedVersion">
          <option v-if="hasPublication && !current" value="">Live bundle</option>
          <option v-for="run in runs" :key="run.run_id" :value="run.run_id">{{ version(run) }}{{ isLive(run) ? ' · Live' : '' }}{{ run === runs[0] ? ' · Latest run' : '' }}</option>
        </select>
      </label>
      <strong v-else>{{ version(selected) }}</strong>
      <div class="row word-version-meta" aria-live="polite">
        <span v-if="summary" class="pill" :class="summary.tone">{{ summary.overall }}</span>
        <small v-if="selected">Trained {{ formatTimestamp(selected.completed_at) }} · {{ selected.run_kind === 'boundary' ? 'Boundary only' : 'Model training' }}</small>
      </div>
    </div>
    <button v-if="selected?.restorable && !isLive(selected)" type="button" :disabled="!canChangePublication" @click="openPublish(selected)">{{ isBusy('version-publish') ? 'Publishing…' : `Make ${version(selected)} live` }}</button>
  </div>
  <div ref="tabList" class="workspace-subnav" role="tablist" aria-label="Wake word workspace">
    <button v-for="(item, index) in tabs" :id="`word-tab-${item.id}`" :key="item.id" type="button" role="tab" aria-controls="word-panel" :aria-selected="tab === item.id" :tabindex="tab === item.id ? 0 : -1" @click="tab = item.id" @keydown="navigateTabs($event, index)">
      {{ item.label }}<span v-if="item.id === 'versions'" class="nav-count">{{ runs.length }}</span>
    </button>
  </div>
  <section id="word-panel" role="tabpanel" :aria-labelledby="`word-tab-${tab}`" class="stack">
    <template v-if="tab === 'results'">
      <header class="word-results-heading">
        <h3>{{ selected ? `${version(selected)} training results` : hasPublication ? "Live model results" : "Training results" }}</h3>
        <p v-if="summary?.message">{{ summary.message }}</p>
        <p v-else-if="!selected && hasPublication">The live bundle has no linked training report. Select a saved version to view its full results.</p>
      </header>
      <div class="word-results-grid">
        <section class="panel word-results-card" aria-labelledby="word-models-title">
          <h3 id="word-models-title">Wake models</h3>
          <div v-for="model in wakeModels" :key="model.id" class="word-model-row">
            <div><strong>{{ model.label }}</strong><p>{{ modelHighlights(model) || model.message }}</p></div>
            <span class="pill" :class="model.tone">{{ model.rating }}</span>
          </div>
          <div v-for="model in liveModelRows" :key="model.label" class="word-model-row">
            <div><strong>{{ model.label }}</strong><p v-if="model.detail">{{ model.detail }}</p></div>
            <span v-if="model.quality === 'passed'" class="pill success">Passed validation</span>
            <span v-else-if="model.quality === 'low_quality'" class="pill warning">Needs attention</span>
          </div>
          <p v-if="!wakeModels.length && !liveModelRows.length">No wake model results are available.</p>
          <details v-if="wakeModels.length" class="word-json">
            <summary>More model details</summary>
            <article v-for="model in wakeModels" :key="model.id" class="result-model">
              <h3>{{ model.label }}</h3><p>{{ model.message }}</p>
              <dl v-if="model.metrics.length" class="result-metrics"><div v-for="metric in model.metrics" :key="metric.label"><dt>{{ metric.label }}</dt><dd>{{ metric.value }}</dd></div></dl>
            </article>
          </details>
        </section>
        <section class="panel word-results-card" aria-labelledby="word-verifier-title">
          <div class="row space">
            <h3 id="word-verifier-title">On-device wake verifier</h3>
            <span v-if="verifier" class="pill" :class="verifier.tone">{{ verifier.rating }}</span>
          </div>
          <template v-if="verifier">
            <p v-if="verifierHighlights.length">{{ roomMetrics.length ? "Noisy room test" : "Held-out audio test" }}</p>
            <dl v-if="verifierHighlights.length" class="word-verifier-metrics">
              <div v-for="metric in verifierHighlights" :key="metric.label"><dt>{{ metric.label.replace(/ in room mixes$/, "") }}</dt><dd>{{ metric.value }}</dd></div>
            </dl>
            <details class="word-json">
              <summary>More verifier details</summary>
              <p>{{ verifier.message }}</p>
              <dl v-if="remainingVerifierMetrics.length" class="result-metrics"><div v-for="metric in remainingVerifierMetrics" :key="metric.label"><dt>{{ metric.label }}</dt><dd>{{ metric.value }}</dd></div></dl>
            </details>
          </template>
          <p v-else>No verifier results for this version.</p>
        </section>
      </div>
      <details v-if="selected" :key="selected.run_id" class="panel word-json word-version-json">
        <summary>{{ version(selected) }} JSON links</summary>
        <div v-for="item in [{ label: 'Tater bundle JSON', copy: 'Copy bundle URL', url: selected.json_url, empty: 'No bundle was published in this run.' }, { label: 'ESPHome JSON', copy: 'Copy ESPHome URL', url: selected.esphome_json_url, empty: 'No MicroWakeWord model was published in this run.' }]" :key="item.label" class="word-json-row">
          <div>
            <strong>{{ item.label }}</strong>
            <code v-if="item.url">{{ item.url }}</code>
            <p v-else>{{ item.empty }}</p>
          </div>
          <div v-if="item.url" class="row">
            <button type="button" @click="copyWakeWord(item.url)"><UiIcon name="copy" />{{ item.copy }}</button>
            <a class="button" :href="item.url" target="_blank" rel="noreferrer" :aria-label="`View ${version(selected)} ${item.label}`"><UiIcon name="external" />View JSON</a>
          </div>
        </div>
      </details>
      <details class="workspace-advanced"><summary>Raw model files & technical details</summary><div class="stack"><div v-for="(url, name) in artifactUrls()" :key="name" class="row space"><span>{{ name }}</span><a :href="url" target="_blank" rel="noreferrer">{{ String(name).endsWith('.json') ? 'View artifact' : 'Download model' }}</a></div><p v-if="!selected && catalog?.wake_boundary_available" class="workspace-note">Wake boundary model · wake boundary · threshold {{ catalog.wake_boundary_threshold }}</p><p v-if="selected && !selected.restorable" class="workspace-note">This run did not publish a usable model. Its recorded results remain in history.</p></div></details>
    </template>
    <template v-else-if="tab === 'versions'">
      <section class="panel">
        <header class="workspace-section-title">
          <div><h3>Saved versions</h3><p>Open a version to see its results and JSON links.</p></div>
          <span class="pill">{{ runs.length }} retained</span>
        </header>
        <div v-if="!runs.length" class="empty-state">No saved versions yet.</div>
        <article v-for="run in runs" :key="run.run_id" class="workspace-version-row">
          <div><strong>{{ version(run) }}</strong><span v-if="isLive(run)" class="pill success">Live</span><span v-else-if="run === runs[0]" class="pill">Latest run</span></div>
          <div><strong>{{ formatTimestamp(run.completed_at) }}</strong><small>{{ run.run_kind === 'boundary' ? 'Boundary only' : run.selected_models?.join(' + ') }}</small></div>
          <div><span class="pill" :class="run.summary?.tone || ''">{{ run.summary?.overall || 'Results unavailable' }}</span><small v-if="!run.restorable">No usable published model</small></div>
          <div class="row">
            <button type="button" :aria-label="`View ${version(run)} results`" @click="showRun(run)">View results</button>
            <button type="button" :disabled="!current || current.run_id === run.run_id" @click="compareId = run.run_id">Compare</button>
            <button v-if="!isLive(run)" type="button" class="danger" :aria-label="`Delete ${version(run)}`" :disabled="!canChangePublication" @click="deleteSavedVersion(word, run)">Delete</button>
          </div>
        </article>
      </section>
      <section v-if="compare" class="panel"><header class="workspace-section-title"><div><h3>Compare with live version</h3><p>Training datasets can change between runs. Compare matching metrics with that context.</p></div><button type="button" @click="compareId = ''">Close comparison</button></header><div class="comparison-grid"><article v-for="run in [current, compare].filter(Boolean)" :key="run!.run_id"><header class="row"><h3>{{ version(run) }}</h3><span class="pill">{{ run?.is_current ? 'Live' : 'Comparing' }}</span></header><div v-for="[id, label] in comparisonModels" :key="id" class="comparison-model"><h3>{{ label }}</h3><p>{{ comparisonResult(run, id)?.rating || 'Results unavailable' }}</p><dl><div v-for="metric in comparisonResult(run, id)?.metrics || []" :key="metric.label"><dt>{{ metric.label }}</dt><dd>{{ metric.value }}</dd></div></dl></div><button v-if="run && !run.is_current" type="button" @click="showRun(run)">View {{ version(run) }}</button></article></div></section>
    </template>
    <section v-else-if="tab === 'recordings'" class="panel"><header class="workspace-section-title"><div><h3>Recordings for “{{ word.phrase }}”</h3><p>{{ word.personal_count || 0 }} personal recordings · {{ word.negative_count || 0 }} reviewed negatives</p></div><button type="button" :disabled="trainer.training.running && trainer.session.safe_word !== word.safe_word" @click="$emit('recordings', word)"><UiIcon name="plus" />Manage recordings</button></header><p class="workspace-note">Review, upload, trim, or restore recordings in the sample manager. Existing versions keep their original models and results.</p></section>
    <section v-else-if="tab === 'manage'" class="panel">
      <header class="workspace-section-title">
        <div>
          <h3>Permanent deletion</h3>
          <p>Remove this word, its recordings, and all saved versions from the Trainer.</p>
        </div>
        <button
          type="button"
          class="danger"
          :disabled="trainer.training.running || isBusy('word-delete') || isBusy('version-delete') || isBusy('version-publish')"
          @click="deleteSavedWord(word)"
        >{{ isBusy('word-delete') ? "Deleting…" : "Delete wake word" }}</button>
      </header>
    </section>
  </section>
  <dialog ref="publishDialog" class="modal word-publish-dialog" aria-labelledby="word-publish-title" aria-describedby="word-publish-copy">
    <template v-if="publishTarget">
      <h3 id="word-publish-title">Make {{ version(publishTarget) }} live?</h3>
      <p id="word-publish-copy">The existing live JSON links for “{{ word.phrase }}” will serve {{ version(publishTarget) }}.</p>
      <div class="row">
        <button type="button" autofocus @click="publishDialog?.close()">Cancel</button>
        <button type="button" class="primary" :disabled="!canChangePublication" @click="confirmPublish">Make {{ version(publishTarget) }} live</button>
      </div>
    </template>
  </dialog>
</template>
