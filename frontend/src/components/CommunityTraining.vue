<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { getJson, postJson } from "../api";
import UiIcon from "./UiIcon.vue";

interface Contribution { issue: number; phrase: string; safe_word: string; finished_at: string; account: string }
interface WorkerStatus {
  config: { enabled: boolean; worker_name: string; tts_mode: string };
  account: string; can_write: boolean; stage: string; message: string; running: boolean;
  completed_words: number; completed_jobs: number; queue_count: number;
  active: { issue: number; phrase: string } | null;
  progress: { label?: string; percent?: number | null; current?: number; total?: number; unit?: string } | null;
  auth: { busy: boolean; user_code?: string; verification_url?: string; message?: string; error?: boolean };
  storage: { reclaimable_bytes: number; unfinished_bytes: number; completed_jobs: number; unfinished_jobs: number; cleanup_allowed: boolean };
  recent: Contribution[]; logs: string[]; result?: { reclaimed_bytes?: number; removed_jobs?: number };
}
const emit = defineEmits<{ pocket: [] }>();
const state = ref<WorkerStatus | null>(null);
const error = ref("");
const statusError = ref("");
const notice = ref("");
const sending = ref(false);
const workerName = ref("");
const ttsMode = ref("hybrid");
const dirty = ref(false);
const includeUnfinished = ref(false);
const cleanupOpen = ref(false);
const logsOpen = ref(false);
const cleanupDialog = ref<HTMLDialogElement | null>(null);
const logDialog = ref<HTMLDialogElement | null>(null);
const copied = ref(false);
let timer: ReturnType<typeof setTimeout> | undefined;
let disposed = false;
let revision = 0;
const statusLabel = computed(() => !state.value ? "Connecting" : state.value.running
  ? state.value.config.enabled ? "Contributing" : "Finishing current job"
  : state.value.stage === "needs_attention" ? "Needs attention"
  : state.value.config.enabled ? "Waiting for work" : "Paused");
const reclaimable = computed(() => (state.value?.storage.reclaimable_bytes || 0)
  + (includeUnfinished.value ? state.value?.storage.unfinished_bytes || 0 : 0));
const percent = computed(() => {
  const value = state.value?.progress?.percent;
  return typeof value === "number" && Number.isFinite(value) ? Math.max(0, Math.min(100, value)) : null;
});
function bytes(value: number): string {
  if (!value) return "0 B";
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  const index = Math.min(4, Math.floor(Math.log(value) / Math.log(1024)));
  return `${(value / 1024 ** index).toFixed(index > 1 ? 1 : 0)} ${units[index]}`;
}
function date(value: string): string { return value ? new Date(value).toLocaleString() : ""; }
function apply(value: WorkerStatus): void {
  state.value = value;
  if (!dirty.value) { workerName.value = value.config.worker_name; ttsMode.value = value.config.tts_mode; }
}
async function refresh(storage = false): Promise<void> {
  const requestRevision = revision;
  try {
    const value = await getJson<WorkerStatus>(`/api/community/status${storage ? "?storage=true" : ""}`);
    if (!disposed && requestRevision === revision) { apply(value); statusError.value = ""; }
  } catch (cause) { if (!disposed) statusError.value = cause instanceof Error ? cause.message : "Worker status is unavailable."; }
}
async function poll(): Promise<void> {
  await refresh();
  if (!disposed) timer = setTimeout(() => void poll(), 2500);
}
async function action(name: string, payload: object = {}): Promise<void> {
  revision += 1;
  sending.value = true; error.value = ""; notice.value = "";
  try {
    const value = await postJson<WorkerStatus>(`/api/community/${name}`, payload);
    if (disposed) return;
    if (name === "settings") dirty.value = false;
    if (name === "cleanup") {
      notice.value = `Removed ${value.result?.removed_jobs || 0} community job folders and reclaimed ${bytes(value.result?.reclaimed_bytes || 0)}.`;
      cleanupOpen.value = false;
    }
    if (name === "connect") copied.value = false;
    apply(value);
  } catch (cause) { if (!disposed) error.value = cause instanceof Error ? cause.message : "The operation could not finish."; }
  finally { sending.value = false; }
}
async function enable(): Promise<void> {
  if (dirty.value) {
    await action("settings", { worker_name: workerName.value, tts_mode: ttsMode.value });
    if (error.value) return;
  }
  await action("enable");
}
async function previewCleanup(): Promise<void> {
  sending.value = true; error.value = "";
  try { await refresh(true); cleanupOpen.value = !statusError.value; }
  finally { sending.value = false; }
}
async function copyCode(): Promise<void> {
  try { await navigator.clipboard.writeText(state.value?.auth.user_code || ""); copied.value = true; }
  catch { error.value = "Select the code and copy it into GitHub."; }
}
watch(cleanupOpen, async open => { await nextTick(); if (open) cleanupDialog.value?.showModal(); else cleanupDialog.value?.close(); });
watch(logsOpen, async open => { await nextTick(); if (open) logDialog.value?.showModal(); else logDialog.value?.close(); });
onMounted(() => void poll());
onBeforeUnmount(() => { disposed = true; if (timer) clearTimeout(timer); });
</script>

<template>
  <section class="community-view" aria-labelledby="community-title">
    <header class="workspace-heading"><div><span class="eyebrow">Train together</span><h2 id="community-title">Community training</h2><p>Put this trainer to work on requested wake words. Your personal words keep their own workspace.</p></div><span class="pill" :class="state?.running ? 'success' : state?.stage === 'needs_attention' ? 'warning' : ''">{{ statusLabel }}</span></header>
    <p v-if="error || statusError" role="alert" class="community-error">{{ error || statusError }}</p>
    <p v-if="notice" role="status" class="community-notice">{{ notice }}</p>
    <div v-if="!state" class="loading-panel" role="status">Loading community worker…</div>
    <template v-else>
      <div class="community-stats">
        <article><span class="eyebrow">Your contributions here</span><strong>{{ state.completed_words.toLocaleString() }}</strong><span>words trained &amp; published</span><small>Count stays after cleanup.</small></article>
        <article><span class="eyebrow">Current work</span><strong class="community-stat-word">{{ state.active?.phrase || (state.config.enabled ? 'Listening for requests' : 'Taking a break') }}</strong><span>{{ state.active ? `Request #${state.active.issue}` : 'One training job at a time' }}</span><small>Shared queue with Mac and NVIDIA workers.</small></article>
        <article><span class="eyebrow">Space you can reclaim</span><strong>{{ bytes(state.storage.reclaimable_bytes) }}</strong><span>from {{ state.storage.completed_jobs }} published jobs</span><small>Shared downloads stay available.</small></article>
      </div>

      <div class="community-columns">
        <section class="community-panel"><div class="row"><UiIcon name="link" /><h3>GitHub connection</h3><span v-if="state.can_write" class="pill success">Ready</span></div>
          <p v-if="state.account">Connected as <strong>{{ state.account }}</strong>.</p><p v-else>Connect the account you want to publish community models with.</p>
          <p class="muted">Your account needs collaborator write access to <a href="https://github.com/TaterTotterson/Tater-Wake-Words" target="_blank" rel="noopener noreferrer">Tater-Wake-Words</a>. Sign-in alone does not grant access.</p>
          <div class="row community-actions"><button type="button" :disabled="sending || state.auth.busy || state.running" @click="action('connect')">{{ state.account ? 'Reconnect GitHub' : 'Connect GitHub' }}</button><button type="button" :disabled="sending || state.auth.busy || state.running" @click="action('check')">Check access</button><button v-if="state.account" type="button" :disabled="sending || state.auth.busy || state.running || state.config.enabled" @click="action('disconnect')">Disconnect</button></div>
          <div v-if="state.auth.user_code" class="community-signin"><p>Enter this code on GitHub:</p><div class="row"><strong class="community-code">{{ state.auth.user_code }}</strong><button type="button" @click="copyCode">{{ copied ? 'Copied' : 'Copy code' }}</button></div><a class="button primary" href="https://github.com/login/device" target="_blank" rel="noopener noreferrer">Open GitHub sign-in<UiIcon name="external" /></a></div>
          <p v-if="state.auth.message" role="status" :class="{ 'community-error': state.auth.error }">{{ state.auth.message }}</p><button v-if="state.auth.busy" type="button" :disabled="sending" @click="action('cancel_auth')">Cancel sign-in</button>
        </section>

        <section class="community-panel"><div class="row"><UiIcon name="settings" /><h3>Worker settings</h3></div>
          <label class="community-field">Worker name<input v-model="workerName" maxlength="64" :disabled="state.running || sending" @input="dirty = true" /></label>
          <label class="community-field">Voice generation<select v-model="ttsMode" :disabled="state.running || sending" @change="dirty = true"><option value="hybrid">Qwen + Pocket + Piper</option><option value="piper_pocket">Piper + Pocket · lighter</option><option value="piper">Piper only</option></select></label>
          <p class="muted">50,000 samples per word. Cloning modes use 50% child, 10% teen, and 40% adult voices. Finished models go to V10.</p>
          <div class="row community-actions"><button type="button" :disabled="!dirty || sending || state.running" @click="action('settings', { worker_name: workerName, tts_mode: ttsMode })">Save settings</button><button type="button" @click="emit('pocket')">Pocket setup</button></div>
        </section>
      </div>

      <section class="community-panel community-runtime"><div><span class="eyebrow">Worker activity</span><h3>{{ state.active ? `Training “${state.active.phrase}”` : statusLabel }}</h3><p role="status">{{ state.message }}</p><p v-if="state.progress?.label" class="muted">{{ state.progress.label }}<template v-if="percent !== null"> · {{ percent.toFixed(1) }}%</template></p><progress v-if="state.running" :value="percent === null ? undefined : percent" max="100" aria-label="Current community training stage" /></div>
        <div class="community-controls"><button v-if="!state.config.enabled && !state.running" type="button" class="primary" :disabled="sending || state.auth.busy" @click="enable">Enable worker</button><button v-if="state.config.enabled" type="button" :disabled="sending" @click="action('pause')">{{ state.running ? 'Pause after current job' : 'Pause worker' }}</button><button v-if="state.running" type="button" class="danger" :disabled="sending" @click="action('stop')">Stop now</button><button type="button" @click="logsOpen = true">View worker log</button></div>
        <small>Continues while this app’s server is running, even when the browser tab closes. An enabled worker resumes after the trainer restarts.</small>
      </section>

      <section class="community-panel"><div class="community-section-heading"><div><h3>Community storage</h3><p>Remove generated speech, features, checkpoints, and local job results when you take a break.</p></div><button type="button" :disabled="sending || state.config.enabled || state.running" @click="previewCleanup"><UiIcon name="trash" />Clean up job data</button></div><p class="muted">Keeps reusable datasets, voice models, runtimes, your GitHub connection, contribution history, and catalog recovery files. Personal wake words are stored separately.</p><p v-if="state.config.enabled || state.running" class="muted">Pause the worker and let it finish, or stop it, to clean up.</p></section>

      <section class="community-panel"><h3>Recent contributions</h3><p class="muted">Words successfully trained and published by this trainer.</p><div v-if="state.recent.length" class="community-history"><a v-for="row in state.recent" :key="row.issue" :href="`https://github.com/TaterTotterson/Tater-Wake-Words/issues/${row.issue}`" target="_blank" rel="noopener noreferrer"><span><strong>{{ row.phrase }}</strong><small>#{{ row.issue }} · {{ row.account }}</small></span><span>{{ date(row.finished_at) }}<UiIcon name="external" /></span></a></div><p v-else class="community-empty">Your first completed word will appear here.</p></section>
    </template>

    <dialog ref="cleanupDialog" class="community-dialog" aria-labelledby="community-cleanup-title" @close="cleanupOpen = false" @cancel="cleanupOpen = false"><template v-if="state"><h3 id="community-cleanup-title">Reclaim community job space</h3><p>Remove data for {{ state.storage.completed_jobs }} published jobs. Your contribution count and reusable downloads stay.</p><label v-if="state.storage.unfinished_jobs" class="row"><input v-model="includeUnfinished" type="checkbox" />Also discard {{ state.storage.unfinished_jobs }} unfinished jobs ({{ bytes(state.storage.unfinished_bytes) }})</label><p v-if="includeUnfinished" class="muted">Discarded jobs will need to generate their training data again. Any catalog upload waiting for recovery is kept.</p><strong class="community-cleanup-size">{{ bytes(reclaimable) }} to reclaim</strong><div class="row community-actions"><button type="button" :disabled="sending" @click="cleanupOpen = false">Cancel</button><button type="button" class="primary" :disabled="sending" @click="action('cleanup', { include_unfinished: includeUnfinished })">{{ sending ? 'Cleaning…' : 'Reclaim space' }}</button></div></template></dialog>
    <dialog ref="logDialog" class="community-dialog community-log-dialog" aria-labelledby="community-log-title" @close="logsOpen = false" @cancel="logsOpen = false"><div class="row"><h3 id="community-log-title">Community worker log</h3><button type="button" @click="logsOpen = false">Close</button></div><pre>{{ state?.logs.join('\n') || 'No community output yet.' }}</pre></dialog>
  </section>
</template>

<style scoped>
.community-view{display:grid;gap:22px;max-width:1260px;margin:auto}.community-view h3{margin:0}.community-view p{line-height:1.55}.community-stats{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}.community-stats article,.community-panel{border:1px solid var(--line,#d7ddd7);background:var(--surface,#fff);border-radius:18px;padding:24px}.community-stats article{display:flex;flex-direction:column;gap:8px;background:linear-gradient(135deg,rgba(111,144,77,.10),transparent)}.community-stats article>strong{font-size:2.4rem;line-height:1.2}.community-stats article>strong.community-stat-word{font-size:1.35rem;min-height:46px}.community-stats small,.muted,.community-runtime small{color:var(--muted,#6b756b);font-size:.88rem}.community-columns{display:grid;grid-template-columns:1fr 1fr;gap:20px}.community-field{display:grid;gap:7px;margin:18px 0}.community-field input,.community-field select{width:100%;box-sizing:border-box;min-height:40px;padding:9px 12px;border:1px solid var(--line);border-radius:9px;background:var(--field);color:var(--text);font:inherit}.community-field input:focus,.community-field select:focus{outline:2px solid var(--accent);outline-offset:2px}.community-actions{flex-wrap:wrap;gap:10px}.community-signin{margin:18px 0;padding:18px;border-radius:12px;background:rgba(111,144,77,.1)}.community-signin>a{margin-top:16px}.community-code{font:700 1.8rem ui-monospace,monospace;letter-spacing:.09em}.community-runtime{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:16px}.community-runtime small{grid-column:1/-1}.community-runtime progress{width:100%;max-width:600px}.community-controls{display:flex;align-items:center;flex-wrap:wrap;gap:10px}.community-section-heading{display:flex;align-items:center;justify-content:space-between;gap:20px}.community-history{display:grid}.community-history a{display:flex;align-items:center;justify-content:space-between;gap:18px;padding:15px 0;border-bottom:1px solid var(--line,#d7ddd7);text-decoration:none;color:inherit}.community-history a>span:first-child{display:grid;gap:4px}.community-history a>span:last-child{display:flex;align-items:center;gap:12px;font-size:.85rem;color:var(--muted,#6b756b)}.community-empty{padding:28px;text-align:center;background:rgba(111,144,77,.05);border-radius:12px}.community-error{color:#aa382d}.community-notice{padding:14px 18px;border-radius:12px;background:rgba(111,144,77,.12)}.community-dialog::backdrop{background:rgba(20,28,20,.5);backdrop-filter:blur(4px)}.community-dialog{border:1px solid var(--line);color:var(--text);width:min(560px,calc(100% - 48px));max-height:85vh;overflow:auto;padding:28px;border-radius:20px;background:var(--surface,#fff);box-shadow:0 20px 80px #0004}.community-cleanup-size{display:block;font-size:1.7rem;margin:24px 0}.community-log-dialog{width:min(1040px,100%)}.community-log-dialog>.row{justify-content:space-between}.community-log-dialog pre{max-height:65vh;overflow:auto;font-size:.78rem;white-space:pre-wrap;overflow-wrap:anywhere;background:#18221c;color:#dde8df;padding:18px;border-radius:10px}.community-dialog input[type=checkbox]{width:auto;flex-shrink:0}
@media(max-width:800px){.community-stats,.community-columns{grid-template-columns:1fr}.community-runtime{grid-template-columns:1fr}.community-section-heading{align-items:flex-start;flex-direction:column}.community-history a{align-items:flex-start;flex-direction:column}.community-panel,.community-stats article{padding:20px}}
</style>
