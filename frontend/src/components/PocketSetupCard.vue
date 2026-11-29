<script setup lang="ts">
import { nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { getJson, postJson } from "../api";
import UiIcon from "./UiIcon.vue";

interface SetupStatus {
  stage: string; message?: string; ready: boolean; busy: boolean;
  verification_url?: string; user_code?: string; account?: string;
  local_access?: boolean;
}
const props = defineProps<{ language: string; open: boolean; showBanner: boolean }>();
const emit = defineEmits<{ "update:open": [value: boolean] }>();
const agreement = "https://huggingface.co/kyutai/pocket-tts";
const state = ref<SetupStatus>({ stage: "not_ready", ready: false, busy: false });
const dialog = ref<HTMLDialogElement | null>(null);
const statusLoaded = ref(false);
const sending = ref(false);
const error = ref("");
const copied = ref(false);
let timer: ReturnType<typeof setInterval> | undefined;
let disposed = false;
function endpoint(path: string): string { return `/api/pocket/${path}?language=${encodeURIComponent(props.language)}`; }
async function refresh(): Promise<void> {
  const language = props.language;
  try {
    const result = await getJson<SetupStatus>(endpoint("status"));
    if (!disposed && language === props.language) { state.value = result; statusLoaded.value = true; error.value = ""; }
  } catch (cause) {
    if (!disposed) error.value = cause instanceof Error ? cause.message : "Pocket status is unavailable.";
  }
}
async function action(name: "connect" | "check" | "cancel"): Promise<void> {
  sending.value = true; error.value = "";
  if (name === "connect") copied.value = false;
  try { state.value = await postJson<SetupStatus>(endpoint(name)); }
  catch (cause) { error.value = cause instanceof Error ? cause.message : "Pocket setup could not start."; }
  finally { sending.value = false; }
}
async function copyCode(): Promise<void> {
  try { await navigator.clipboard.writeText(state.value.user_code || ""); copied.value = true; }
  catch { error.value = "Select the sign-in code above and copy it to Hugging Face."; }
}
watch(() => props.open, async (open) => {
  await nextTick();
  if (open && !dialog.value?.open) { dialog.value?.showModal(); void refresh(); }
  else if (!open) dialog.value?.close();
});
watch(() => props.language, () => { statusLoaded.value = false; error.value = ""; void refresh(); });
onMounted(() => {
  void refresh();
  timer = setInterval(() => { void refresh(); }, 2000);
  if (props.open) dialog.value?.showModal();
});
onBeforeUnmount(() => { disposed = true; if (timer) clearInterval(timer); });
</script>

<template>
  <section v-if="showBanner && statusLoaded && !state.ready" class="pocket-card" aria-label="Pocket voice setup">
    <div class="pocket-description">
      <div class="row"><strong>Pocket voice agreement</strong><span class="pill" :class="state.ready ? 'success' : 'warning'">{{ state.ready ? 'Ready on this trainer' : state.busy ? 'Setup in progress' : 'One-time setup required' }}</span></div>
      <p>{{ state.ready ? 'Pocket’s cloning model is downloaded and ready for your training.' : 'To include Pocket’s cloned voices, accept its agreement and connect your Hugging Face account.' }}</p>
    </div>
    <div class="row pocket-actions">
      <a class="button" :class="!state.ready ? 'primary' : ''" :href="agreement" target="_blank" rel="noopener noreferrer" @click="emit('update:open', true)"><UiIcon name="external" />Open Pocket agreement</a>
      <button type="button" @click="emit('update:open', true)">{{ state.ready ? 'Pocket setup' : state.busy ? 'View setup' : 'Connect and download' }}</button>
    </div>
  </section>
  <dialog ref="dialog" class="pocket-dialog" aria-labelledby="pocket-setup-title" @close="emit('update:open', false)" @cancel="emit('update:open', false)">
    <header><div><span class="eyebrow">One-time voice setup</span><h2 id="pocket-setup-title">Set up Pocket voices</h2></div><button type="button" @click="emit('update:open', false)">Close</button></header>
    <p>The trainer handles sign-in and downloads. Approve the agreement and sign-in on Hugging Face’s website. You won’t need Terminal commands or access tokens.</p>
    <ol class="pocket-steps">
      <li><strong>Accept Pocket’s agreement</strong><p>Sign in to Hugging Face and accept the conditions for <b>kyutai/pocket-tts</b>.</p><a class="button" :href="agreement" target="_blank" rel="noopener noreferrer"><UiIcon name="external" />Open Pocket agreement</a></li>
      <li><strong>Connect your account</strong><p>Use the same account that accepted the agreement.</p><button type="button" :disabled="state.busy || sending || state.local_access === false" @click="action('connect')">Connect Hugging Face</button>
        <div v-if="state.stage === 'waiting' && state.verification_url" class="pocket-authorization"><a class="button primary" :href="state.verification_url" target="_blank" rel="noopener noreferrer"><UiIcon name="external" />Open secure sign-in</a><p v-if="state.user_code">If asked for a code, enter <strong class="pocket-code">{{ state.user_code }}</strong>. <button type="button" @click="copyCode"><UiIcon name="copy" />{{ copied ? 'Copied' : 'Copy sign-in code' }}</button></p><small>Return here after approving. The download starts automatically.</small></div>
      </li>
      <li><strong>Download and verify</strong><p>Already connected, or just accepted the agreement? Check access and download the cloning model. Matching downloads are reused.</p><button type="button" :disabled="state.busy || sending || state.local_access === false" @click="action('check')"><UiIcon name="download" />Check and download</button></li>
    </ol>
    <div class="pocket-result" role="status" aria-live="polite"><strong v-if="state.ready">✓ Pocket voice cloning is ready</strong><p>{{ error || state.message || 'Accept the agreement, then connect your account.' }}</p><small v-if="state.account">Connected as {{ state.account }}</small><progress v-if="state.busy && state.stage !== 'waiting'" aria-label="Preparing Pocket voice cloning" /></div>
    <footer><button v-if="state.busy && state.local_access !== false" type="button" class="danger" :disabled="sending" @click="action('cancel')">Cancel setup</button><button type="button" :class="state.ready ? 'primary' : ''" @click="emit('update:open', false)">{{ state.ready ? 'Done' : 'Close' }}</button></footer>
  </dialog>
</template>

<style scoped>
.pocket-card { display:flex; justify-content:space-between; align-items:center; gap:20px; border:1px solid var(--line); border-radius:14px; padding:16px 20px; background:var(--panel); margin-bottom:20px; }
.pocket-description { min-width:0; }.pocket-description p { margin:5px 0 0; color:var(--muted); font-size:13px; }.pocket-actions { flex-shrink:0; justify-content:flex-end; }
.pocket-dialog { color:var(--text); background:var(--panel); border:1px solid var(--line); border-radius:18px; padding:24px; width:min(660px,calc(100vw - 40px)); max-height:85vh; overflow:auto; }
.pocket-dialog::backdrop { background:var(--backdrop); }.pocket-dialog header { display:flex; align-items:center; justify-content:space-between; gap:16px; }.pocket-dialog h2 { margin:3px 0 0; }.pocket-dialog p { color:var(--muted); }
.pocket-steps { padding-left:24px; }.pocket-steps li { padding:12px 0; }.pocket-steps p { margin:5px 0 12px; }.pocket-authorization { margin-top:14px; padding:14px; background:var(--field); border-radius:10px; }.pocket-code { letter-spacing:.08em; color:var(--text); white-space:nowrap; }
.pocket-result { padding:14px; background:var(--field); border-radius:10px; }.pocket-result p { margin:5px 0; }.pocket-result strong { color:var(--green); }.pocket-result progress { width:100%; margin-top:10px; accent-color:var(--action); }.pocket-dialog footer { display:flex; justify-content:flex-end; gap:12px; margin-top:20px; }
@media(max-width:1000px) { .pocket-card { align-items:flex-start; flex-direction:column; gap:12px; }.pocket-actions { justify-content:flex-start; flex-wrap:wrap; } }
</style>
