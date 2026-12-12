# Community training

Open **More → Community training** to turn an available Mac or NVIDIA trainer
into an optional worker for `TaterTotterson/Tater-Wake-Words`. It is off by default.

1. Choose **Connect GitHub**, copy the displayed code, and approve it on GitHub.
   This uses the official GitHub CLI device login. No pasted access token is needed.
2. The account must accept a collaborator invitation with repository write access.
   **Check access** verifies this; appearing in GitHub's contributor list is not enough.
3. Choose a worker name, finish **Pocket setup**, and select **Enable worker**.
   Community training always uses Qwen + Pocket + Piper, 50,000 samples, and the
   balanced 50% child / 10% teen / 40% adult English voice mix. The TTS mode is
   fixed for V11 on both trainers; saved lighter modes migrate automatically and
   API or environment overrides cannot select a different mode.

The worker trains MWW, OWW, NanoWakeWord CNN/GRU, and the wake-boundary model using
the app's normal training pipeline and quality gates. It publishes validated V11
packages with an on-device verifier profile when available, updates the catalog, and completes the GitHub request. It shares the
existing watcher's atomic claim tags and renewable leases, so Mac shell watchers
and built-in Mac/NVIDIA workers can use the same queue. Each installation keeps a
unique worker identity even when several machines use one GitHub account.

Only one personal or community job uses this app's training slot at a time.
Community work waits for personal training. Pause the community worker before
starting a personal run if it is already busy. Closing a browser tab does not stop
it; quitting the Mac trainer or stopping its Docker container stops its processes
safely. An enabled worker resumes when the app/server restarts.

**Pause after current job** finishes publication before pausing. **Stop now**
cancels training and detached TTS workers before releasing the request's claim.
Unfinished data stays available for recovery. Temporary network failures preserve
completed packages and unpushed catalog commits; they are retried without training
those complete packages again. Failed training is labeled `mww-failed` and is not
retried continuously.

## Separate storage and cleanup

The worker stores its state beneath `<trainer data>/community-training/`:

- `jobs/issue-<number>/`: isolated generated audio, features, checkpoints, reports,
  and local results. Personal samples, captures, and saved wake words never enter
  these jobs or the public community package.
- `state.json`: durable contribution history, worker identity, and settings.
- `auth/`: private, app-specific GitHub CLI login and Git configuration. Credentials
  are stored locally in this directory (plain text in Docker), protected by private
  directory/file permissions. This does not replace a Terminal GitHub login.
- `catalog/`: dedicated catalog checkout, including interrupted publication work.
- `pending-publications/`: compact receipts for finished models awaiting upload,
  so discarding their scratch data preserves credit when the upload is recovered.

Reusable datasets, child references, model downloads, voice caches, source
checkouts, and Python runtimes use the trainer's shared input storage. Companion
model runtimes and pretrained assets are also retained between jobs.

The worker automatically removes a job's local audio, features, checkpoints, and
other job files after verifying publication and closing its GitHub issue. Shared
inputs, the GitHub connection, catalog recovery files, and contribution history
are retained. Jobs awaiting publication or issue closeout keep their workspaces
for recovery.

For older job folders, pause the worker and use **Clean up job data**. The preview
shows how much space the published jobs use. Include unfinished jobs only when
you want to discard their generation and training progress.

The contribution count shows unique words successfully trained **and published by
this installation**. Recovered pre-existing catalog packages do not earn new
training credit. It survives cleanup, app/image updates, disconnecting GitHub, and
restarts. It is not an account-wide total across multiple PCs.

On macOS, sign-in and worker administration are available from the local Mac. In
Docker, use the trainer's normal web UI; device approval happens in your browser.
The Docker image includes GitHub CLI. A Mac without it downloads the official
portable CLI and verifies its published SHA-256 checksum during first setup.
