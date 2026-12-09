# Base
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv python3.12-dev python3-pip python-is-python3 \
    git gh procps wget curl unzip patch ninja-build build-essential cmake pkg-config \
    ca-certificates nano less libgomp1 ffmpeg sox libsox-fmt-all libsndfile1 espeak-ng perl \
 && rm -rf /var/lib/apt/lists/* \
 && mkdir -p /data

# Trainer UI port
EXPOSE 8789

# Script root
WORKDIR /root/mww-scripts

# Bash environment
COPY --chown=root:root --chmod=0755 .bashrc /root/

# Root-level entrypoints
COPY --chown=root:root --chmod=0755 \
    train_wake_word \
    run.sh \
    trainer_server.py \
    openwakeword_stage.py \
    requirements.txt \
    /root/mww-scripts/

COPY --chown=root:root --chmod=0644 \
    openwakeword-quality.patch \
    tts_config.py \
    tts_resume.py \
    pocket_setup.py \
    watcher_process.py \
    community_api.py \
    community_worker.py \
    community_storage.py \
    community_job.py \
    watcher.sh \
    watcher_claims.sh \
    watcher_cleanup.py \
    voice_mix.py \
    mww_hard_negatives.py \
    room_verifier.py \
    train_room_verifier.py \
    nanowakeword_stage.py \
    shared_feature_bank.py \
    dataset_download.py \
    training_summary.py \
    training_overview.py \
    training_progress.py \
    wake_bundle.py \
    wake_word_library.py \
    wake_word_versions.py \
    /root/mww-scripts/

# CLI folder
COPY --chown=root:root cli/ /root/mww-scripts/cli/
COPY --chown=root:root room_verifier_assets/ /root/mww-scripts/room_verifier_assets/

# Make all CLI scripts executable (avoids "Permission denied")
RUN chmod -R a+x /root/mww-scripts/cli

# Prebuilt Vue/TypeScript UI (Node.js is not required at runtime)
COPY --chown=root:root static/ /root/mww-scripts/static/

# trainer server
CMD ["/bin/bash", "-lc", "/root/mww-scripts/run.sh"]
