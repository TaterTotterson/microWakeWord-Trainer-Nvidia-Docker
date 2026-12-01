# TTS worker recovery

Piper, Pocket, and Qwen retain completed raw audio when a worker fails during
generation. The trainer makes one fresh-process retry of that pass. The retry
checks its completion receipts and generates only missing, damaged, or changed
clips. Its log reports the number reused and remaining instead of resetting the
completed count to zero.

Piper and Qwen retry at batch size 1, then keep that smaller inference batch for
later passes of the same engine in the current generation run. Pocket generates
one clip at a time and retries in a fresh worker. Retries are bounded; persistent
failures return to the existing quota/refill handling. Cancellation and Pocket's
account-access check do not start an automatic retry.

Each raw output directory has a `.tts-completed.jsonl` journal. Receipts identify
the requested text, voice/reference, seed, model settings, and output checksum.
Reference audio content is included in the identity. Clips are written in a
hidden temporary directory and published atomically after their WAV frames have
been checked. A missing receipt or changed checksum causes regeneration.

Piper keeps its original speaker pair, voice, speed, and noise assignments when
retrying a subset at a smaller batch size. Every reused clip still goes through
the normal audio and speech checks. Resuming does not count it as accepted speech.

This recovery is for a failed TTS worker within a generation run. Restarting the
whole trainer still rebuilds an unfinished corpus. Matching, fully generated
corpora continue to use the existing cache; installing this fix does not force
them to regenerate. Already-running workers need updated code on a subsequent run.
