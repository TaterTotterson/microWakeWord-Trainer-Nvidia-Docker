- **New on-device wake verifier.** Training an English microWakeWord model now also trains a verifier and includes it in the wake bundle. On supported satellites, it checks audio after the wake detector fires to help reject room noise and similar-sounding phrases.
- **Personal recordings are optional.** The Trainer can build both models from generated audio. When you have reviewed false wakes, it uses them to improve both the wake detector and the verifier.
- **Automatic phrases to reject.** The Trainer suggests up to five sound-alike phrases you can edit before training. The watcher and community worker generate suggestions automatically. New community models publish to the V11 catalog.
- **Clearer training and results.** Verifier training has its own progress step. Each saved version shows how many genuine wakes the verifier accepted and how many false wakes it blocked in testing.
- **Easier cleanup and updates.** Delete unused training versions, or remove a wake word and its saved data from the **Manage** tab. Interface updates load without a forced refresh, and the UI stays more responsive during community training.

### Using the verifier with Tater or Home Assistant

Existing Tater and Home Assistant bridge versions that support schema 4 can load the new bundles and use their wake models. Running the verifier requires support from both Tater or the bridge and the satellite firmware.

If you already use an **offloaded STT wake check**, keep it enabled until your satellite reports that its on-device verifier is active. You can then turn off the offloaded wake check if you want wake verification to run entirely on the satellite.
