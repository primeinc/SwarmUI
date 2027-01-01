# Does preview memory level off?

Use the Linux setup in [the extension README](../README.md). Run these commands from the repository root with the benchmark Python environment active. Set CHROME to a Chromium executable with H.264 support.

```sh
tests=src/Extensions/PreviewPlaybackExtension/Tests
python "$tests/soak.py" --chromium "$CHROME" --output perf-results-soak.json
python "$tests/soak.py" --chromium "$CHROME" --stress --output perf-results-soak-stress.json
python "$tests/soak.py" --chromium "$CHROME" --checks-only --output perf-results-checks.json
```

These are separate, opt-in invocations. The default quick comparison still runs via `perf.py` with its 180-second limit. Run one benchmark at a time. No results, browser binaries or generated clips need to be committed.

## Read the memory trace

Each soak starts a clean managed Generate page. It reuses the quick or stress media recipe, the existing scroll routine, and browser process-tree PSS sampling. The first three round trips include the original five-second idle. Another 60 trips run on the same page by default. Change the total with `--trips` (minimum 33). There is no forced garbage collection. The page idles for 30 seconds after the last trip. The test then clears Batch and waits 15 more seconds with History still present.

- Compare like positions. `afterBaseline.windows` summarizes top-of-panel PSS for each complete block of ten trips after the initial three. Block end 10 means trip 13.
- `last30MiBPerMinute` is the least-squares trend against elapsed time for the last 30 returns to the top. Inspect the range and the raw trace alongside it. Spikes followed by reclamation can distort a short trend.
- `pssMiB` contains time in seconds from script start and browser PSS in MiB. `peakMiB` includes the idle and clear periods. Server RAM and dedicated VRAM are excluded.
- `mp4Requested` counts distinct MP4 URLs through the initial idle. `postBaselineMp4Urls` starts a new set for the subsequent trips. The same URLs can appear in both sets.
- `passed` means the run completed its functional checks. A plateau must be evaluated from the trace. A few minutes of level memory cannot rule out slower growth.

## Verify playback independently

The checks-only run rearranges existing Generate thumbnails into a dense test grid of two Batch videos and 30 History previews. It simulates device reports of 8 GiB and eight cores, 4 GiB and eight cores, and 8 GiB and four cores. It checks the 24- and eight-slot limits before and after hiding the page, Batch presentation times and displayed frame counts, and changes in rendered History pixels for a fixed URL.

Inspect `visibility.method` and `visibility.native`. The check requires trusted hidden and visible events. If a tab switch alone leaves a headless page visible, the test requests a Chromium freeze, resume and refocus via the debugging protocol. These tests use synthetic media and reported device capabilities. Actual hardware playback needs a separate measurement on the target device.

For an additional check, pass `--checks-only --clip /path/to/local-video` to use a trusted local sample. FFmpeg renders five silent seconds to 768 × 576 and 1920 × 1080 H.264, preserving aspect ratio with padding. The output records the source digest, rendered dimensions and available Chromium decoder properties. It contains no video data. A larger encode of a small original tests output dimensions without adding source detail. The standard memory fixtures do not accept the clip option.

For the stress soak, `diagnostics` samples process types, JavaScript heap usage in bytes and DOM counters after a settled checkpoint. Process types come from the Chromium debugging protocol and can omit subprocesses. Use the independently sampled whole-tree PSS for totals.
