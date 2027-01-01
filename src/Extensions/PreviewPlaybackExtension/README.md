# Viewport autoplay for SwarmUI

This fork includes a removable extension for Generate. The existing **Play Batch Videos** and **Allow Animation** switches still control their respective panels. Start SwarmUI normally on this branch. To undo the behavior, disable PreviewPlaybackExtension in the server's Extensions list, restart SwarmUI and reload the tab.

## Behavior

* When a saved video thumbnail enters the viewport, show a still after 70 ms. After 300 ms with at least 25% visible, play the Batch video or show History's animated preview. These delays let fast scrolling skip most downloads.
* Share up to 24 moving thumbnails across the two panels. Use eight when the browser reports at most four logical processors or 4 GiB of device memory. Give Batch priority. Other visible thumbnails keep their posters.
* Unload a player or animated preview when it leaves the viewport, its card disappears, or the tab goes into the background. Returning starts playback from the beginning. The main and fullscreen players operate independently.
* Keep card URLs and metadata in place. Reserve space from the saved dimensions where available. Swarm's arrow navigation reads a nested source URL, so dormant videos retain it in fallback content outside the browser's direct source list.
* Scope is local View and Output video paths with Swarm preview support. Inline data, remote URLs, and cards created while the user's preview setting is disabled retain native behavior. No new server endpoint, persistent setting or third-party gallery code is required.

## Repeat the comparison

Use a Linux checkout with Git, the .NET 8 SDK, Python 3.10+, FFmpeg with libx264 and libwebp, and a Chromium or Chrome executable with H.264 support. Run these commands from the fork root. Allow space for two gigabytes of disposable build and media files plus the NuGet cache.

```sh
test_dir=src/Extensions/PreviewPlaybackExtension/Tests
python -m venv .venv-perf
. .venv-perf/bin/activate
python -m pip install -r "$test_dir/requirements.txt"
dotnet restore src/SwarmUI.csproj
python "$test_dir/perf.py" --chromium /path/to/chrome --output perf-results.json
```

The timer includes the clean app build, extension compilation, media generation, startup, preview cache population, both fresh browser sessions and cleanup. Install the tools and restore the dependencies once before timing. The quick run returns a failure if it finishes at or above 180 seconds. For a hard CI deadline, run it under `timeout --kill-after=4s 175s`. This is an opt-in test. No background job runs on ordinary pushes.

| Run | Batch | History |
| --- | --- | --- |
| Default, both versions | 80 videos and 350 stills | 270 videos and 730 stills |
| Optional stress | 350 videos and 350 stills | 350 videos and 650 stills |

The quick case has 350 video placements. The 80 Batch clips also appear in History. The stress case uses the same 350 clips in both places. The fixture creates 1,000 saved results from one silent five-second 1280 × 720 H.264 pattern and one 1024 × 768 JPEG. Each result has its own URL and seed. Video sidecars include a still poster and a 6 fps animated WebP. This keeps the test reproducible and small. Natural content, codec complexity, larger outputs and hardware decoding can change the numbers.

```sh
# Check only the modified page at the larger load.
python "$test_dir/perf.py" --chromium /path/to/chrome --stress --mode managed --output perf-results-stress.json
```

Use `--mode stock` to measure the original alone. Stock at stress size can crash the renderer. Use separate runs for that size if both measurements are needed.

## Interpret the output

The fixture copies source into a temporary directory, excludes installed extensions, and uses a fresh loopback-only server with no generation backend. Stock runs without the extension folder. The managed server loads the extension through SwarmUI. The browser drives the real Generate page, lazy-loads all 1,000 History cards, adds results through Swarm's normal result handler and scrolls both panels down and back three times at 1920 × 1080. A still stays selected during sampling. Control checks run after memory sampling.

* `pssMiB` contains elapsed seconds and Linux proportional set size for the browser process tree, sampled about every 250 ms. It excludes the .NET server, GPU VRAM and Python. `peakMiB` is the largest sample.
* `loaded` counts Batch players holding or fetching data. `playing` requires playback time to advance past zero. `animated` counts loaded animated History URLs. `outside` counts loaded Batch players or animated History previews outside the panels at each settled checkpoint. Chromium can remember a URL after discarding its decoder.
* `mp4Requested` counts distinct full video request URLs. `layoutShiftSum` adds layout-shift entries without recent input since Batch fill began. It does not apply Lighthouse's session windows. `worstFrameMs` is the longest animation frame interval during each scroll.
* Inspect `passed`, `errors`, `mediaErrors`, and `controls`. An incomplete run or failed invariant exits nonzero. RAM varies by machine, so the test checks playback, panel coverage and resource release directly.

The parent repository ignores new paths under `src/Extensions`. Existing tracked files update normally. Use `git add -f` with the specific filename when adding a new source file. Keep generated media, browser binaries and results out of the commit.
