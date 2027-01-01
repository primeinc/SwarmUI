"""Opt-in Chromium PSS soak. Never imported by the timed comparison."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

from playwright.sync_api import sync_playwright

import perf


def summarize(tops):
    # Compare equal positions. Changes of direction can change the live set.
    windows = []
    for i in range(0, len(tops) - 9, 10):
        block = tops[i:i + 10]
        values = [r['mib'] for r in block]
        windows.append(dict(end=i + 10, median=round(statistics.median(values), 2),
                            low=min(values), high=max(values)))
    tail = tops[-30:]
    ts = [r['seconds'] / 60 for r in tail]
    tm = statistics.mean(ts)
    slope = sum((t - tm) * r['mib'] for t, r in zip(ts, tail)) / sum((t - tm)**2 for t in ts)
    return dict(windows=windows, last30MiBPerMinute=round(slope, 3),
                last30RangeMiB=round(max(r['mib'] for r in tail) - min(r['mib'] for r in tail), 1))


def diagnostic_snapshot(cdp, tab):
    # Read after the regular checkpoint. Do not trigger garbage collection.
    pss = {}
    for info in cdp.send('SystemInfo.getProcessInfo')['processInfo']:
        try:
            lines = Path(f"/proc/{info['id']}/smaps_rollup").read_text().splitlines()
        except OSError:
            continue
        kib = sum(int(line.split()[1]) for line in lines if line.startswith('Pss:'))
        name = info['type']
        pss[name] = pss.get(name, 0) + kib
    return dict(pssByTypeMiB={k: round(v / 1024, 1) for k, v in pss.items()},
                heap=tab.send('Runtime.getHeapUsage'), dom=tab.send('Memory.getDOMCounters'))


def soak(browser, url, files, batch, history, trips, result, output):
    with perf.sample_ram(browser, result):
        # Use the exact three-trip baseline, including its five-second idle,
        # then keep scrolling the same page. No cache flush or forced GC.
        page = perf.run(browser, url, True, files, batch, history, result)
        rows = result['checkpoints']
        if batch == 350:
            cdp = browser.new_browser_cdp_session()
            tab = page.context.new_cdp_session(page)
        tops = []
        urls = set()
        page.on('request', lambda req: urls.add(req.url) if '/View/' in req.url
                and req.url.endswith('.mp4') else None)

        def record(stage, scroll=None):
            row = {} if scroll is None else page.evaluate('down => testRun.scroll(down)', scroll)
            row.update(page.evaluate('testRun.sample()'))
            row.update(stage=stage, seconds=perf.elapsed(), mib=result['pssMiB'][-1][1],
                       postBaselineMp4Urls=len(urls))
            if batch == 350 and scroll is not True:
                row['diagnostics'] = diagnostic_snapshot(cdp, tab)
            if stage.startswith('clear'):
                # The empty panel has zero scroll range, so its ratio is undefined.
                row['progress'][0] = None
            rows.append(row)
            perf.check(not result['errors'] and not page.evaluate('fixtureMediaErrors'), row)
            perf.check(row['outside'] == 0 and row['loaded'] + row['animated'] <= 24, row)
            if not stage.startswith('clear'):
                perf.check(row['cards'] == len(files) and row['history'] == 1000
                           and row['clips'] == batch and row['playing'] and row['animated'], row)
                perf.check(all(v is not None and abs(v - int(bool(scroll))) < .001
                               for v in row['progress']), row)
            else:
                perf.check(row['cards'] == 0 and row['loaded'] == 0, row)
            return row

        for i in range(4, trips + 1):
            record(f'bottom{i}', True)
            top = record(f'top{i}', False)
            tops.append(top)
            if i % 5 == 0 or i == trips:
                perf.log('trip', i, top['mib'], 'MiB')
                output.write_text(json.dumps(result, allow_nan=False) + '\n')
        result['afterBaseline'] = summarize(tops)
        for seconds in (5, 15, 30):
            page.wait_for_timeout({5: 5000, 15: 10000, 30: 15000}[seconds])
            perf.log('idle', seconds, record(f'idle{seconds}')['mib'])
        page.evaluate('clearBatch()')
        for seconds in (5, 15):
            page.wait_for_timeout(5000 if seconds == 5 else 10000)
            perf.log('clear', seconds, record(f'clear{seconds}')['mib'])
        result['mediaErrors'] = page.evaluate('fixtureMediaErrors')


def install_clips(root, files, source):
    """Exercise the two Batch slots with different sizes of an optional local video."""
    perf.check(source.is_file(), 'Provide an existing local test video')
    names = [name for name in files if name.endswith('.mp4')][:2]
    sizes = [(768, 576), (1920, 1080)]
    for name, (w, h) in zip(names, sizes):
        clip = root / 'Output/local' / name
        stamp = clip.stat().st_mtime
        params = clip.with_suffix('.swarm.json')
        data = json.loads(params.read_text())
        data['sui_image_params'].update(width=w, height=h)
        params.write_text(json.dumps(data))
        poster, animation = [clip.with_suffix('.swarmpreview' + ext) for ext in ('.jpg', '.webp')]
        # These sidecars start as hard links shared with the other previews.
        poster.unlink()
        animation.unlink()
        base = ['ffmpeg', '-v', 'error', '-nostdin', '-filter_threads', '1', '-threads', '2']
        scale = f'scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1'
        subprocess.run([*base, '-y', '-stream_loop', '-1', '-i', str(source), '-an', '-t', '5',
                        '-vf', scale, '-c:v', 'libx264', '-preset', 'veryfast', '-threads', '2',
                        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(clip)], check=True, timeout=60)
        subprocess.run([*base, '-i', str(clip), '-frames:v', '1', '-update', '1', str(poster),
                        '-vcodec', 'libwebp', '-vf', 'fps=6,scale=-2:128', '-compression_level', '2',
                        '-q:v', '60', '-loop', '0', '-threads', '1', str(animation)], check=True, timeout=30)
        os.utime(clip, (stamp, stamp))
    with source.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return dict(sha256=digest.hexdigest(), sizes=sizes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chromium', required=True, type=Path)
    parser.add_argument('--swarm-root', type=Path, default=perf.EXTENSION.parents[2])
    parser.add_argument('--stress', action='store_true')
    parser.add_argument('--trips', type=int, default=63, help='3 baseline plus at least 30 additional trips')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checks-only', action='store_true', help='Run additional playback checks instead')
    parser.add_argument('--clip', type=Path, help='Optional local video for the two Batch slots in --checks-only')
    args = parser.parse_args()
    if args.clip and not args.checks_only:
        parser.error('--clip requires --checks-only')
    if args.trips < 33:
        parser.error('use at least 33 trips')
    os.environ.update(DOTNET_CLI_TELEMETRY_OPTOUT='1', NuGetAudit='false', MAGICK_THREAD_LIMIT='1',
                      DOTNET_PROCESSOR_COUNT='3', NO_PROXY='localhost,127.0.0.1', no_proxy='localhost,127.0.0.1')
    batch, history = (350, 350) if args.stress else (80, 270)
    result = dict(mode='managed', batchVideos=batch, historyVideos=history,
                  trips=0 if args.checks_only else args.trips, passed=False)
    try:
        with tempfile.TemporaryDirectory(prefix='swarm-perf-', dir=Path.cwd()) as tmp:
            root = Path(tmp)
            perf.build(root, args.swarm_root.resolve())
            files = perf.fixtures(root, batch, history)
            if args.clip:
                result['clip'] = install_clips(root, files, args.clip)
            with perf.serve(root, True) as url, sync_playwright() as pw:
                perf.warm(root, url)
                if args.checks_only:
                    from playback_checks import run_checks
                    result['checks'] = run_checks(pw, args.chromium, url, files)
                    result['chromium'] = result['checks'][0]['chromium']
                    if args.clip:
                        expected = sorted(result['clip']['sizes'])
                        for profile in result['checks']:
                            for stage in ('before', 'after'):
                                got = sorted(map(tuple, profile[stage]['state']['sizes']))
                                perf.check(got == expected, f'Unexpected video dimensions {got}')
                else:
                    with pw.chromium.launch(executable_path=str(args.chromium.resolve()),
                                            args=['--autoplay-policy=no-user-gesture-required']) as browser:
                        result['chromium'] = browser.version
                        soak(browser, url, files, batch, history, args.trips, result, args.output)
        result['passed'] = True
    except Exception as exc:
        result['failure'] = str(exc)[:1500]
        raise
    finally:
        result['seconds'] = perf.elapsed()
        args.output.write_text(json.dumps(result, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
