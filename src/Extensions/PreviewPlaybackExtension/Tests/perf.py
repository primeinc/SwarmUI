"""Run the real SwarmUI Generate tab on synthetic media in a disposable host."""
import argparse
import concurrent.futures
import contextlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request

import psutil
from playwright.sync_api import sync_playwright

EXTENSION = Path(__file__).resolve().parents[1]
START = time.monotonic()
FETCH = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def elapsed():
    return round(time.monotonic() - START, 2)


def log(*parts):
    print(f'[{elapsed():6.2f}s]', *parts, flush=True)


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def build(root, source):
    check((source / 'src/SwarmUI.csproj').is_file(), 'Set --swarm-root to a SwarmUI checkout')
    for name in ['src', 'languages', 'launchtools']:
        shutil.copytree(source / name, root / name,
                        ignore=shutil.ignore_patterns('bin', 'obj', 'Extensions', '.git', '__pycache__'))
    (root / 'Data').mkdir()
    (root / 'Data/Settings.fds').write_text(
        'IsInstalled: true\nMaintenance:\n    CheckForUpdates: false\n')
    subprocess.run(['dotnet', 'build', 'src/SwarmUI.csproj', '-c', 'Release',
                    '--disable-build-servers', '-o', 'src/bin/live_release', '-v:q'],
                   cwd=root, check=True, timeout=90)


def fixtures(root, batch_count, history_count):
    # Reuse encoded frames, with a different URL, seed, and metadata per result.
    out = root / 'Output/local'
    out.mkdir(parents=True)
    clip = root / 'clip.mp4'
    still = root / 'still.jpg'
    poster = root / 'poster.jpg'
    animated = root / 'animated.webp'

    def ffmpeg(*args):
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-filter_threads', '1',
                        '-threads', '1', *args], check=True, timeout=30)

    ffmpeg('-f', 'lavfi', '-i', 'testsrc2=size=1280x720:rate=24', '-t', '5',
           '-vcodec', 'libx264', '-preset', 'ultrafast', '-b:v', '1200k',
           '-threads', '2', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', clip)
    ffmpeg('-i', clip, '-frames:v', '1', '-update', '1', '-threads', '1', poster,
           '-vcodec', 'libwebp', '-vf', 'fps=6,scale=-2:128', '-compression_level', '2',
           '-q:v', '60', '-loop', '0', '-threads', '1', animated)
    ffmpeg('-f', 'lavfi', '-i', 'testsrc2=size=1024x768', '-frames:v', '1',
           '-update', '1', '-threads', '1', still)
    batch = []
    counts = {True: 0, False: 0}
    for i in range(1000):
        video = (i + 1) * history_count // 1000 > i * history_count // 1000
        media = clip if video else still
        dst = out / (f'{i:04}' + media.suffix)
        shutil.copyfile(media, dst)
        os.utime(dst, (1700000000 + i,) * 2)
        if video:
            for preview in [poster, animated]:
                os.link(preview, dst.with_suffix('.swarmpreview' + preview.suffix))
        width, height = (1280, 720) if video else (1024, 768)
        params = dict(width=width, height=height, seed=i, prompt='test pattern', steps=20)
        dst.with_suffix('.swarm.json').write_text(json.dumps({'sui_image_params': params}))
        limit = batch_count if video else 350
        if counts[video] < limit:
            batch.append((counts[video] / limit, dst.name))
        counts[video] += 1
    # Keep a clip visible even with Swarm's narrow one-column Batch pane.
    ordered = [name for _, name in sorted(batch)]
    for end, step in [(0, 1), (len(ordered) - 1, -1)]:
        index = end
        while not ordered[index].endswith('.mp4'):
            index += step
        ordered[end], ordered[index] = ordered[index], ordered[end]
    return ordered


@contextlib.contextmanager
def serve(root, enabled):
    if enabled:
        target = root / 'src/Extensions/PreviewPlaybackExtension'
        target.mkdir(parents=True)
        for filename in ['PreviewPlaybackExtension.cs', 'PreviewPlaybackExtension.csproj']:
            shutil.copy2(EXTENSION / filename, target)
        shutil.copytree(EXTENSION / 'Assets', target / 'Assets')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    cmd = ['dotnet', 'src/bin/live_release/SwarmUI.dll', '--host', '127.0.0.1',
           '--port', str(port), '--launch_mode', 'none', '--user_id', 'local']
    output = root / 'host.log'
    with output.open('w') as stream:
        proc = subprocess.Popen(cmd, cwd=root, stdout=stream, stderr=subprocess.STDOUT)
        try:
            for _ in range(100):
                check(proc.poll() is None, 'Host stopped during startup')
                try:
                    with FETCH.open(url + '/Text2Image', timeout=2) as page:
                        html = page.read()
                    break
                except OSError:
                    time.sleep(0.3)
            else:
                raise RuntimeError('SwarmUI startup timed out')
            check((b'PreviewPlayback.js' in html) == enabled, 'Unexpected extension registration')
            yield url
        except Exception:
            print(output.read_text(errors='replace')[-2200:])
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def warm(root, url):
    def fetch(name):
        with FETCH.open(url + '/View/local/' + name + '?preview=true', timeout=15) as response:
            data = response.read()
        if name.endswith('.mp4'):
            check(data.startswith(b'RIFF') and data.count(b'ANMF') >= 29, 'Missing animation ' + name)
        else:
            check(data.startswith((b'\xff\xd8', b'RIFF', b'\x89PNG')), 'Missing image ' + name)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        names = [f.name for f in (root / 'Output/local').iterdir()
                 if len(f.stem) == 4 and f.suffix in ('.mp4', '.jpg')]
        check(len(names) == 1000, 'Incomplete fixtures')
        list(pool.map(fetch, names))


@contextlib.contextmanager
def sample_ram(browser, result):
    """Sample Linux proportional set size across the Chromium process tree."""
    processes = browser.new_browser_cdp_session().send('SystemInfo.getProcessInfo')['processInfo']
    root = psutil.Process(next(p['id'] for p in processes if p['type'] == 'browser'))
    samples = result['pssMiB'] = []
    stop = threading.Event()

    def collect():
        while not stop.is_set():
            total = 0
            for proc in [root, *root.children(recursive=True)]:
                try:
                    with open(f'/proc/{proc.pid}/smaps_rollup') as stream:
                        total += sum(int(line.split()[1]) for line in stream if line.startswith('Pss:'))
                except OSError:
                    continue
            samples.append([elapsed(), round(total / 1024, 1)])
            stop.wait(.25)

    worker = threading.Thread(target=collect, daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()
        result['peakMiB'] = max((v for _, v in samples), default=0)


def run(browser, url, enabled, files, batch_count, history_count, result):
    page = browser.new_page(viewport={'width': 1920, 'height': 1080})
    check(page.evaluate('''Boolean(document.createElement('video').canPlayType('video/mp4; codecs="avc1.42E01E"'))'''),
          'Provide an H.264-capable browser with --chromium')
    errors = result['errors'] = []
    mp4 = set()
    page.on('pageerror', lambda err: errors.append(str(err)[:250]))

    def request(req):
        if '/View/' in req.url and req.url.endswith('.mp4'):
            mp4.add(req.url)

    page.on('request', request)
    page.on('response', lambda r: errors.append(f'{r.status} {r.url}')
            if '/View/' in r.url and r.status >= 400 else None)
    page.add_init_script("""localStorage.setItem('image_history_sort_by','Date');
        window.fixtureMediaErrors = 0;
        document.addEventListener('error', e => {
            if (e.target.closest?.('#current_image_batch, #imagehistorybrowser-content') &&
                e.target.matches('video, source, img[src]')) window.fixtureMediaErrors++;
        }, true);""")
    page.goto(url + '/Text2Image', wait_until='domcontentloaded')
    page.wait_for_function("""typeof imageHistoryBrowser !== 'undefined'
                            && imageHistoryBrowser.lastFiles?.length > 0""", timeout=20000)
    config = page.evaluate((EXTENSION / 'Tests/scroll.js').read_text(), files)
    check(config == dict(files=1000, clips=history_count, autoplay=True), config)
    log(result['mode'], 'ready', config)
    page.evaluate('testRun.populate()')
    samples = result['checkpoints'] = []
    for i in range(8):
        label = 'loaded' if not i else ('bottom' if i % 2 else 'top') + str((i + 1) // 2)
        row = {}
        if i == 7:
            label = 'idle'
            page.wait_for_timeout(5000)
        elif i:
            row = page.evaluate('down => testRun.scroll(down)', bool(i % 2))
        row.update(page.evaluate('testRun.sample()'))
        row.update(stage=label, mp4Requested=len(mp4), mib=result['pssMiB'][-1][1])
        samples.append(row)
        log(result['mode'], label, row['mib'], 'MiB', row['playing'], 'playing', row['animated'],
            'animated', len(mp4), 'MP4s', row['outside'], 'offscreen')
        check(row['history'] == 1000 and row['cards'] == len(files) and row['clips'] == batch_count, row)
        check(all(v is not None and abs(v - (i % 2 if i < 7 else 0)) < .001 for v in row['progress']), row)
        if enabled:
            check(row['outside'] == 0 and row['loaded'] + row['animated'] <= 24, row)
    check(any(row['playing'] for row in samples) and any(row['animated'] for row in samples), samples)
    if enabled:
        check(all(r['playing'] and r['animated'] for r in samples), 'Missing playback at a checkpoint')
        check(len(mp4) < batch_count // 2, 'Eager MP4 requests')
    result['mediaErrors'] = page.evaluate('fixtureMediaErrors')
    check(not errors and not result['mediaErrors'], (errors[:5], result['mediaErrors']))
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--swarm-root', type=Path, default=EXTENSION.parents[2])
    parser.add_argument('--chromium', help='Path to a Chromium build with H.264 playback')
    parser.add_argument('--stress', action='store_true', help='350 clips in each panel')
    parser.add_argument('--mode', choices=['both', 'stock', 'managed'], default='both')
    parser.add_argument('--output', type=Path, default=Path('perf-results.json'))
    args = parser.parse_args()
    os.environ.update(DOTNET_CLI_TELEMETRY_OPTOUT='1', NuGetAudit='false', MAGICK_THREAD_LIMIT='1',
                      DOTNET_PROCESSOR_COUNT='3', NO_PROXY='localhost,127.0.0.1', no_proxy='localhost,127.0.0.1')
    batch, history = (350, 350) if args.stress else (80, 270)
    results = dict(batchVideos=batch, batchImages=350, historyVideos=history, historyImages=1000-history, runs=[])
    try:
        with tempfile.TemporaryDirectory(prefix='swarm-perf-', dir=Path.cwd()) as tmp:
            root = Path(tmp)
            build(root, args.swarm_root.resolve())
            files = fixtures(root, batch, history)
            log('Built host and generated media')
            with sync_playwright() as pw:
                for name in (['stock', 'managed'] if args.mode == 'both' else [args.mode]):
                    enabled = name == 'managed'
                    result = dict(mode=name)
                    results['runs'].append(result)
                    with serve(root, enabled) as url:
                        warm(root, url)
                        log('Preview cache ready')
                        with pw.chromium.launch(executable_path=args.chromium,
                                                args=['--autoplay-policy=no-user-gesture-required']) as browser:
                            results['chromium'] = browser.version
                            with sample_ram(browser, result):
                                page = run(browser, url, enabled, files, batch, history, result)
                            check(result['peakMiB'] > 0, 'Linux /proc PSS unavailable')
                            if enabled:
                                result['controls'] = page.evaluate('testRun.controls()')
                                check(not result['errors'], result['errors'][:5])
                                result['mediaErrors'] = page.evaluate('fixtureMediaErrors')
                                check(not result['mediaErrors'], 'Media errors while testing controls')
                            result['passed'] = True
                            log(name, 'passed', result['peakMiB'], 'MiB peak')
        check(args.stress or elapsed() < 180, 'Quick run exceeded 180 seconds')
        results['passed'] = True
    finally:
        results['seconds'] = elapsed()
        args.output.write_text(json.dumps(results, indent=2) + '\n')
        log('Saved', args.output)


if __name__ == '__main__':
    main()
