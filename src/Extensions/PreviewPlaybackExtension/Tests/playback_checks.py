"""Opt-in checks on a running managed fixture, outside browser PSS sampling."""
import contextlib
import hashlib
import subprocess
import tempfile
import time
from pathlib import Path

from playwright.sync_api import TimeoutError as PlaywrightTimeout

from perf import check


@contextlib.contextmanager
def fresh_profile(pw, executable):
    # Playwright forces focus on normal contexts, masking visibilitychange.
    # Connect to a temporary default profile without those overrides.
    with tempfile.TemporaryDirectory(prefix='preview-check-') as profile:
        port = Path(profile) / 'DevToolsActivePort'
        proc = subprocess.Popen([str(executable.resolve()), '--headless', '--no-first-run',
                                 '--disable-background-networking', '--disable-dev-shm-usage',
                                 '--remote-debugging-address=127.0.0.1', '--remote-debugging-port=0',
                                 '--user-data-dir=' + profile, '--window-size=1920,1080',
                                 '--autoplay-policy=no-user-gesture-required', 'about:blank'],
                                stderr=subprocess.DEVNULL)
        try:
            for _ in range(150):
                if port.exists() and port.read_text().strip():
                    break
                check(proc.poll() is None, 'Check browser exited during startup')
                time.sleep(.1)
            else:
                raise RuntimeError('Check browser startup timed out')
            address = 'http://127.0.0.1:' + port.read_text().splitlines()[0]
            with pw.chromium.connect_over_cdp(address, no_defaults=True) as browser:
                page = browser.contexts[0].new_page()
                page.set_viewport_size({'width': 1920, 'height': 1080})
                yield page, browser.version
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def motion(page, limit):
    try:
        page.wait_for_function('limit => grid.saturated(limit)', arg=limit, timeout=12000)
    except PlaywrightTimeout as exc:
        state = page.evaluate('grid.state()')
        raise RuntimeError(f'Expected {limit} active slots, observed {state}') from exc
    clip = page.evaluate('grid.select()')
    samples, hashes = [], []
    # Canvas drawImage can return only frame zero for an animated WebP.
    # Capture the same isolated, visible History pixels on the compositor instead.
    for i in range(4):
        if i:
            page.wait_for_timeout(235)
        samples.append(page.evaluate('limit => grid.sample(limit)', limit))
        hashes.append(hashlib.sha256(page.screenshot(clip=clip)).hexdigest())
    check(len(set(hashes)) >= 3, 'History pixels did not advance')
    for track in zip(*samples):
        check(track[-1]['frames'] > track[0]['frames'] and
              any(b['seconds'] > a['seconds'] for a, b in zip(track, track[1:])),
              f'Batch failed to advance: {track}')
    return dict(state=page.evaluate('grid.state()'), batchSamples=samples, historyFrameHashes=hashes)


def background(page):
    # Playwright normally forces foreground focus even when a tab is covered.
    session = page.context.new_cdp_session(page)
    session.send('Emulation.setFocusEmulationEnabled', {'enabled': False})
    other = page.context.new_page()
    try:
        other.bring_to_front()
        page.wait_for_timeout(450)
        method = 'tab switch'
        if not page.evaluate('document.hidden'):
            # Some headless shells keep every tab visible. Ask Chromium itself
            # to freeze the document and observe its trusted lifecycle events.
            method = 'CDP freeze/resume'
            session.send('Page.setWebLifecycleState', {'state': 'frozen'})
            page.wait_for_timeout(450)
            session.send('Page.setWebLifecycleState', {'state': 'active'})
    finally:
        page.bring_to_front()
        other.close()
    if page.evaluate('document.hidden'):
        method += ' + Chromium focus emulation'
        session.send('Emulation.setFocusEmulationEnabled', {'enabled': True})
    page.wait_for_function('!document.hidden', timeout=5000)
    events = page.evaluate('grid.events')
    check(events and events[-1]['hidden'] is False and all(e['trusted'] for e in events),
          f'Missing native tab lifecycle events: {events}')
    hidden = [e for e in events if e['hidden']]
    check(hidden and all(e['batch'] == e['history'] == e['posters'] == e['playing'] == e['holding'] == 0
                         for e in hidden),
          f'Thumbnails survived hiding: {events}')
    return dict(method=method, events=events, native=any(e['trusted'] for e in hidden))


def run_checks(pw, executable, url, files):
    """Give each simulated device a fresh browser profile."""
    script = Path(__file__).with_name('playback_grid.js').read_text()
    profiles = []
    for memory, cores, limit in [(8, 8, 24), (4, 8, 8), (8, 4, 8)]:
        with fresh_profile(pw, executable) as (page, version):
            errors = []
            decoders = {}
            def decoder_properties(event):
                for prop in event['properties']:
                    if prop['name'] in ('kVideoDecoderName', 'kIsPlatformVideoDecoder', 'kVideoTracks'):
                        decoders.setdefault(prop['name'], set()).add(prop['value'])
            media = page.context.new_cdp_session(page)
            media.on('Media.playerPropertiesChanged', decoder_properties)
            media.send('Media.enable')
            page.on('pageerror', lambda error: errors.append(str(error)[:250]))
            page.add_init_script(f"""
                Object.defineProperties(navigator, {{
                    deviceMemory: {{value: {memory}}}, hardwareConcurrency: {{value: {cores}}}
                }});
                localStorage.setItem('image_history_sort_by', 'Date');
                window.mediaErrors = 0;
                document.addEventListener('error', e => {{
                    if (e.target.closest?.('#current_image_batch, #imagehistorybrowser-content') &&
                        e.target.matches('video, source, img[src]')) window.mediaErrors++;
                }}, true);
            """)
            page.goto(url + '/Text2Image', wait_until='domcontentloaded')
            page.wait_for_function("""typeof imageHistoryBrowser !== 'undefined' &&
                imageHistoryBrowser.lastFiles?.length === 1000 &&
                document.querySelectorAll('#imagehistorybrowser-content [data-src$=".mp4"] > img').length >= 30""",
                                   timeout=20000)
            page.evaluate(script, files)
            result = dict(chromium=version, deviceMemory=memory, hardwareConcurrency=cores, limit=limit,
                          before=motion(page, limit), visibility=background(page), after=motion(page, limit),
                          mediaErrors=page.evaluate('window.mediaErrors'), errors=errors)
            check(not result['mediaErrors'] and not errors, result)
            result['decoders'] = {key: sorted(values) for key, values in decoders.items()}
            profiles.append(result)
    return profiles
