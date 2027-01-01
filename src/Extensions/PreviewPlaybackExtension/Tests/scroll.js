// Playwright evaluates this file only in its disposable Text2Image page.
(batchFiles) => {
    const batch = document.getElementById('current_image_batch');
    const history = document.getElementById('imagehistorybrowser-content');
    const files = new Map(imageHistoryBrowser.lastFiles.map(x => [x.data.name, x.data]));
    const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
    const first = files.get(batchFiles.find(name => name.endsWith('.jpg')));
    autoLoadImagesElem.checked = false;
    setCurrentImage(first.src, first.metadata, 'main');
    const historyToggle = () => document.getElementById('image_history_allow_anims');
    const videos = () => [...batch.querySelectorAll('video')];
    const animations = () => [...history.querySelectorAll('img')].filter(n =>
        n.src.includes('.mp4?preview=true') && !n.src.includes('noanim') && n.naturalWidth);
    let shifts = 0;
    const observer = new PerformanceObserver(list => {
        for (const entry of list.getEntries()) {
            if (!entry.hadRecentInput) shifts += entry.value;
        }
    });
    observer.observe({type: 'layout-shift'});
    function outside(node, panel) {
        const rect = node.getBoundingClientRect();
        const clip = panel.getBoundingClientRect();
        return rect.bottom <= clip.top || rect.top >= clip.bottom ||
            rect.right <= clip.left || rect.left >= clip.right;
    }
    window.testRun = {
        async populate() {
            // Trigger the stock lazy sections, including the one after tile 513.
            for (let i = 0; i < 200; i++) {
                history.scrollTop += 300;
                await delay(20);
                if (history.querySelectorAll('.image-block').length === 1000 &&
                    history.scrollTop + history.clientHeight >= history.scrollHeight - 1) break;
            }
            history.scrollTop = 0;
            await delay(900);
            shifts = 0;
            for (let i = 0; i < batchFiles.length; i++) {
                const f = files.get(batchFiles[i]);
                gotImageResult(f.src, f.metadata, i + '_0');
                if (i % 25 === 24) await delay(140);
            }
            batch.scrollTop = 0;
            await delay(2000);
        },
        async scroll(down) {
            const start = performance.now();
            let last = start, worst = 0, frames = 0;
            for (;;) {
                await new Promise(requestAnimationFrame);
                const now = performance.now();
                const ratio = Math.min((now - start) / 1550, 1);
                worst = Math.max(worst, now - last);
                last = now;
                frames++;
                for (const panel of [history, batch]) {
                    panel.scrollTop = (down ? ratio : 1 - ratio) * (panel.scrollHeight - panel.clientHeight);
                }
                if (ratio === 1) break;
            }
            await delay(850);
            return {frames, worstFrameMs: Math.round(worst)};
        },
        sample() {
            const all = videos();
            const live = all.filter(v => v.currentTime > 0 && !v.paused && v.readyState >= 2);
            // Chromium retains currentSrc after load() resets a player to HAVE_NOTHING.
            const loaded = all.filter(v => v.hasAttribute('src') || v.readyState > 0 || v.networkState === 2);
            const anim = animations();
            return {
                cards: batch.querySelectorAll('.image-block').length,
                history: history.querySelectorAll('.image-block').length,
                clips: all.length, loaded: loaded.length, playing: live.length, animated: anim.length,
                outside: loaded.filter(v => outside(v, batch)).length + anim.filter(n => outside(n, history)).length,
                progress: [batch, history].map(p => p.scrollTop / (p.scrollHeight - p.clientHeight)),
                layoutShiftSum: +shifts.toFixed(4)
            };
        },
        async controls() {
            const active = videos().find(v => v.currentTime && !v.paused);
            if (!active) throw Error('No active Batch preview');
            const card = active.closest('.image-block');
            const {src, metadata} = card.dataset;
            card.click();
            await delay(450);
            const main = currentImageHelper.getCurrentImage();
            if (main.dataset.src !== src || main.tagName !== 'VIDEO') throw Error('Wrong selected result');
            playBatchVideosElem.click();
            await delay(450);
            if (videos().some(v => v.hasAttribute('src') || v.readyState || v.networkState === 2 || !v.paused)) throw Error('Batch did not unload');
            if (!active.poster || !active.poster.includes('noanim=true')) throw Error('No still poster');
            if (!main.currentSrc || !main.isConnected || card.dataset.metadata !== metadata) throw Error('Selection changed');
            playBatchVideosElem.click();
            await delay(1100);
            if (!videos().some(v => v.currentTime > 0 && !v.paused)) throw Error('Batch did not restart');
            historyToggle().click();
            await delay(1100);
            if (animations().length) throw Error('History is still animating');
            historyToggle().click();
            for (let i = 0; i < 50 && !animations().length; i++) await delay(100);
            if (!animations().length) throw Error('History did not restart');
            if (!shiftToNextImagePreview(true, false, true)) throw Error('Arrow navigation failed');
            await delay(300);
            if (currentImageHelper.getCurrentImage().dataset.src === src) throw Error('Selection did not advance');
            const prior = videos();
            clearBatch();
            const div = appendImage(batch, first.src, 'test_0', 'preview', metadata, 'batch');
            GenerateHandler.prototype.setImageFor({div}, src);
            await delay(1100);
            const result = div.querySelector('video');
            if (!result?.currentTime || result.paused || !result.poster) throw Error('Preview replacement failed');
            prior.push(result);
            clearBatch();
            await delay(500);
            if (prior.some(v => v.hasAttribute('src') || v.readyState || v.networkState === 2 || !v.paused)) throw Error('Removed player survived clear');
            return ['selection', 'metadata', 'batch off/on', 'history off/on', 'arrow navigation', 'preview replacement', 'clear'];
        }
    };
    return {files: files.size, clips: [...files.keys()].filter(n => n.endsWith('.mp4')).length,
            autoplay: playBatchVideosElem.checked && historyToggle().checked};
}
