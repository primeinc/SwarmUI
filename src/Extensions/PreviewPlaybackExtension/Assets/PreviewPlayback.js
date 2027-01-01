// Keep Swarm's cards, click handlers and metadata. Only manage thumbnail media.
(() => {
    if (!window.IntersectionObserver || !window.MutationObserver) {
        return;
    }

    const previews = new WeakMap();
    const visible = new Set();
    const lowMemory = navigator.deviceMemory <= 4 || navigator.hardwareConcurrency <= 4;
    const maxPlaying = lowMemory ? 8 : 24;
    const dwellMs = 300;
    const posterDelayMs = 70;
    const minRatio = 0.25;
    let nextUpdate;

    function show(item, mode) {
        if (mode === item.mode) {
            return;
        }
        const {node, url, poster, batch} = item;
        item.mode = mode;
        if (!batch) {
            if (mode === 'empty') {
                node.removeAttribute('src');
            }
            else {
                node.src = mode === 'playing' ? url : poster;
            }
            return;
        }
        if (mode === 'empty') {
            node.removeAttribute('poster');
        }
        else if (!node.hasAttribute('poster')) {
            node.poster = poster;
        }
        if (mode === 'playing') {
            node.src = url;
            node.play().catch(() => {
                // A quick scroll may already have retired this request.
                if (item.mode === 'playing' && node.paused) {
                    show(item, 'still');
                }
            });
        }
        else if (node.hasAttribute('src')) {
            node.pause();
            node.removeAttribute('src');
            node.load();
        }
    }

    function refresh() {
        clearTimeout(nextUpdate);
        const now = performance.now();
        const batchOn = document.getElementById('play_batch_videos_checkbox')?.checked;
        const historyOn = document.getElementById('image_history_allow_anims')?.checked;
        let wait = Infinity;
        let slots = maxPlaying;
        // Prefer live Batch results to History when many small thumbnails fit.
        for (const item of [...visible].sort((a, b) => b.batch - a.batch || b.ratio - a.ratio)) {
            if (document.hidden || !item.node.isConnected) {
                show(item, 'empty');
                item.since = item.arrived = null;
                continue;
            }
            // Avoid decoding even the poster for tiles that fly by in a fling.
            item.arrived ??= now;
            const posterWait = item.arrived + posterDelayMs - now;
            let animate = false;
            if ((item.batch ? batchOn : historyOn) && item.ratio >= minRatio) {
                item.since ??= now;
                const remaining = item.since + dwellMs - now;
                if (remaining > 0) {
                    wait = Math.min(remaining, wait);
                }
                else if (slots > 0) {
                    animate = true;
                    slots--;
                }
            }
            else {
                item.since = null;
            }
            if (posterWait > 0) {
                wait = Math.min(wait, posterWait);
            }
            else {
                show(item, animate ? 'playing' : 'still');
            }
        }
        if (isFinite(wait)) {
            nextUpdate = setTimeout(refresh, Math.ceil(wait));
        }
    }

    const viewport = new IntersectionObserver(entries => {
        for (const entry of entries) {
            const item = previews.get(entry.target);
            if (!item) {
                continue;
            }
            item.ratio = entry.intersectionRatio;
            if (entry.isIntersecting && item.ratio > 0) {
                visible.add(item);
            }
            else {
                visible.delete(item);
                item.since = item.arrived = null;
                show(item, 'empty');
            }
        }
        refresh();
    }, {threshold: [0, 0.001, minRatio, 0.75]});

    function sizeBatch(node, card, width, height) {
        const ratio = Number(width) / Number(height);
        if (Number.isFinite(ratio) && ratio > 0) {
            card.style.width = 'calc(' + (ratio * 10).toFixed(2) + 'rem + 2px)';
            node.style.aspectRatio = 'auto ' + ratio;
        }
    }

    function reserveBatchSize(node, card) {
        let params;
        try {
            params = JSON.parse(card.dataset.metadata || '{}')?.sui_image_params;
        }
        catch {
            // Some older results have free-form metadata.
        }
        sizeBatch(node, card, params?.width, params?.height);
    }

    function track(node, batch) {
        if (previews.has(node)) {
            viewport.observe(node);
            return;
        }
        if (batch && node.tagName === 'IMG') {
            const card = node.closest('.image-block');
            if (card && !node.complete && !card.dataset.is_generating && !card.dataset.is_placeholder) {
                reserveBatchSize(node, card);
            }
            return;
        }
        const source = batch && node.querySelector('source[src]');
        const raw = batch ? source?.getAttribute('src') : node.dataset.src;
        if (!raw || document.getElementById('usersettings_ui.history.usepreviews')?.checked === false) {
            return;
        }
        let url;
        try {
            url = new URL(raw, document.baseURI);
        }
        catch {
            return;
        }
        if (url.origin !== location.origin || !/\/(?:View|Output)\/.+\.(mp4|webm|mov|mpeg)$/i.test(url.pathname)
            || url.searchParams.has('noanim') || (!batch && url.searchParams.get('preview') !== 'true')) {
            return;
        }
        const poster = new URL(url);
        poster.searchParams.set('preview', 'true');
        poster.searchParams.set('noanim', 'true');
        if (batch) {
            // Handle both appendImage and a generation preview becoming a video.
            const card = node.closest('.image-block');
            if (!card || node.hasAttribute('src')) {
                return;
            }
            node.autoplay = false;
            node.preload = 'none';
            // The arrow-key handler reads source.src even on dormant videos.
            // Never let the browser select it implicitly. Play via video.src.
            // Keep the URL in fallback content. Only direct source children
            // participate in HTMLMediaElement resource selection.
            const fallback = document.createElement('span');
            fallback.hidden = true;
            fallback.append(source);
            node.append(fallback);
            node.addEventListener('play', () => {
                // Swarm's native on-toggle calls play() on every Batch video.
                if (!node.hasAttribute('src')) {
                    node.pause();
                }
            });
            node.load();
            reserveBatchSize(node, card);
            node.addEventListener('loadedmetadata', () => {
                sizeBatch(node, card, node.videoWidth, node.videoHeight);
            }, {once: true});
        }
        else {
            // Swarm's lazy loader skips images without this attribute.
            delete node.dataset.src;
            node.draggable = true;
            node.style.aspectRatio = 'auto 16 / 9';
        }
        previews.set(node, {node, batch, url: url.href, poster: poster.href, mode: 'empty'});
        viewport.observe(node);
    }

    function watch(root, batch) {
        if (!root) {
            return;
        }
        const selector = batch ? 'video.image-block-img-inner, img.image-block-img-inner' : 'img.image-block-img-inner';
        function visit(tree, callback) {
            if (tree.nodeType !== Node.ELEMENT_NODE) {
                return;
            }
            if (tree.matches(selector)) {
                callback(tree);
            }
            tree.querySelectorAll(selector).forEach(callback);
        }
        function add(node) {
            if (root.contains(node) && (batch || node.closest('#imagehistorybrowser-content'))) {
                track(node, batch);
            }
        }
        function remove(node) {
            const item = previews.get(node);
            if (item && !root.contains(node)) {
                viewport.unobserve(node);
                visible.delete(item);
                item.since = item.arrived = null;
                show(item, 'empty');
                // A weak entry lets Swarm reinsert the same card without refetching it now.
            }
        }
        new MutationObserver(records => {
            const count = visible.size;
            for (const record of records) {
                record.removedNodes.forEach(tree => visit(tree, remove));
                record.addedNodes.forEach(tree => visit(tree, add));
            }
            if (visible.size !== count) {
                refresh();
            }
        }).observe(root, {childList: true, subtree: true});
        visit(root, add);
    }

    function init() {
        watch(document.getElementById('current_image_batch'), true);
        watch(document.getElementById('image_history'), false);
        document.addEventListener('visibilitychange', refresh);
        document.addEventListener('change', event => {
            if (event.target.id === 'play_batch_videos_checkbox' || event.target.id === 'image_history_allow_anims') {
                refresh();
            }
        });
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init, {once: true});
    }
    else {
        init();
    }
})();
