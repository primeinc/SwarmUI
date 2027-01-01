// In a fresh Generate tab, pack real preview elements into a fixed, oversubscribed grid.
(batchFiles) => {
    const batch = document.getElementById('current_image_batch');
    const historyRoot = document.getElementById('image_history');
    const history = document.getElementById('imagehistorybrowser-content');
    if (!playBatchVideosElem.checked || !document.getElementById('image_history_allow_anims').checked) {
        throw Error('Both playback switches must start enabled');
    }
    const images = [...history.querySelectorAll('[data-src$=".mp4"] > img.image-block-img-inner')].slice(0, 30);
    const files = new Map(imageHistoryBrowser.lastFiles.map(x => [x.data.name, x.data]));
    const clips = batchFiles.filter(name => name.endsWith('.mp4')).slice(0, 2);
    if (images.length !== 30 || clips.length !== 2) throw Error('Incomplete media grid');

    // Keep the two observed roots, the original History images and both native controls.
    document.body.append(historyRoot, batch);
    historyRoot.append(history);
    history.replaceChildren(...images);
    const style = document.createElement('style');
    style.textContent = `
        #image_history, #current_image_batch, #imagehistorybrowser-content {
            all: initial !important;
            display: block !important; position: fixed !important; top: 20px !important;
            left: 20px !important; width: 1100px !important; height: 500px !important;
            z-index: 2147483646 !important; background: black !important;
        }
        #image_history > :not(#imagehistorybrowser-content) { display: none !important; }
        #current_image_batch { top: 540px !important; height: 160px !important; }
        #imagehistorybrowser-content, #current_image_batch {
            display: grid !important; grid-template-columns: repeat(6, 176px) !important;
            grid-auto-rows: 96px !important;
        }
        #current_image_batch > .image-block, #current_image_batch video, #imagehistorybrowser-content > img {
            all: initial !important; display: block !important;
            width: 160px !important; height: 90px !important;
        }
    `;
    document.head.append(style);
    for (const [i, name] of clips.entries()) {
        const file = files.get(name);
        appendImage(batch, file.src, 'probe_' + i, name, file.metadata, 'batch');
    }
    const videos = [...batch.querySelectorAll('video')];
    const animated = n => n.src.includes('.mp4?preview=true') && !n.src.includes('noanim');
    const events = [];
    const state = () => ({
        hidden: document.hidden,
        sizes: videos.map(v => [v.videoWidth, v.videoHeight]),
        batch: videos.filter(v => v.hasAttribute('src')).length,
        holding: videos.filter(v => v.readyState > 0 || v.networkState === 2).length,
        playing: videos.filter(v => v.readyState >= 2 && !v.paused && v.currentTime > 0).length,
        history: images.filter(animated).length,
        posters: images.filter(n => n.src.includes('noanim=true')).length,
        ready: images.filter(n => n.complete && n.naturalWidth).length
    });
    document.addEventListener('visibilitychange', e => events.push({...state(), trusted: e.isTrusted}));
    window.grid = {
        state, events,
        saturated(limit) {
            const s = state();
            return !s.hidden && s.batch === 2 && s.playing === 2 && s.history === limit - 2 &&
                s.posters === 32 - limit && s.ready === 30;
        },
        select() {
            this.image = images.find(animated);
            this.url = this.image.currentSrc;
            const {x, y, width, height} = this.image.getBoundingClientRect();
            if (width < 80 || height < 45 || document.elementFromPoint(x + width / 2, y + height / 2) !== this.image) {
                throw Error('History image is obscured');
            }
            return {x, y, width, height};
        },
        sample(limit) {
            if (!this.saturated(limit) || !this.url || this.image.currentSrc !== this.url) {
                throw Error('Active grid or selected URL changed during sampling');
            }
            return videos.map(v => {
                const q = v.getVideoPlaybackQuality();
                return {seconds: v.currentTime, frames: q.totalVideoFrames - q.droppedVideoFrames};
            });
        }
    };
}
