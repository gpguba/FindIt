/* Self-test, main screen (see SelfTest.java and .github/workflows/emulator.yml).
   Drives the real UI code: downloads Florence-2 through the app, searches the test
   photo the way the Find button does, then downloads the Live models and opens Live. */
(async () => {
  const log = (k, v) => console.log('SELFTEST ' + k + ' ' + (v === undefined ? '' : typeof v === 'string' ? v : JSON.stringify(v)));
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const st = () => JSON.parse(A.state());
  async function waitFor(what, f, ms) {
    const t0 = Date.now();
    let last = '';
    while (Date.now() - t0 < ms) {
      let v;
      try { v = f(); } catch (e) { v = 'ERR ' + e; }
      if (v === true) { log('ok', what + ' after ' + Math.round((Date.now() - t0) / 1000) + ' s'); return true; }
      if (typeof v === 'string' && v !== last) { log('wait', what + ': ' + v); last = v; }
      await sleep(2000);
    }
    log('FAIL', 'timed out: ' + what);
    return false;
  }
  function bundleWait(id) {
    return () => {
      const b = st().bundles[id];
      if (b.state === 'ready') return true;
      if (b.state === 'failed') throw new Error(id + ' download failed: ' + b.reason);
      return b.state + ' ' + Math.round((b.done || 0) / 1e6) + '/' + Math.round((b.total || 0) / 1e6) + ' MB ' + (b.reason || '');
    };
  }
  let outcome = null;
  const orig = { onResult: FIUI.onResult, onError: FIUI.onError };
  FIUI.onResult = (r) => { orig.onResult(r); outcome = { ok: true, r }; };
  FIUI.onError = (m) => { orig.onError(m); log('onError', m); outcome = { ok: false, m }; };

  async function search(mode, text) {
    cfg.mode = mode;
    $('q').value = text;
    outcome = null;
    const t0 = Date.now();
    startFind();
    if (!(await waitFor('search ' + mode + ' "' + text + '"', () => outcome !== null || ('running ' + stage), 900000))) return;
    if (!outcome.ok) { log('FAIL', 'search ' + mode + ': ' + outcome.m); return; }
    const r = outcome.r;
    log('RESULT', {
      mode, text, wallMs: Date.now() - t0, ms: r.ms, engine: r.engine, raw: r.rawText,
      stats: r.stats && r.stats.ms, gen: r.stats && r.stats.genTokens,
      dets: (r.detections || []).map((d) => ({ l: d.label, b: (d.box || d.b || []).map((x) => Math.round(x * 1000) / 1000) })),
      shown: dets.length,
    });
  }

  try {
    log('BEGIN', { ua: navigator.userAgent, state: st() });
    A.setEngine('florence');
    if (st().bundles.florence.state !== 'ready') A.bundle('florence', 'start', true);
    if (!(await waitFor('Florence-2 download', bundleWait('florence'), 1500000))) throw new Error('no Florence-2');
    if (!(await waitFor('photo', () => st().hasPhoto && !!photo || 'no photo yet', 60000))) throw new Error('no photo');
    render();
    log('engineReady', engineReady());
    await search('objects', 'cat, remote');
    await search('one', 'the cat on the right');
    await search('alltext', '');

    if (st().bundles.live.state !== 'ready') A.bundle('live', 'start', true);
    if (!(await waitFor('Live download', bundleWait('live'), 900000))) throw new Error('no Live models');
    log('openLive');
    A.openLive();
  } catch (e) {
    log('FAIL', String(e && e.stack || e));
    log('END', 'main');
  }
})();
