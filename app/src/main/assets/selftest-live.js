/* Self-test, Live screen (see SelfTest.java and .github/workflows/emulator.yml).
   Checks the Live models on the test photo, then watches real camera frames. */
(async () => {
  const T = window.FITest, A = T.A;
  const log = (k, v) => console.log('SELFTEST ' + k + ' ' + (v === undefined ? '' : typeof v === 'string' ? v : JSON.stringify(v)));
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  let frames = 0, boxes = 0, lastStats = null, errors = [];
  const orig = { onFrame: Live.onFrame, onError: Live.onError, onState: Live.onState };
  Live.onFrame = (d, fps, conv, run, post) => {
    orig.onFrame.call(Live, d, fps, conv, run, post);
    frames++; boxes += d.length;
    lastStats = { fps, conv, run, post, dets: d.map((x) => x.l + ' ' + x.s) };
  };
  Live.onError = (m) => { orig.onError.call(Live, m); errors.push(m); log('onError', m); };
  let lastState = '';
  Live.onState = (s) => {
    orig.onState.call(Live, s);
    const k = JSON.stringify({ ready: s.ready, camera: s.camera, error: s.error, live: s.live && s.live.state });
    if (k !== lastState) { lastState = k; log('state', k); }
  };
  try {
    log('BEGIN', 'live');
    const photo = JSON.parse(A.selfTestPhoto('cat, remote') || '{}');
    log('PHOTO', photo);
    T.setPrompts('person, cat, dog, chair, tv, couch, table, cup, plant');
    for (let s = 5; s <= 60; s += 5) {
      await sleep(5000);
      log('frames', { after: s, frames, boxes, lastStats });
    }
    log(frames > 0 ? 'ok' : 'FAIL', 'camera frames analysed: ' + frames + ', errors: ' + errors.length);
  } catch (e) {
    log('FAIL', String(e && e.stack || e));
  }
  log('END', 'live');
})();
