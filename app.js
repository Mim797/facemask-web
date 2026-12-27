// إخفاء الوجوه فالفيديو — كلش فالمتصفح (MediaPipe BlazeFace + Canvas + MediaRecorder)

const $ = (id) => document.getElementById(id);

const VERSION = '0.10.21';
const CDN = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VERSION}`;
const CDN2 = `https://unpkg.com/@mediapipe/tasks-vision@${VERSION}`;
const MODEL_LOCAL = './blaze_face_short_range.tflite';
const MODEL_REMOTE = 'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite';

let detector = null;
let detectorLoading = null;
let mode = 'skin';          // 'skin' | 'blur'
let srcFile = null;
let running = false;
let stopped = false;
let stopHook = null;
let tracks = [];

const video = $('src');

// ---------------------------------------------------------------- UI helpers
function setStatus(t) { $('status').textContent = t; }
function setProgress(p) { $('fill').style.width = Math.round(p * 100) + '%'; }

let audioRoute = null;      // {video, actx, srcNode, dest, track}

function resetFile() {
  if (audioRoute) { try { audioRoute.actx.close(); } catch (e) {} audioRoute = null; }
  if (video.src) { try { URL.revokeObjectURL(video.src); } catch (e) {} }
  video.removeAttribute('src');
  srcFile = null;
  $('meta').hidden = true;
  $('start').disabled = true;
  $('pick').hidden = false;
  $('run').hidden = true;
  $('done').hidden = true;
  $('savedMsg').textContent = '';
  const r = $('result');
  if (r.src) { try { URL.revokeObjectURL(r.src); } catch (e) {} r.removeAttribute('src'); }
  $('save').removeAttribute('href');
  $('share').hidden = true;
  tracks = [];
}

function fmtTime(s) {
  if (!isFinite(s)) return '?';
  const m = Math.floor(s / 60), ss = Math.floor(s % 60);
  return m + ':' + String(ss).padStart(2, '0');
}

// ------------------------------------------------------------------ detector
async function getDetector() {
  if (detector) return detector;
  if (detectorLoading) return detectorLoading;
  detectorLoading = (async () => {
    let mod;
    try { mod = await import(`${CDN}/vision_bundle.mjs`); }
    catch (e) { mod = await import(`${CDN2}/vision_bundle.mjs`); }
    const fileset = await mod.FilesetResolver.forVisionTasks(`${CDN}/wasm`).catch(() => mod.FilesetResolver.forVisionTasks(`${CDN2}/wasm`));
    const attempts = [
      [MODEL_LOCAL, 'GPU'], [MODEL_REMOTE, 'GPU'],
      [MODEL_LOCAL, 'CPU'], [MODEL_REMOTE, 'CPU'],
    ];
    let lastErr = null;
    for (const [modelAssetPath, delegate] of attempts) {
      try {
        const d = await mod.FaceDetector.createFromOptions(fileset, {
          baseOptions: { modelAssetPath, delegate },
          runningMode: 'VIDEO',
          minDetectionConfidence: 0.45,
          minSuppressionThreshold: 0.3,
        });
        detector = d;
        return d;
      } catch (e) { lastErr = e; }
    }
    throw lastErr || new Error('model failed');
  })();
  try { return await detectorLoading; } finally { detectorLoading = null; }
}

function detsFromResult(res, vw, vh) {
  const out = [];
  const list = (res && res.detections) ? res.detections : [];
  for (const det of list) {
    const bb = det.boundingBox;
    if (!bb) continue;
    const w = bb.width / vw, h = bb.height / vh;
    if (!(w > 0.01 && h > 0.01)) continue;
    out.push({
      cx: (bb.originX / vw) + w / 2,
      cy: (bb.originY / vh) + h / 2 + 0.02 * h,
      rx: 0.62 * w,
      ry: 0.72 * h,
    });
  }
  return out;
}

function updateTracks(dets) {
  const matchedT = new Set(), matchedD = new Set();
  for (let di = 0; di < dets.length; di++) {
    const d = dets[di];
    let best = -1, bestD = 1e9;
    for (let ti = 0; ti < tracks.length; ti++) {
      if (matchedT.has(ti)) continue;
      const t = tracks[ti];
      const dx = Math.abs(d.cx - t.cx), dy = Math.abs(d.cy - t.cy);
      if (dx < 0.9 * Math.max(d.rx, t.rx) && dy < 0.9 * Math.max(d.ry, t.ry)) {
        const dist = dx + dy;
        if (dist < bestD) { bestD = dist; best = ti; }
      }
    }
    if (best >= 0) {
      matchedT.add(best); matchedD.add(di);
      const t = tracks[best];
      t.cx += (d.cx - t.cx) * 0.35;
      t.cy += (d.cy - t.cy) * 0.35;
      t.rx += (d.rx - t.rx) * 0.35;
      t.ry += (d.ry - t.ry) * 0.35;
      t.miss = 0;
    }
  }
  for (let ti = tracks.length - 1; ti >= 0; ti--) {
    if (!matchedT.has(ti)) { tracks[ti].miss++; if (tracks[ti].miss > 12) tracks.splice(ti, 1); }
  }
  for (let di = 0; di < dets.length; di++) {
    if (!matchedD.has(di)) tracks.push({ cx: dets[di].cx, cy: dets[di].cy, rx: dets[di].rx, ry: dets[di].ry, miss: 0 });
  }
}

// -------------------------------------------------------------------- drawing
const pool = {
  a: document.createElement('canvas'),
  b: document.createElement('canvas'),
  p: document.createElement('canvas'),
};
function ensure(cv, w, h) {
  if (cv.width !== w) cv.width = w;
  if (cv.height !== h) cv.height = h;
  return cv;
}

function drawCover(ctx, W, H, f, m) {
  const cx = f.cx * W, cy = f.cy * H, rx = f.rx * W, ry = f.ry * H;
  if (rx < 5 || ry < 5) return;
  const feather = Math.max(2, Math.min(rx, ry) * 0.14);
  const x0 = Math.max(0, Math.floor(cx - rx - feather));
  const y0 = Math.max(0, Math.floor(cy - ry - feather));
  const x1 = Math.min(W, Math.ceil(cx + rx + feather));
  const y1 = Math.min(H, Math.ceil(cy + ry + feather));
  const pw = x1 - x0, ph = y1 - y0;
  if (pw < 6 || ph < 6) return;

  const faceH = ry * 2;
  const sigma = (m === 'blur' ? 0.24 : 0.10) * faceH;     // هدف التمويه بالبكسل
  const k = Math.max(1.5, sigma / 2.2);                    // معامل التصغير
  const sw = Math.max(2, Math.round(pw / k)), sh = Math.max(2, Math.round(ph / k));
  const sw2 = Math.max(2, Math.round(sw / 2)), sh2 = Math.max(2, Math.round(sh / 2));

  const a = ensure(pool.a, sw, sh), actx = a.getContext('2d');
  actx.imageSmoothingEnabled = true; actx.imageSmoothingQuality = 'high';
  actx.clearRect(0, 0, sw, sh);
  actx.drawImage(ctx.canvas, x0, y0, pw, ph, 0, 0, sw, sh);

  const b = ensure(pool.b, sw2, sh2), bctx = b.getContext('2d');
  bctx.imageSmoothingEnabled = true; bctx.imageSmoothingQuality = 'high';
  bctx.clearRect(0, 0, sw2, sh2);
  bctx.drawImage(a, 0, 0, sw, sh, 0, 0, sw2, sh2);

  const p = ensure(pool.p, pw, ph), pctx = p.getContext('2d');
  pctx.imageSmoothingEnabled = true; pctx.imageSmoothingQuality = 'high';
  pctx.clearRect(0, 0, pw, ph);
  pctx.drawImage(b, 0, 0, sw2, sh2, 0, 0, pw, ph);

  // قناع بيضوي بحافة ناعمة (destination-in)
  pctx.save();
  pctx.globalCompositeOperation = 'destination-in';
  pctx.translate(cx - x0, cy - y0);
  pctx.scale(1, ry / rx);
  const r0 = Math.max(0, rx - feather), r1 = rx + feather;
  const g = pctx.createRadialGradient(0, 0, r0, 0, 0, r1);
  g.addColorStop(0, 'rgba(0,0,0,1)');
  g.addColorStop(1, 'rgba(0,0,0,0)');
  pctx.fillStyle = g;
  pctx.fillRect(-pw * 2, -ph * 2, pw * 4, ph * 4);
  pctx.restore();

  ctx.drawImage(p, x0, y0);
}

// --------------------------------------------------------------------- audio
async function ensureAudioTrack() {
  if (audioRoute && audioRoute.video === video) return audioRoute.track;
  if (audioRoute) { try { audioRoute.actx.close(); } catch (e) {} audioRoute = null; }
  try {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return null;
    const actx = new AC();
    try { await actx.resume(); } catch (e) {}
    const srcNode = actx.createMediaElementSource(video);
    const dest = actx.createMediaStreamDestination();
    srcNode.connect(dest);       // ما يتوصلش بالسبيكر → الصوت يمشي غير فالتسجيل
    const track = dest.stream.getAudioTracks()[0] || null;
    audioRoute = { video, actx, srcNode, dest, track };
    return track;
  } catch (e) {
    return null;
  }
}

// ------------------------------------------------------------------ recording
function pickMimes() {
  const MR = window.MediaRecorder;
  if (!MR) return { mp4: null, webm: '' };
  const mp4s = [
    'video/mp4;codecs=avc1.42E01E,mp4a.40.2',
    'video/mp4;codecs=avc1.4D401F,mp4a.40.2',
    'video/mp4',
  ];
  const webms = ['video/webm;codecs=vp9,opus', 'video/webm;codecs=vp8,opus', 'video/webm'];
  return {
    mp4: mp4s.find((t) => MR.isTypeSupported(t)) || null,
    webm: webms.find((t) => MR.isTypeSupported(t)) || '',
  };
}

function bitrateFor(W, H) {
  return Math.max(2000000, Math.min(12000000, Math.round(W * H * 6)));
}

async function recordPass(W, H, preferMp4) {
  tracks = [];
  stopped = false;
  const canvas = $('canvas'), ctx = canvas.getContext('2d', { alpha: false });
  canvas.width = W; canvas.height = H;

  const stream = canvas.captureStream(30);
  let hasAudio = false;
  const at = await ensureAudioTrack();
  if (at) { try { stream.addTrack(at); hasAudio = true; } catch (e) {} }
  if (!hasAudio) {
    try {
      const cs = video.captureStream || video.mozCaptureStream;
      if (cs) {
        const vs = cs.call(video);
        const ats = vs.getAudioTracks();
        ats.forEach((t) => stream.addTrack(t));
        if (ats.length) hasAudio = true;
      }
    } catch (e) {}
  }

  const M = pickMimes();
  const mime = preferMp4 ? (M.mp4 || '') : (M.webm || '');
  if (!mime) throw new Error('المتصفح ما يدعمش التسجيل (MediaRecorder)');
  let rec;
  try {
    rec = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: bitrateFor(W, H) });
  } catch (e) {
    rec = new MediaRecorder(stream);
  }
  const chunks = [];
  rec.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
  const stoppedP = new Promise((res) => { rec.onstop = () => res(); });

  video.pause();
  await new Promise((res) => {
    if (Math.abs(video.currentTime) < 0.02) { res(); return; }
    const h = () => { video.removeEventListener('seeked', h); res(); };
    video.addEventListener('seeked', h);
    try { video.currentTime = 0; } catch (e) { video.removeEventListener('seeked', h); res(); }
  });

  setStatus('جاري المعالجة… (' + (mime.indexOf('mp4') >= 0 ? 'MP4' : 'WebM') + ')');
  setProgress(0);
  rec.start(1000);
  try { await video.play(); }
  catch (e) {
    try { rec.stop(); } catch (e2) {}
    throw new Error('ما قدرش يبدا تشغيل الفيديو — عاود اضغط «خبّي الوجوه»');
  }

  await new Promise((resolve) => {
    let rafId = 0, lastTs = 0, finished = false;
    const finish = () => {
      if (finished) return;
      finished = true;
      cancelAnimationFrame(rafId);
      try { rec.stop(); } catch (e) {}
      stoppedP.then(() => resolve());
    };
    stopHook = finish;
    video.addEventListener('ended', finish, { once: true });
    const tick = () => {
      if (stopped) { finish(); return; }
      try { ctx.drawImage(video, 0, 0, W, H); } catch (e) {}
      try {
        const ts = Math.max(lastTs + 1, Math.round(performance.now()));
        lastTs = ts;
        const res = detector.detectForVideo(video, ts);
        updateTracks(detsFromResult(res, video.videoWidth, video.videoHeight));
      } catch (e) {}
      for (const t of tracks) if (t.miss <= 12) drawCover(ctx, W, H, t, mode);
      const dur = video.duration;
      if (dur && isFinite(dur)) setProgress(Math.min(1, video.currentTime / dur));
      if (video.ended) { finish(); return; }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
  });
  stopHook = null;
  try { video.pause(); } catch (e) {}
  const blob = new Blob(chunks, { type: mime.split(';')[0] });
  return { blob, mime, hasAudio };
}

// ------------------------------------------------------------------ main flow
async function startProcessing() {
  if (running || !srcFile) return;
  running = true; stopped = false;
  $('pick').hidden = true; $('done').hidden = true; $('run').hidden = false;
  setProgress(0);
  setStatus('جاري تحميل نموذج الوجوه (مرة وحدة)…');
  try {
    await getDetector();
  } catch (e) {
    running = false;
    $('run').hidden = true; $('pick').hidden = false;
    alert('ما قدرش يحمّل نموذج الوجوه. تأكد بلي عندك النت وعاود جرّب.\n' + (e && e.message ? e.message : e));
    return;
  }
  try {
    await new Promise((res) => {
      if (video.readyState >= 2) { res(); return; }
      video.addEventListener('loadeddata', res, { once: true });
    });
    const vw = video.videoWidth, vh = video.videoHeight;
    const sc = Math.min(1, 1080 / Math.max(vw, vh));
    const W = Math.max(2, Math.round(vw * sc / 2) * 2);
    const H = Math.max(2, Math.round(vh * sc / 2) * 2);

    const M = pickMimes();
    let res = null;
    if (M.mp4) {
      try { res = await recordPass(W, H, true); } catch (e) { res = null; }
      if (res && !(res.blob.size > 2000 && res.blob.type.indexOf('mp4') >= 0)) res = null;
      if (!res) setStatus('المتصفح ما سجّلش MP4، نعاود بـ WebM…');
    }
    if (!res) {
      if (!M.webm) throw new Error('المتصفح ما يدعمش تسجيل الفيديو');
      res = await recordPass(W, H, false);
      if (!(res.blob.size > 2000)) throw new Error('التسجيل خرج خاوي — عاود جرّب');
    }
    showResult(res, W, H);
  } catch (e) {
    $('run').hidden = true; $('pick').hidden = false;
    alert('وقع مشكل: ' + (e && e.message ? e.message : e));
  } finally {
    running = false;
  }
}

function showResult(res, W, H) {
  const blob = res.blob;
  const isMp4 = blob.type.indexOf('mp4') >= 0;
  const url = URL.createObjectURL(blob);
  const r = $('result');
  r.src = url;
  const a = $('save');
  a.href = url;
  const stamp = new Date().toISOString().replace(/[-:T]/g, '').slice(0, 14);
  a.download = 'بدون-وجوه-' + stamp + (isMp4 ? '.mp4' : '.webm');

  $('run').hidden = true; $('done').hidden = false;

  const msg = [];
  msg.push('<span class="ok">' + (isMp4 ? 'خرج MP4 (H.264 + صوت)' : 'خرج WebM (VP9/VP8 + صوت)') + '</span>');
  msg.push(' · ' + W + '×' + H + ' · ' + (blob.size / 1048576).toFixed(1) + ' ميغا');
  if (!res.hasAudio) msg.push(' · <span class="warn">بلا صوت</span>');
  if (!isMp4) msg.push('<br>المتصفح تاعك ما يسجّلش MP4 مباشرة — الـWebM يتقرا عادي فالغالري و تيليغرام، ولا حوّلو لـMP4 بأي تطبيق.');
  $('savedMsg').innerHTML = msg.join('');

  const share = $('share');
  try {
    const file = new File([blob], a.download, { type: blob.type || 'video/webm' });
    if (navigator.canShare && navigator.canShare({ files: [file] })) {
      share.hidden = false;
      share.onclick = () => navigator.share({ files: [file] }).catch(() => {});
    } else {
      share.hidden = true;
    }
  } catch (e) { share.hidden = true; }
}

// ---------------------------------------------------------------------- events
$('file').addEventListener('change', (ev) => {
  const f = ev.target.files && ev.target.files[0];
  if (!f) return;
  resetFile();
  srcFile = f;
  video.src = URL.createObjectURL(f);
  video.load();
  video.addEventListener('loadedmetadata', () => {
    const w = video.videoWidth, h = video.videoHeight;
    $('meta').hidden = false;
    $('meta').textContent = 'الفيديو: ' + fmtTime(video.duration) + ' · ' + w + '×' + h;
    $('start').disabled = false;
  }, { once: true });
  ev.target.value = '';
});

$('modeSeg').addEventListener('click', (ev) => {
  const b = ev.target.closest('button');
  if (!b) return;
  mode = b.dataset.m;
  for (const x of $('modeSeg').querySelectorAll('button')) x.classList.toggle('on', x === b);
});

$('start').addEventListener('click', startProcessing);

$('stop').addEventListener('click', () => {
  stopped = true;
  if (stopHook) stopHook();
});

$('again').addEventListener('click', () => { resetFile(); });
