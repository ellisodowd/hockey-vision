// Local mode for the labeler: everything happens in this browser, no server.
//
// The labeler page (index.html) talks to a server through api(); local.html loads this file first,
// and window.HV_LOCAL answers those calls from IndexedDB instead. A labeler picks a game video from
// their own computer; frames are sampled from it here, pre-labeled with the detector in model.onnx
// (onnxruntime-web, WebGPU when available), and labeled with the usual UI. "Download labels" saves a
// JSON file to send back, which `hv-label import` turns into frames of the real project.
//
// The video never leaves the computer. Labels and frame images stay in this browser until the
// labeler clears them.
"use strict";
(() => {
const CLASSES = ["player", "goalie", "referee"];
const TEAMS = ["home", "away", "none"];
const VISIBILITY = ["full", "partial", "guess"];
const SOURCES = ["yolo", "ai", "human"];
const MODEL_URL = "model.onnx";
const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.webgpu.min.js";
const IMGSZ = 1280, CONF = 0.25, NMS_IOU = 0.7, MIN_CHANGE = 0.3;
const FORMAT = "hv-label-local/1";

// ------------------------------------------------------------------ storage (IndexedDB)
let dbp = null;
function db(){
  if(!dbp) dbp = new Promise((res, rej) => {
    const r = indexedDB.open("hv-label", 1);
    r.onupgradeneeded = () => { r.result.createObjectStore("kv"); r.result.createObjectStore("img"); };
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
  return dbp;
}
async function idb(store, mode, fn){
  const d = await db();
  return new Promise((res, rej) => {
    const tx = d.transaction(store, mode), st = tx.objectStore(store);
    const r = fn(st);
    tx.oncomplete = () => res(r && "result" in r ? r.result : undefined);
    tx.onerror = () => rej(tx.error);
  });
}
const kvGet = k => idb("kv", "readonly", s => s.get(k));
const kvPut = (k, v) => idb("kv", "readwrite", s => s.put(v, k));
const imgGet = id => idb("img", "readonly", s => s.get(id));
const imgPut = (id, blob) => idb("img", "readwrite", s => s.put(blob, id));

let proj = null;   // {version, classes, videos: {game: info}, frames: [...]}
let rev = 0;
async function loadProj(){
  if(!proj) proj = (await kvGet("project")) || {version: 1, classes: CLASSES, videos: {}, frames: []};
  return proj;
}
async function saveProj(){ rev += 1; await kvPut("project", proj); }

// ------------------------------------------------------------------ same rules as project.py
class LabelError extends Error {}
function cleanBox(b, w, h){
  if(!Array.isArray(b.xyxy) || b.xyxy.length !== 4) throw new LabelError("box needs xyxy");
  let [x1, y1, x2, y2] = b.xyxy.map(Number);
  [x1, x2] = [Math.max(0, Math.min(w, x1)), Math.max(0, Math.min(w, x2))].sort((a, c) => a - c);
  [y1, y2] = [Math.max(0, Math.min(h, y1)), Math.max(0, Math.min(h, y2))].sort((a, c) => a - c);
  if(x2 - x1 < 1 || y2 - y1 < 1) throw new LabelError("box is empty after clipping to the image");
  if(!CLASSES.includes(b.cls)) throw new LabelError(`bad class ${b.cls}`);
  if(b.team != null && !TEAMS.includes(b.team)) throw new LabelError(`bad team ${b.team}`);
  let n = b.number;
  if(n != null && n !== "unknown"){
    n = parseInt(n, 10);
    if(!(n >= 0 && n <= 99)) throw new LabelError("number must be 0-99");
  }
  const r1 = v => Math.round(v * 10) / 10;
  const out = {id: 0, cls: b.cls, xyxy: [r1(x1), r1(y1), r1(x2), r1(y2)], team: b.team ?? null, number: n ?? null,
               visibility: VISIBILITY.includes(b.visibility) ? b.visibility : null,
               source: SOURCES.includes(b.source) ? b.source : "human"};
  if(b.ai && typeof b.ai === "object") out.ai = b.ai;
  if(b.score != null) out.score = b.score;
  return out;
}
function progress(){
  const by_game = {}, by_labeler = {};
  for(const f of proj.frames){
    const g = by_game[f.video] ||= {done: 0, total: 0, removed: 0};
    if(f.status === "removed"){ g.removed++; continue; }
    g.total++;
    if(f.status === "done"){ g.done++; if(f.done_by) by_labeler[f.done_by] = (by_labeler[f.done_by] || 0) + 1; }
  }
  const sum = k => Object.values(by_game).reduce((a, g) => a + g[k], 0);
  return {done: sum("done"), total: sum("total"), removed: sum("removed"), by_game, by_labeler};
}
function updateFrame(id, boxes, status, labeler){
  const fr = proj.frames.find(f => f.id === id);
  if(!fr) throw new LabelError(`no frame ${id}`);
  if(!["todo", "done", "removed"].includes(status)) throw new LabelError(`bad status ${status}`);
  const v = proj.videos[fr.video];
  const cleaned = boxes.map(b => cleanBox(b, v.width, v.height));
  cleaned.forEach((b, i) => b.id = i + 1);
  if(status === "done"){
    const bad = cleaned.map((b, i) => b.team == null ? `box ${i + 1} (${b.cls}) is missing a team` : null).filter(Boolean);
    if(bad.length) throw new LabelError("can't mark done: " + bad.join("; "));
    cleaned.forEach(b => { if(b.number == null) b.number = "unknown"; });
  }
  if(labeler){
    fr.labeled_by = labeler;
    if(status === "done" && fr.status !== "done") fr.done_by = labeler;
  }
  fr.boxes = cleaned; fr.status = status;
  return fr;
}

// ------------------------------------------------------------------ api() replacement
async function api(method, url, body){
  await loadProj();
  const fail = e => { throw new Error(e.message || String(e)); };
  if(method === "GET" && url === "/api/project"){
    return {classes: proj.classes, teams: TEAMS, visibility: VISIBILITY, videos: proj.videos, frames: proj.frames,
            progress: progress(), project_dir: "this browser", busy: false,
            ai: {boxes: 0, cls: null, team: null, number: null}, rev, prelabel_model: MODEL_URL};
  }
  if(method === "GET" && url === "/api/rev") return {rev};
  const m = url.match(/^\/api\/frames\/(.+)$/);
  if(method === "PUT" && m){
    try{
      const name = (body.labeler || "").trim().slice(0, 80) || null;
      const fr = updateFrame(decodeURIComponent(m[1]), body.boxes || [], body.status || "todo", name);
      await saveProj();
      return {frame: fr, progress: progress(), rev};
    }catch(e){ fail(e); }
  }
  throw new Error(`not available in local mode: ${method} ${url}`);
}

// ------------------------------------------------------------------ images and video
let lastImgUrl = null;
async function imgUrl(id){
  const blob = await imgGet(id);
  if(lastImgUrl) URL.revokeObjectURL(lastImgUrl);
  lastImgUrl = blob ? URL.createObjectURL(blob) : "";
  return lastImgUrl;
}
const videoFiles = {};   // game -> object URL of the File picked this session (files can't be stored)
function videoUrl(game){ return videoFiles[game] || null; }
function askVideo(game){
  const v = proj.videos[game];
  openModal(`<h2>Choose the video again</h2>
    <p>To play clips, pick <b>${esc(v ? v.file_name : game)}</b> again. The browser forgets the file when the page reloads.</p>
    <input type="file" id="reVid" accept="video/*,.mp4,.mov,.mkv">`);
  $("#reVid").onchange = e => {
    const f = e.target.files[0]; if(!f) return;
    if(v && f.size !== v.file_size) msg(`That file is a different size from the one this game was made from. Clips may not match.`, "err");
    videoFiles[game] = URL.createObjectURL(f);
    closeModal(); playClip();
  };
}

// ------------------------------------------------------------------ frame sampling
function suggestGame(fileName){
  const stem = fileName.replace(/\.[^.]+$/, "");
  const m = stem.match(/livebarn.*?_(\d{8})_(\d{6})/i);
  if(m){
    const [d, t] = [m[1], m[2]];
    const utc = new Date(Date.UTC(+d.slice(0, 4), +d.slice(4, 6) - 1, +d.slice(6, 8), +t.slice(0, 2), +t.slice(2, 4), +t.slice(4, 6)));
    const parts = new Intl.DateTimeFormat("en-CA", {timeZone: "America/Los_Angeles", year: "numeric", month: "2-digit", day: "2-digit"}).format(utc);
    return "livebarn_" + parts.replace(/-/g, "_");
  }
  return (stem.replace(/[^A-Za-z0-9_\-]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 40)) || "game";
}
const parseTime = s => {
  const p = String(s).trim().split(":").map(Number);
  if(p.some(isNaN)) throw new LabelError(`bad time ${s}`);
  return p.reduce((a, v) => a * 60 + v, 0);
};
function seekFrame(video, t){
  // Resolve with the presentation time of the frame actually shown after seeking (exact when the
  // browser supports requestVideoFrameCallback), so the import can find the same frame by index.
  return new Promise((res, rej) => {
    let done = false;
    const finish = mt => { if(!done){ done = true; clearTimeout(to); res(mt); } };
    const to = setTimeout(() => finish(video.currentTime), 8000);
    video.onerror = () => rej(new Error("the browser can't decode this video (try Chrome)"));
    if(video.requestVideoFrameCallback){
      video.requestVideoFrameCallback((now, meta) => finish(meta.mediaTime));
      video.addEventListener("seeked", () => setTimeout(() => finish(video.currentTime), 1500), {once: true});
    } else video.addEventListener("seeked", () => finish(video.currentTime), {once: true});
    video.currentTime = t;
  });
}
function grayThumb(src, w, h){
  const c = new OffscreenCanvas(w, h), x = c.getContext("2d", {willReadFrequently: true});
  x.imageSmoothingQuality = "high";
  x.drawImage(src, 0, 0, w, h);
  const d = x.getImageData(0, 0, w, h).data, g = new Uint8Array(w * h);
  for(let i = 0; i < g.length; i++) g[i] = Math.round(0.299 * d[4*i] + 0.587 * d[4*i+1] + 0.114 * d[4*i+2]);
  return g;
}
function changedPct(a, b, delta = 25){
  let n = 0;
  for(let i = 0; i < a.length; i++) n += Math.abs(a[i] - b[i]) > delta;
  return 100 * n / a.length;
}
const b64 = u8 => { let s = ""; for(let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000)); return btoa(s); };

// ------------------------------------------------------------------ detector (onnxruntime-web)
let session = null, ortLoad = null;
function loadScript(src){
  return new Promise((res, rej) => { const s = document.createElement("script"); s.src = src; s.onload = res; s.onerror = () => rej(new Error("couldn't load " + src)); document.head.appendChild(s); });
}
async function getSession(status){
  if(session) return session;
  if(!ortLoad) ortLoad = loadScript(ORT_URL);
  await ortLoad;
  ort.env.wasm.wasmPaths = ORT_URL.replace(/[^/]+$/, "");
  status("Downloading the detector (≈40 MB, once)…");
  const buf = await fetchModel();
  for(const ep of (navigator.gpu ? ["webgpu", "wasm"] : ["wasm"])){
    try{ session = await ort.InferenceSession.create(buf, {executionProviders: [ep]}); session.ep = ep; break; }
    catch(e){ console.warn("onnxruntime", ep, e); }
  }
  if(!session) throw new Error("couldn't start the detector in this browser");
  return session;
}
// The model ships as parts listed in model.json (static hosts cap file size); fall back to model.onnx.
async function fetchModel(){
  const get = async u => { const r = await fetch(u); if(!r.ok) throw new Error(`couldn't download ${u} (${r.status})`); return r; };
  let man = null;
  try{ const r = await fetch("model.json"); if(r.ok) man = await r.json(); }catch(e){}
  if(!man) return (await get(MODEL_URL)).arrayBuffer();
  const bufs = await Promise.all(man.parts.map(async p => new Uint8Array(await (await get(p)).arrayBuffer())));
  const out = new Uint8Array(man.bytes);
  let o = 0; for(const b of bufs){ out.set(b, o); o += b.length; }
  if(o !== man.bytes) throw new Error("the detector download is incomplete; reload the page");
  return out.buffer;
}
// Letterbox to IMGSZ×IMGSZ (gray 114, centered, like Ultralytics), run, decode [1, 4+nc, N], NMS per class.
async function detect(canvas){
  const W = canvas.width, H = canvas.height, r = Math.min(IMGSZ / W, IMGSZ / H);
  const nw = Math.round(W * r), nh = Math.round(H * r), px = (IMGSZ - nw) / 2, py = (IMGSZ - nh) / 2;
  const c = new OffscreenCanvas(IMGSZ, IMGSZ), x = c.getContext("2d", {willReadFrequently: true});
  x.fillStyle = "rgb(114,114,114)"; x.fillRect(0, 0, IMGSZ, IMGSZ);
  x.drawImage(canvas, Math.round(px - 0.1), Math.round(py - 0.1), nw, nh);
  const d = x.getImageData(0, 0, IMGSZ, IMGSZ).data, A = IMGSZ * IMGSZ, inp = new Float32Array(3 * A);
  for(let i = 0; i < A; i++){ inp[i] = d[4*i] / 255; inp[A + i] = d[4*i+1] / 255; inp[2*A + i] = d[4*i+2] / 255; }
  const out = (await session.run({[session.inputNames[0]]: new ort.Tensor("float32", inp, [1, 3, IMGSZ, IMGSZ])}))[session.outputNames[0]];
  const [, ch, N] = out.dims, o = out.data, nc = ch - 4, cand = [];
  for(let j = 0; j < N; j++){
    let best = 0, bc = 0;
    for(let k = 0; k < nc; k++){ const s = o[(4 + k) * N + j]; if(s > best){ best = s; bc = k; } }
    if(best < CONF) continue;
    const cx = o[j], cy = o[N + j], w = o[2*N + j], h = o[3*N + j];
    cand.push({s: best, c: bc, b: [(cx - w/2 - px) / r, (cy - h/2 - py) / r, (cx + w/2 - px) / r, (cy + h/2 - py) / r]});
  }
  cand.sort((a, b) => b.s - a.s);
  const iou = (a, b) => {
    const iw = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), ih = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const i = iw * ih; return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i);
  };
  const keep = [];
  for(const q of cand) if(!keep.some(k => k.c === q.c && iou(k.b, q.b) > NMS_IOU)) keep.push(q);
  return keep.map(k => ({cls: CLASSES[k.c] || "player", xyxy: k.b, score: Math.round(k.s * 1000) / 1000}));
}

// ------------------------------------------------------------------ Add game dialog
let picked = null;
function openGames(){
  openModal(`<h2>Add a game</h2>
    <p class="muted">Choose a game video from your computer. It stays on your computer: frames are taken from it here, in the browser.</p>
    <input type="file" id="lvFile" accept="video/*,.mp4,.mov,.mkv">
    <div id="addForm"></div>`);
  $("#lvFile").onchange = e => { const f = e.target.files[0]; if(f) probe(f); };
}
function probe(file){
  const v = document.createElement("video");
  v.preload = "metadata"; v.muted = true; v.src = URL.createObjectURL(file);
  v.onerror = () => { $("#addForm").innerHTML = `<p style="color:var(--bad)">This browser can't open that video. Try Chrome.</p>`; };
  v.onloadedmetadata = () => {
    picked = {file, url: v.src, duration: v.duration, width: v.videoWidth, height: v.videoHeight};
    const have = Object.entries(proj.videos).find(([, i]) => i.file_name === file.name && i.file_size === file.size);
    const game = have ? have[0] : suggestGame(file.name);
    $("#addForm").innerHTML = `<h4>${esc(file.name)}</h4>
      <div class="form">
        <label>Game name</label><input type="text" id="gName" value="${esc(game)}" ${have ? "disabled" : ""}>
        <span class="hint">Letters, digits, _ and - only. Use the name you were given, if any.</span>
        <label>Frames</label><input type="number" id="gN" value="200" min="1" max="2000">
        <span class="hint">Re-adding the same video only adds new frames.</span>
        <label>From</label><input type="text" id="gStart" value="0:00:00">
        <label>To</label><input type="text" id="gEnd" value="${hms(v.duration)}">
        <span class="hint">Skip warmups and intermissions if you can. The video is ${hms(v.duration)} long, ${v.videoWidth}×${v.videoHeight}.</span>
        <label>Pre-label</label><span><input type="checkbox" id="gPre" checked> with the hockey detector (recommended: you fix boxes instead of drawing them)</span>
      </div>
      <div class="row" style="margin-top:14px"><button class="primary" id="gGo">Add game</button><span id="gMsg" class="muted"></span></div>
      <div class="bar" id="gBar" style="display:none"><div></div></div>`;
    $("#gGo").onclick = addGame;
  };
}
async function addGame(){
  const status = (t, err) => { $("#gMsg").textContent = t; $("#gMsg").style.color = err ? "var(--bad)" : ""; };
  const game = $("#gName").value.trim(), n = Math.max(1, +$("#gN").value | 0), pre = $("#gPre").checked;
  let t0, t1;
  try{
    if(!/^[A-Za-z0-9_\-]+$/.test(game)) throw new LabelError("Game name may only contain letters, digits, _ and -.");
    t0 = parseTime($("#gStart").value); t1 = Math.min(picked.duration, parseTime($("#gEnd").value));
    if(t1 <= t0) throw new LabelError("End time must be after start time.");
    const other = proj.videos[game];
    if(other && (other.file_name !== picked.file.name || other.file_size !== picked.file.size))
      throw new LabelError(`"${game}" is already used for a different video (${other.file_name}).`);
  }catch(e){ return status(e.message, true); }
  $("#gGo").disabled = true; $("#gBar").style.display = "";
  try{
    if(pre) await getSession(status);
    const v = document.createElement("video");
    v.muted = true; v.preload = "auto"; v.src = picked.url;
    await new Promise((res, rej) => { v.onloadeddata = res; v.onerror = () => rej(new Error("can't decode this video")); });
    const W = v.videoWidth, H = v.videoHeight;
    const cv2 = document.createElement("canvas"); cv2.width = W; cv2.height = H;
    const cx = cv2.getContext("2d");
    const have = new Set(proj.frames.map(f => f.id));
    proj.videos[game] = {file_name: picked.file.name, file_size: picked.file.size, width: W, height: H,
                         duration_s: Math.round(picked.duration * 10) / 10};
    videoFiles[game] = picked.url;
    let prev = null, added = 0, dup = 0, existing = 0;
    for(let k = 0; k < n; k++){
      const t = t0 + (n > 1 ? k * (t1 - t0 - 0.05) / (n - 1) : 0);
      const mt = await seekFrame(v, t);
      cx.drawImage(v, 0, 0, W, H);
      const th = grayThumb(cv2, 256, 128);
      if(prev && changedPct(th, prev) < MIN_CHANGE){ dup++; }
      else{
        prev = th;
        const id = `${game}_t${String(Math.round(mt * 1000)).padStart(8, "0")}`;
        if(have.has(id)) existing++;
        else{
          const blob = await new Promise(r => cv2.toBlob(r, "image/jpeg", 0.92));
          await imgPut(id, blob);
          const boxes = pre ? (await detect(cv2)).map((b, i) => ({id: i + 1, cls: b.cls,
              xyxy: b.xyxy.map(q => Math.round(Math.max(0, q) * 10) / 10), team: null, number: null,
              visibility: null, source: "yolo", score: b.score})) : [];
          proj.frames.push({id, video: game, frame: k, t: Math.round(mt * 1000) / 1000, media_time: mt,
                            status: "todo", boxes, thumb: b64(grayThumb(cv2, 128, 64))});
          have.add(id); added++;
        }
      }
      $("#gBar").firstElementChild.style.width = Math.round(100 * (k + 1) / n) + "%";
      status(`Frame ${k + 1}/${n}: ${added} added${dup ? `, ${dup} near-duplicates skipped` : ""}${pre ? ` (detector on ${session.ep})` : ""}`);
      if(added && added % 10 === 0) await saveProj();
    }
    proj.frames.sort((a, b) => a.video < b.video ? -1 : a.video > b.video ? 1 : a.t - b.t);
    await saveProj();
    await reloadProject();
    $("#gMsg").innerHTML = `${esc(game)}: added ${added} frames` + (dup ? `, ${dup} near-duplicates skipped` : "") +
      (existing ? `, ${existing} already here` : "") + ` <button id="gStartLabel" class="primary">Start labeling</button>`;
    $("#gStartLabel").onclick = () => { closeModal(); maybeHelp(); };
  }catch(e){ console.error(e); status(e.message, true); }
  $("#gGo").disabled = false;
}

// ------------------------------------------------------------------ Download labels dialog
function openExport(){
  const p = progress(), name = labelerName();
  const rows = Object.entries(p.by_game).map(([g, c]) => `<tr><td><b>${esc(g)}</b></td><td>${c.done} / ${c.total} done</td><td>${c.removed} removed</td></tr>`).join("");
  openModal(`<h2>Send your labels</h2>
    <p class="muted">Downloads one small file with your labels (not the video or images). Send it to Ellis. You can keep labeling and send a new file later: the newest file replaces the older one.</p>
    <table class="splits"><tr><th>Game</th><th>Progress</th><th></th></tr>${rows || "<tr><td colspan=3>No games yet.</td></tr>"}</table>
    <p>Labeler: <b>${esc(name || "(no name set: click 👤 at the top)")}</b></p>
    <div class="row" style="margin-top:12px"><button class="primary" id="dlGo" ${rows ? "" : "disabled"}>Download labels</button></div>
    <details style="margin-top:18px"><summary class="muted">Start over</summary>
      <p class="muted">Deletes every game, frame and label stored in this browser. Download your labels first.</p>
      <button id="wipe">Delete everything in this browser</button></details>`);
  $("#dlGo").onclick = () => {
    const out = {format: FORMAT, exported_at: new Date().toISOString(), labeler: name || null,
                 videos: proj.videos, frames: proj.frames};
    const games = Object.keys(proj.videos).join("+");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(out)], {type: "application/json"}));
    a.download = `labels_${games}_${(name || "anon").replace(/[^A-Za-z0-9_-]+/g, "_")}_${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
  };
  $("#wipe").onclick = async () => {
    if(!confirm("Delete all games and labels in this browser? This can't be undone.")) return;
    await idb("img", "readwrite", s => s.clear());
    proj = {version: 1, classes: CLASSES, videos: {}, frames: []};
    await saveProj(); location.reload();
  };
}

window.HV_LOCAL = {api, imgUrl, videoUrl, askVideo, openGames, openExport};
})();
