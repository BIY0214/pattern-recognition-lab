let refDuration = 69.75,
  isCustomReference = false,
  customReferenceURL = null;
const $ = (id) => document.getElementById(id),
  triples = [
    [11, 13, 15],
    [12, 14, 16],
    [23, 25, 27],
    [24, 26, 28],
    [11, 23, 25],
    [12, 24, 26],
    [13, 11, 23],
    [14, 12, 24],
  ],
  bones = [
    [11, 12],
    [11, 13],
    [13, 15],
    [12, 14],
    [14, 16],
    [11, 23],
    [12, 24],
    [23, 24],
    [23, 25],
    [25, 27],
    [24, 26],
    [26, 28],
    [27, 31],
    [28, 32],
  ];
let pose,
  reference = [],
  stream = null,
  busy = false,
  running = false,
  records = [],
  startAt = 0,
  lastSample = -1,
  lastVideo = -1,
  requestId = 0,
  source = "",
  uploadURL = null,
  results = null,
  lastBin = -1;
function progress(value, text) {
  if (value === null) $("progress").removeAttribute("value");
  else $("progress").value = value;
  $("progressText").textContent = text;
}
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const state = (s) => ($("state").textContent = s);
async function api(url, body) {
  if (body && (url.includes("/jobs") || url.includes("/compare"))) {
    body.reference_duration = refDuration;
    if (isCustomReference)
      body.reference_frames = reference.map((r) => ({
        time: r.time,
        angles: r.angles,
      }));
  }
  const r = await fetch(
    url,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  const d = await r.json();
  if (!r.ok) throw Error(d.error || r.statusText);
  return d;
}
async function ensurePose() {
  if (pose) return;
  state("正在加载本地姿态模型…");
  const m = await import("/web/vendor/vision_bundle.mjs?v=bafa1");
  const fs = await m.FilesetResolver.forVisionTasks("/web/vendor/wasm");
  pose = await m.PoseLandmarker.createFromOptions(fs, {
    baseOptions: {
      modelAssetPath: "/web/vendor/pose_landmarker_full.task",
      delegate: "CPU",
    },
    runningMode: "VIDEO",
    numPoses: 1,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
}
function landmarks(video) {
  const r = pose.detectForVideo(video, performance.now());
  if (!r.worldLandmarks.length) return null;
  return {
    world: r.worldLandmarks[0].map((p, i) => {
      const q = r.landmarks[0][i];
      return [
        p.x,
        p.y,
        p.z,
        q.x >= 0 && q.x <= 1 && q.y >= 0 && q.y <= 1
          ? Math.min(p.visibility ?? 1, q.visibility ?? 1)
          : 0,
      ];
    }),
    image: r.landmarks[0].map((p) => [p.x, p.y, p.z, p.visibility ?? 1]),
  };
}
function angles(p) {
  return triples.map(([a, b, c]) => {
    if ([a, b, c].some((i) => p[i][3] < 0.35)) return null;
    const u = p[a].slice(0, 3).map((v, i) => v - p[b][i]),
      v = p[c].slice(0, 3).map((x, i) => x - p[b][i]);
    const den = Math.hypot(...u) * Math.hypot(...v);
    return den < 1e-8
      ? null
      : (Math.acos(
          Math.max(-1, Math.min(1, u.reduce((s, x, i) => s + x * v[i], 0) / den)),
        ) *
          180) /
          Math.PI;
  });
}
function draw(id, points, v) {
  const canvas = $(id),
    r = canvas.getBoundingClientRect(),
    d = devicePixelRatio || 1;
  canvas.width = r.width * d;
  canvas.height = r.height * d;
  const c = canvas.getContext("2d");
  c.scale(d, d);
  if (!points || !v.videoWidth) return;
  const scale = Math.min(r.width / v.videoWidth, r.height / v.videoHeight),
    w = v.videoWidth * scale,
    h = v.videoHeight * scale,
    x = (r.width - w) / 2,
    y = (r.height - h) / 2;
  c.strokeStyle = "#5af1bf";
  c.lineWidth = 2;
  for (const [a, b] of bones) {
    if (points[a][3] < 0.35 || points[b][3] < 0.35) continue;
    c.beginPath();
    c.moveTo(x + points[a][0] * w, y + points[a][1] * h);
    c.lineTo(x + points[b][0] * w, y + points[b][1] * h);
    c.stroke();
  }
}
async function seek(v, t) {
  if (Math.abs(v.currentTime - t) < 0.002 && v.readyState >= 2) return;
  await new Promise((ok, bad) => {
    const timer = setTimeout(() => bad(Error("视频寻帧超时")), 10000);
    v.addEventListener(
      "seeked",
      () => {
        clearTimeout(timer);
        ok();
      },
      { once: true },
    );
    v.currentTime = t;
  });
}
function enable() {
  const available = reference.length > 0 && source !== "" && !busy && !running;
  $("start").disabled = !available;
  $("analyze").disabled = busy || running;
  $("camera").disabled = busy || running;
  $("selftest").disabled = busy || running || !reference.length;
  $("upload").disabled = busy || running;
}
async function analyze() {
  if (running || busy) return;
  busy = true;
  enable();
  try {
    await ensurePose();
    const v = $("ref");
    v.pause();
    await seek(v, 0.05);
    const frames = [];
    for (
      let t = Math.min(0.05, refDuration / 2);
      t < refDuration;
      t += 1 / Math.min(6, 1200 / refDuration)
    ) {
      await seek(v, t);
      const p = landmarks(v);
      if (p)
        frames.push({
          time: t,
          world: p.world.map((a) => a.map((v) => +v.toFixed(6))),
          image: p.image.map((a) => a.map((v) => +v.toFixed(6))),
        });
      progress(
        t / refDuration,
        `参考提取 ${Math.floor((t / refDuration) * 100)}% · ${t.toFixed(1)} / ${refDuration.toFixed(1)}秒`,
      );
      state(
        `提取参考 ${t.toFixed(1)} / ${refDuration.toFixed(1)}秒，已检测 ${frames.length} 帧`,
      );
      if (p) draw("refPose", p.image, v);
      await wait(0);
    }
    const d = isCustomReference
      ? {
          frames: frames
            .map((f) => ({ time: f.time, angles: angles(f.world), image: f.image }))
            .filter((f) => f.angles.some(Number.isFinite)),
          sampled: frames.length,
        }
      : await api("/api/follow/reference", { frames });
    if (!d.frames.length) throw Error("未识别到可比较的动作部位，请换一段参考视频");
    reference = d.frames;
    state(
      `参考已建立：${reference.length} / ${d.sampled} 个检测帧通过关节可见性筛选。`,
    );
    await seek(v, 0);
    progress(1, "参考分析完成 · 100%");
  } catch (e) {
    state("参考分析失败：" + e.message);
  } finally {
    busy = false;
    enable();
  }
}
function close() {
  requestId++;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  $("user").srcObject = null;
  if (source === "camera") source = "";
  enable();
}
async function camera() {
  if (busy || running) return;
  close();
  const token = requestId;
  try {
    await ensurePose();
    const pending = navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    pending
      .then((s) => {
        if (token !== requestId) s.getTracks().forEach((t) => t.stop());
      })
      .catch(() => {});
    const s = await Promise.race([
      pending,
      new Promise((_, bad) => setTimeout(() => bad(Error("等待授权超时")), 20000)),
    ]);
    if (token !== requestId) {
      s.getTracks().forEach((t) => t.stop());
      return;
    }
    stream = s;
    const v = $("user");
    v.removeAttribute("src");
    v.srcObject = s;
    await v.play();
    source = "camera";
    state("摄像头已打开：让要比较的动作部位入镜即可。");
    enable();
  } catch (e) {
    close();
    state("摄像头未启动：" + e.message);
  }
}
function match(a, t) {
  let best = null;
  for (const r of reference) {
    if (Math.abs(r.time - t) > 4) continue;
    const ids = a
      .map((v, i) => (Number.isFinite(v) && Number.isFinite(r.angles[i]) ? i : -1))
      .filter((i) => i >= 0);
    if (!ids.length) continue;
    const error =
      ids.reduce((s, i) => s + Math.abs(a[i] - r.angles[i]), 0) / ids.length;
    const objective = error + 0.5 * Math.abs(r.time - t);
    if (!best || objective < best.objective) best = { objective, error, time: r.time };
  }
  return best;
}
async function start() {
  if (!reference.length || !source || busy || running) return;
  busy = true;
  enable();
  try {
    await ensurePose();
    $("ref").pause();
    await seek($("ref"), 0);
    if (source === "video") {
      $("user").pause();
      await seek($("user"), 0);
    }
    for (let n = 3; n > 0; n--) {
      state(`准备 ${n}：示范左手对应你的左手`);
      await wait(1000);
    }
    records = [];
    results = null;
    lastSample = -1;
    lastVideo = -1;
    lastBin = -1;
    $("score").textContent = "—";
    $("lag").textContent = "—";
    $("count").textContent = "0";
    $("details").textContent = "正在记录，结束后分析已练部分";
    $("review").replaceChildren();
    $("history")
      .getContext("2d")
      .clearRect(0, 0, $("history").width, $("history").height);
    startAt = performance.now();
    beginRecording();
    $("ref").muted = false;
    await $("ref").play();
    if (source === "video") await $("user").play();
    running = true;
    $("ref").controls = false;
    $("user").controls = false;
    $("stop").disabled = false;
    state("正在跟练，随时点击“结束并分析”查看已练部分。");
  } catch (e) {
    state(e.message);
  } finally {
    busy = false;
    enable();
  }
}
async function finish() {
  if (!running) return;
  const elapsed = $("ref").currentTime;
  running = false;
  $("ref").controls = true;
  $("user").controls = true;
  $("ref").pause();
  if (source === "video") $("user").pause();
  $("stop").disabled = true;
  busy = true;
  enable();
  try {
    await endRecording();
    if (!reference.length) throw Error("参考动作未准备好，请先分析参考视频");
    if (!records.length)
      throw Error("还没有识别到你的动作。请确认本人画面出现骨架后，再开始跟练。");
    state("正在进行时序对齐…");
    progress(0, "提交动作记录…");
    const job = await api("/api/follow/jobs", {
      frames: records.map((r) => ({ time: r.time, angles: r.angles })),
      elapsed,
    });
    while (true) {
      const d = await api("/api/follow/jobs/" + job.id);
      if (d.status === "error") throw Error(d.error);
      progress(
        d.total ? d.done / d.total : 0,
        `动作对齐 ${d.done} / ${d.total} 帧 · ${d.total ? Math.floor((d.done / d.total) * 100) : 0}%`,
      );
      if (d.status === "done") {
        results = d.result;
        break;
      }
      await wait(180);
    }
    render(results);
    progress(1, "分析完成 · 100%");
    state("分析完成。可点击下方片段，对照本次动作与示范。");
  } catch (e) {
    progress(0, "分析未完成");
    state("未能评分：" + e.message);
  } finally {
    busy = false;
    enable();
  }
}
function render(d, self = false) {
  $("details").textContent =
    `${d.complete ? "完整跟练" : "已观测片段"}角度匹配分 ${d.score.toFixed(1)} / 100；平均角度差 ${d.mean_angle_error.toFixed(1)}°；有效采样覆盖 ${(d.coverage * 100).toFixed(1)}%；对齐时间偏移中位数 ${d.median_lag.toFixed(2)}秒。${d.coverage < 0.7 ? "本次跟踪覆盖不足，请结合丢失情况阅读分数。" : ""} 可见关节平均差：` +
    d.joints
      .map(
        (x) =>
          `${x.name} ${x.error === null ? "未入镜 / 未跟踪" : x.error.toFixed(1) + "°"}`,
      )
      .join("，");
  const c = $("history"),
    r = { width: c.parentElement.parentElement.getBoundingClientRect().width - 32 };
  c.width = r.width * devicePixelRatio;
  c.height = 160 * devicePixelRatio;
  const ctx = c.getContext("2d");
  ctx.scale(devicePixelRatio, devicePixelRatio);
  ctx.strokeStyle = "#dce2eb";
  for (let s = 0; s <= 100; s += 25) {
    const y = 145 - s * 1.3;
    ctx.beginPath();
    ctx.moveTo(35, y);
    ctx.lineTo(r.width, y);
    ctx.stroke();
    ctx.fillText(s, 4, y);
  }
  ctx.strokeStyle = "#245bcc";
  ctx.beginPath();
  d.timeline.forEach((p, i) => {
    const x = 35 + (p.time / refDuration) * (r.width - 40),
      y = 145 - p.score * 1.3;
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
  $("review").replaceChildren();
  buildReview(d, self);
}
async function selftest() {
  try {
    const job = await api("/api/follow/jobs", {
      frames: reference.map((r) => ({ time: r.time, angles: r.angles })),
      elapsed: refDuration,
    });
    let d;
    while (true) {
      const task = await api("/api/follow/jobs/" + job.id);
      progress(
        task.total ? task.done / task.total : 0,
        `自检对齐 ${task.done} / ${task.total} 帧`,
      );
      if (task.status === "error") throw Error(task.error);
      if (task.status === "done") {
        d = task.result;
        break;
      }
      await wait(180);
    }
    progress(1, "自检完成 · 100%");
    render(d, true);
    state(
      `参考与自身匹配自检：${d.score.toFixed(2)}分。此结果仅验证计算一致性，不是人体跟练效果。`,
    );
  } catch (e) {
    state(e.message);
  }
}
function frame(now) {
  const rv = $("ref"),
    uv = $("user");
  if (reference.length && rv.readyState >= 2) {
    const r = reference.reduce((a, b) =>
      Math.abs(b.time - rv.currentTime) < Math.abs(a.time - rv.currentTime) ? b : a,
    );
    draw("refPose", r.image, rv);
  }
  if (
    pose &&
    !busy &&
    uv.readyState >= 2 &&
    uv.currentTime !== lastVideo &&
    now - lastSample > 1000 / Math.min(6, 1200 / refDuration)
  ) {
    lastSample = now;
    lastVideo = uv.currentTime;
    try {
      const p = landmarks(uv);
      draw("userPose", p?.image, uv);
      const a = p ? angles(p.world) : null;
      if (running) {
        const t = rv.currentTime;
        progress(
          t / refDuration,
          `跟练进度 ${t.toFixed(1)} / ${refDuration.toFixed(1)}秒 · 已记录 ${records.length} 帧动作画面`,
        );
        const bin = Math.floor(t * Math.min(6, 1200 / refDuration));
        if (a && a.some(Number.isFinite) && bin > lastBin) {
          lastBin = bin;
          records.push({
            time: t,
            angles: a,
            image: p.image,
            videoTime:
              source === "camera"
                ? Math.max(0, (now - recorderStart) / 1000)
                : uv.currentTime,
          });
          const m = match(a, t);
          if (m) {
            $("score").textContent =
              Math.max(0, 100 * (1 - m.error / 60)).toFixed(0) + " / 100";
            $("lag").textContent = (t - m.time).toFixed(2) + " 秒";
          }
          $("count").textContent = records.length;
        } else if (!a || !a.some(Number.isFinite)) {
          $("score").textContent = "跟踪不足";
          $("lag").textContent = "—";
        }
      }
    } catch (e) {
      state("姿态处理：" + e.message);
    }
  }
  if (
    running &&
    (rv.ended ||
      rv.currentTime >= refDuration - 0.05 ||
      (source === "video" && uv.ended))
  )
    finish();
  requestAnimationFrame(frame);
}
$("analyze").onclick = analyze;
$("camera").onclick = camera;
$("start").onclick = start;
$("stop").onclick = finish;
$("selftest").onclick = selftest;
$("close").onclick = () => {
  if (running) finish();
  close();
  state("摄像头已关闭");
};
$("upload").onchange = async () => {
  if (running || busy) return;
  const f = $("upload").files[0];
  if (!f) return;
  close();
  if (uploadURL) URL.revokeObjectURL(uploadURL);
  uploadURL = URL.createObjectURL(f);
  $("user").src = uploadURL;
  source = "video";
  state("已选择本人视频。开始后与示范从各自开头同步播放。");
  enable();
};
window.addEventListener("pagehide", close);
api("/api/follow/reference")
  .then((d) => {
    if (isCustomReference) return;
    reference = d.frames;
    state(
      reference.length
        ? `参考可用：${reference.length}帧。打开摄像头或选择本人视频后开始。`
        : "首次使用先点击“分析参考视频”。",
    );
    enable();
  })
  .catch((e) => state(e.message));
requestAnimationFrame(frame);

for (const [button, stage] of [
  ["mirrorRef", "refStage"],
  ["mirrorUser", "userStage"],
]) {
  $(button).onclick = () => {
    const on = $(stage).classList.toggle("mirrored");
    $(button).textContent = "镜像：" + (on ? "开" : "关");
    $(button).setAttribute("aria-pressed", String(on));
  };
}

let recorder = null,
  recordChunks = [],
  recordURL = null,
  recorderStart = 0,
  replayData = null,
  replaySegment = null,
  replayActive = false,
  replayJoint = -1;
const jointNames = ["左肘", "右肘", "左膝", "右膝", "左髋", "右髋", "左肩", "右肩"];
function beginRecording() {
  replayActive = false;
  $("replayBox").hidden = true;
  replayData = null;
  if (recordURL) {
    URL.revokeObjectURL(recordURL);
    recordURL = null;
  }
  recordChunks = [];
  recorder = null;
  if (source !== "camera" || !stream) return;
  if (!window.MediaRecorder) {
    state("当前浏览器不支持录像，仍可分析动作；可用Chrome或Edge进行对照回看。");
    return;
  }
  const options = ["video/webm;codecs=vp8", "video/webm", "video/mp4"].find((t) =>
    MediaRecorder.isTypeSupported(t),
  );
  try {
    recorder = new MediaRecorder(stream, options ? { mimeType: options } : {});
    recorderStart = performance.now();
    recorder.ondataavailable = (e) => {
      if (e.data.size) recordChunks.push(e.data);
    };
    recorder.start(250);
  } catch (e) {
    recorder = null;
    state("本次无法录制画面：" + e.message);
  }
}
async function endRecording() {
  if (!recorder || recorder.state === "inactive") return;
  const current = recorder;
  await new Promise((ok, bad) => {
    const timer = setTimeout(() => bad(Error("录像保存超时，请重试")), 10000);
    current.onstop = () => {
      clearTimeout(timer);
      if (recordChunks.length)
        recordURL = URL.createObjectURL(
          new Blob(recordChunks, { type: current.mimeType }),
        );
      ok();
    };
    current.onerror = (e) => {
      clearTimeout(timer);
      bad(Error(e.error?.message || "录像失败"));
    };
    current.stop();
  });
  recorder = null;
}
function buildReview(d, self) {
  $("review").replaceChildren();
  $("replayBox").hidden = true;
  replayActive = false;
  if (self) {
    $("details").textContent = "参考与自身匹配自检，不是本人跟练记录。";
    return;
  }
  const observed = d.joints
    .filter((x) => x.error !== null)
    .sort((a, b) => b.error - a.error);
  $("details").textContent =
    `本次已练部分匹配分 ${d.score.toFixed(0)} / 100。` +
    (observed.length
      ? `相对差异较大的是${observed
          .slice(0, 2)
          .map((x) => x.name + "（平均" + x.error.toFixed(0) + "°）")
          .join("、")}。`
      : "") +
    (d.coverage < 0.7 ? "部分时段未跟踪到动作，只比较已识别的画面。" : "") +
    " 点击下面片段对照查看。";
  replayData = d;
  const groups = new Map();
  for (const row of d.timeline) {
    const k = Math.floor(row.time / 5);
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(row);
  }
  const worst = [...groups]
    .map(([k, rows]) => ({
      k,
      rows,
      score: rows.reduce((a, r) => a + r.score, 0) / rows.length,
    }))
    .sort((a, b) => a.score - b.score)
    .slice(0, 3)
    .sort((a, b) => a.k - b.k);
  const available = source === "camera" ? recordURL : uploadURL;
  if (available) {
    $("replayRef").pause();
    $("replayUser").pause();
    $("replayRef").src = $("ref").src;
    $("replayUser").src = available;
  }
  for (const seg of worst) {
    const sums = Array(8).fill(0),
      counts = Array(8).fill(0),
      signed = Array(8).fill(0);
    for (const row of seg.rows)
      for (let i = 0; i < 8; i++) {
        const v = row.joint_errors?.[i];
        if (Number.isFinite(v)) {
          sums[i] += v;
          signed[i] += row.joint_differences[i];
          counts[i]++;
        }
      }
    let joint = -1;
    for (let i = 0; i < 8; i++)
      if (counts[i] && (joint < 0 || sums[i] / counts[i] > sums[joint] / counts[joint]))
        joint = i;
    seg.joint = joint;
    seg.description =
      joint >= 0
        ? `${jointNames[joint]}夹角比示范${signed[joint] >= 0 ? "大" : "小"}约${Math.round(sums[joint] / counts[joint])}°`
        : "查看动作对照";
    const button = document.createElement("button");
    button.textContent = `${seg.k * 5}–${Math.min((seg.k + 1) * 5, d.duration).toFixed(0)}秒 · ${seg.description}`;
    button.onclick = () => openReplay(seg, available);
    $("review").append(button);
  }
  if (worst.length && available) openReplay(worst[0], available);
  else if (!available) {
    const p = document.createElement("p");
    p.textContent =
      "本次没有可回放录像。使用摄像头跟练或选择本人视频后，可在这里并排查看。";
    $("review").append(p);
  }
}
function nearest(rows, t, key = "time") {
  return rows.reduce((a, b) => (Math.abs(b[key] - t) < Math.abs(a[key] - t) ? b : a));
}
async function openReplay(seg, available) {
  const first = seg.rows[0];
  $("ref").pause();
  $("ref").currentTime = first.reference_time;
  if (!available) return;
  replayActive = false;
  $("replayRef").pause();
  $("replayUser").pause();
  replaySegment = seg;
  replayJoint = seg.joint;
  $("replayBox").hidden = false;
  for (const [video, stage] of [
    ["replayRef", "refStage"],
    ["replayUser", "userStage"],
  ])
    $(video).parentElement.classList.toggle(
      "mirrored",
      $(stage).classList.contains("mirrored"),
    );
  const r = nearest(records, first.time);
  $("replayNote").textContent =
    seg.description + "。红色标记对应关节；可播放或半速对照。";
  $("replayRef").currentTime = first.reference_time;
  $("replayUser").currentTime = r.videoTime;
}
function replayHighlight(canvas, video, points, joint) {
  draw(canvas, points, video);
  if (joint < 0 || !points) return;
  const i = triples[joint][1],
    p = points[i];
  if (!p || p[3] < 0.35) return;
  const c = $(canvas),
    r = c.getBoundingClientRect(),
    ctx = c.getContext("2d"),
    scale = Math.min(r.width / video.videoWidth, r.height / video.videoHeight);
  ctx.strokeStyle = "#ff6259";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.arc(
    (r.width - video.videoWidth * scale) / 2 + p[0] * video.videoWidth * scale,
    (r.height - video.videoHeight * scale) / 2 + p[1] * video.videoHeight * scale,
    9,
    0,
    Math.PI * 2,
  );
  ctx.stroke();
}
function replayFrame() {
  if (replayData && !$("replayBox").hidden && records.length) {
    const u = $("replayUser"),
      v = $("replayRef");
    const record = nearest(records, u.currentTime, "videoTime"),
      row = nearest(replayData.timeline, record.time),
      ref = nearest(reference, row.reference_time);
    if (replayActive) {
      if (record.time > replaySegment.rows.at(-1).time + 0.2 || u.ended) {
        u.pause();
        v.pause();
        replayActive = false;
      } else if (Math.abs(v.currentTime - row.reference_time) > 0.15)
        v.currentTime = row.reference_time;
    }
    replayHighlight("replayUserPose", u, record.image, replayJoint);
    replayHighlight("replayRefPose", v, ref.image, replayJoint);
  }
  requestAnimationFrame(replayFrame);
}
$("replayPlay").onclick = async () => {
  if (!replaySegment) return;
  try {
    const r = nearest(records, replaySegment.rows[0].time);
    $("replayUser").currentTime = r.videoTime;
    $("replayRef").currentTime = replaySegment.rows[0].reference_time;
    const speed = Number($("replaySpeed").value);
    $("replayUser").playbackRate = speed;
    $("replayRef").playbackRate = speed;
    await $("replayUser").play();
    await $("replayRef").play();
    replayActive = true;
  } catch (e) {
    state("回放未启动：" + e.message);
  }
};
$("replayPause").onclick = () => {
  replayActive = false;
  $("replayUser").pause();
  $("replayRef").pause();
};
$("replaySpeed").onchange = () => {
  for (const v of [$("replayUser"), $("replayRef")])
    v.playbackRate = Number($("replaySpeed").value);
};
window.addEventListener("pagehide", () => {
  if (recorder && recorder.state !== "inactive") recorder.stop();
  if (recordURL) URL.revokeObjectURL(recordURL);
});
requestAnimationFrame(replayFrame);

const embedded = window.parent !== window;
if (embedded) {
  document.body.classList.add("embedded");
  document.querySelector(".top").hidden = true;
  window.parent.postMessage({ type: "follow-ready" }, location.origin);
}
window.addEventListener("message", async (e) => {
  if (
    e.origin !== location.origin ||
    e.source !== window.parent ||
    e.data?.type !== "reference-file"
  )
    return;
  try {
    close();
    reference = [];
    isCustomReference = true;
    enable();
    if (customReferenceURL) URL.revokeObjectURL(customReferenceURL);
    customReferenceURL = URL.createObjectURL(e.data.file);
    const v = $("ref");
    v.pause();
    await new Promise((ok, bad) => {
      v.onloadedmetadata = ok;
      v.onerror = () => bad(Error("浏览器无法播放此视频，请选择MP4或WebM"));
      v.src = customReferenceURL;
      v.load();
    });
    refDuration = v.duration;
    if (!Number.isFinite(refDuration) || refDuration <= 0)
      throw Error("无法读取视频时长");
    document.title = e.data.file.name;
    state("正在准备参考：" + e.data.file.name);
    await analyze();
  } catch (error) {
    state(error.message);
  }
});

if (embedded)
  new ResizeObserver(() =>
    window.parent.postMessage(
      {
        type: "follow-height",
        height: Math.ceil(document.body.getBoundingClientRect().height),
      },
      location.origin,
    ),
  ).observe(document.body);
