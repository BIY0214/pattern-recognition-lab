const $ = (id) => document.getElementById(id);
const bones = [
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
  [27, 29],
  [29, 31],
  [28, 30],
  [30, 32],
  [0, 7],
  [0, 8],
];
let db,
  example = null,
  currentRaw = null,
  currentAngles = null,
  reference = null,
  source = "annotated",
  pose = null,
  stream = null;
let recording = false,
  recorded = [],
  captureStart = 0,
  lastFrame = -1,
  lastPoseAt = 0,
  lastStored = -1,
  previous = null,
  latest = null,
  uploadUrl = null;
let matrixFilter = null,
  replay = null,
  replayStart = 0,
  loopStarted = false;
let referenceExample = null,
  errorReference = null,
  liveWorld = null,
  replayPaused = false,
  replayPausedAt = 0;
let referenceToken = 0,
  errorReplayToken = 0;
const referenceCache = new Map();
const percent = (v) => (100 * v).toFixed(2) + "%";
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
function message(text) {
  $("notice").textContent = text;
  $("notice").style.display = "block";
  setTimeout(() => ($("notice").style.display = "none"), 6500);
}
async function api(url, options) {
  const r = await fetch(url, options);
  const data = await r.json();
  if (!r.ok) throw Error(data.error || "请求失败");
  return data;
}
function showPage(id) {
  document
    .querySelectorAll(".page")
    .forEach((e) => e.classList.toggle("active", e.id === id));
  $("playback").onclick = togglePlayback;
  document
    .querySelectorAll("nav button")
    .forEach((e) => e.classList.toggle("active", e.dataset.page === id));
  $("breadcrumb").textContent = document.querySelector(
    `nav [data-page="${id}"]`,
  ).textContent;
  if (id === "mistakes") loadErrors().catch((e) => message(e.message));
  if (id === "capture") drawTrace();
  window.scrollTo(0, 0);
}
function selectModels() {
  const key = db.selected[$("exercise").value];
  $("modelA").value = key;
  $("modelB").value = key === "mlp" ? "lda" : "mlp";
}
function renderExamples() {
  const ex = Number($("exercise").value);
  $("examples").innerHTML = db.examples
    .filter((r) => r.exercise === ex)
    .map(
      (r) =>
        `<button class="example ${example && example.group === r.group ? "selected" : ""}" data-group="${r.group}"><span>${r.truth === 0 ? "符合标注要求" : "存在执行偏差"}</span><small>${r.truth ? db.error_dictionary[r.error] || r.error : ""}</small></button>`,
    )
    .join("");
  document
    .querySelectorAll("[data-group]")
    .forEach(
      (b) =>
        (b.onclick = () =>
          loadExample(Number(b.dataset.group)).catch((e) => message(e.message))),
    );
}
let captureToken = 0,
  cameraToken = 0;
function resetRecord() {
  captureToken++;
  recording = false;
  recorded = [];
  $("record").disabled = false;
  $("finish").disabled = true;
  $("camera").disabled = false;
  $("exercise").disabled = false;
  $("recordState").textContent = "可以播放示例或开始录制";
}
function stopCamera() {
  cameraToken++;
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  $("video").srcObject = null;
  liveWorld = null;
  liveImage = null;
  drawPose(null);
  $("stopCamera").hidden = true;
  resetRecord();
}
async function loadExample(group) {
  stopCamera();
  const incoming = await api("/api/example/" + group);
  if ($("exercise").value !== String(incoming.exercise)) return;
  example = incoming;
  source = "annotated";
  currentRaw = example.world;
  currentAngles = example.features;
  reference = null;
  $("exercise").value = String(example.exercise);
  $("sourceTag").textContent = "真实标注视频";
  $("video").src = "/web/media/" + example.file;
  $("video").muted = true;
  $("video").loop = true;
  $("video").controls = true;
  lastFrame = -1;
  $("videoState").textContent = "真实标注片段 · 可播放";
  $("poseState").textContent = "骨架已就绪";
  $("sampleMeta").textContent = "示例视频";
  $("annotation").textContent =
    "原标注：" + (db.error_dictionary[example.error] || example.error);
  $("results").innerHTML = "";
  $("resultContext").textContent = "已载入完整动作，点击识别比较模型。";
  renderExamples();
  drawTrace();
  ensureLoop();
  await loadReference(example.exercise);
  $("video")
    .play()
    .catch(() => {});
  $("referenceVideo")
    .play()
    .catch(() => {});
}
// Run synchronous MediaPipe inference off the rendering thread.
let poseLoading = null, poseBusy = false, liveImage = null;
let poseInterval = 16, poseCompletedAt = 0;
function poseWorkerMain() {
  let detector;
  self.onmessage = async ({data}) => {
    if (data.type === "init") {
      try {
        const {FilesetResolver, PoseLandmarker} = await import(data.origin + "/web/vendor/vision_bundle.mjs");
        const vision = await FilesetResolver.forVisionTasks(data.origin + "/web/vendor/wasm");
        const options = {
          baseOptions: {modelAssetPath: data.origin + "/web/vendor/pose_landmarker_full.task", delegate: "GPU"},
          runningMode: "VIDEO", numPoses: 1,
          minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minTrackingConfidence: 0.5,
        };
        let backend = "GPU";
        try {detector = await PoseLandmarker.createFromOptions(vision, options);}
        catch (gpuError) {
          backend = "CPU";
          options.baseOptions.delegate = "CPU";
          detector = await PoseLandmarker.createFromOptions(vision, options);
        }
        self.postMessage({type: "backend", backend});
        self.postMessage({type: "ready"});
      } catch (error) { self.postMessage({type: "error", message: error.message}); }
      return;
    }
    const started = performance.now();
    try {
      const result = detector.detectForVideo(data.bitmap, data.timestamp);
      const image = result.landmarks[0]?.map(p => [p.x,p.y,p.z,p.visibility ?? 1]) ?? null;
      const world = result.worldLandmarks[0]?.map((p,i) => {
        const q = result.landmarks[0][i];
        return [p.x,p.y,p.z,q.x >= 0 && q.x <= 1 && q.y >= 0 && q.y <= 1 ? Math.min(p.visibility ?? 1,q.visibility ?? 1) : 0];
      }) ?? null;
      self.postMessage({type: "result", image, world, token: data.token, source: data.source, ms: performance.now()-started});
    } catch (error) {self.postMessage({type: "frameError", message: error.message});}
    finally {data.bitmap.close();}
  };
}
async function ensurePose() {
  if (pose) return;
  if (poseLoading) return poseLoading;
  $("poseState").textContent = "正在加载本地姿态模型…";
  poseLoading = new Promise((resolve,reject) => {
    const url = URL.createObjectURL(new Blob(["(" + poseWorkerMain.toString() + ")()"],{type:"text/javascript"}));
    const worker = new Worker(url);
    URL.revokeObjectURL(url);
    const fail = (message) => {worker.terminate();pose=null;poseLoading=null;poseBusy=false;reject(Error(message));};
    worker.onerror = e => {$("poseState").textContent = "姿态模型运行失败：" + e.message;fail(e.message);};
    worker.onmessage = ({data}) => {
      if (data.type === "backend") {$("poseState").dataset.backend=data.backend;return;}
      if (data.type === "ready") {pose=worker;$("poseState").textContent="姿态模型已就绪 · 后台处理";resolve();return;}
      if (data.type === "error") {fail(data.message);return;}
      poseBusy=false;
      if (data.type === "frameError") {$("poseState").textContent="姿态处理失败："+data.message;return;}
      if (data.token !== cameraToken || data.source !== source) return;
      liveWorld=data.world;liveImage=data.image;poseCompletedAt=performance.now();
      poseInterval=16;
      $("poseState").dataset.inferenceMs=data.ms.toFixed(1);
      $("poseState").textContent=data.world ? "已识别到人体 · 正在跟踪可见部位" : "暂未检测到人体，请让头部、双肩和要比较的关节进入画面";
      if(recording && data.world) {
        recorded.push(data.world);lastStored=poseCompletedAt;
        const seconds=(poseCompletedAt-captureStart)/1000;
        $("recordState").textContent=`录制 ${seconds.toFixed(1)} 秒 · ${recorded.length} 帧`;
        $("videoState").textContent="正在录制一次动作";
        if(seconds>=20) finishCapture();
      }
    };
    worker.postMessage({type:"init",origin:location.origin});
  });
  return poseLoading;
}
async function requestPose(video, now) {
  if(poseBusy || !pose || now-lastPoseAt<poseInterval) return;
  poseBusy=true;lastPoseAt=now;
  const token=cameraToken, activeSource=source;
  try {
    const width=Math.min(640,video.videoWidth);
    const bitmap=await createImageBitmap(video,{resizeWidth:width,resizeHeight:Math.max(1,Math.round(video.videoHeight*width/video.videoWidth))});
    if(token!==cameraToken || activeSource!==source) {bitmap.close();poseBusy=false;return;}
    pose.postMessage({type:"frame",bitmap,timestamp:performance.now(),token,source:activeSource},[bitmap]);
  } catch(error) {poseBusy=false;$("poseState").textContent="画面处理失败："+error.message;}
}
async function openCamera() {
  try {
    resetRecord();
    await ensurePose();
    stopCamera();
    const requestToken = cameraToken;
    const pending = navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
      audio: false,
    });
    const timer = new Promise((_, reject) =>
      setTimeout(
        () => reject(Error("摄像头授权等待超时，请用Chrome或Edge打开并允许摄像头")),
        15000,
      ),
    );
    $("poseState").textContent = "等待浏览器摄像头授权…";
    pending
      .then((opened) => {
        if (requestToken !== cameraToken) opened.getTracks().forEach((t) => t.stop());
      })
      .catch(() => {});
    const opened = await Promise.race([pending, timer]);
    if (requestToken !== cameraToken) {
      opened.getTracks().forEach((t) => t.stop());
      return;
    }
    stream = opened;
    const v = $("video");
    v.removeAttribute("src");
    v.srcObject = stream;
    v.muted = true;
    v.controls = false;
    v.loop = false;
    await v.play();
    example = null;
    source = "camera";
    currentRaw = null;
    currentAngles = null;
    lastFrame = -1;
    $("sourceTag").textContent = "本机摄像头";
    $("stopCamera").hidden = false;
    $("videoState").textContent = "让要比较的动作部位进入画面";
    $("sampleMeta").textContent = "本机摄像头 · 尚未录制";
    $("annotation").textContent =
      "从自然起始姿态完成一次动作后回到起始姿态，再结束录制。";
    $("resultContext").textContent = "实时显示姿态；完成一次动作后进行质量分类。";
    $("results").innerHTML = "";
    renderExamples();
    ensureLoop();
  } catch (e) {
    stopCamera();
    message("摄像头未启动：" + e.message);
    $("poseState").textContent = "请检查浏览器摄像头权限";
  }
}
function fitCanvas(canvas) {
  const r = canvas.getBoundingClientRect(),
    dpr = window.devicePixelRatio || 1;
  if (
    canvas.width !== Math.round(r.width * dpr) ||
    canvas.height !== Math.round(r.height * dpr)
  ) {
    canvas.width = Math.round(r.width * dpr);
    canvas.height = Math.round(r.height * dpr);
  }
  const c = canvas.getContext("2d");
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [c, r.width, r.height];
}
function drawPose(points) {
  const [c, w, h] = fitCanvas($("overlay"));
  c.clearRect(0, 0, w, h);
  if (!points) return;
  const v = $("video"),
    scale = Math.min(w / v.videoWidth, h / v.videoHeight),
    dw = v.videoWidth * scale,
    dh = v.videoHeight * scale,
    ox = (w - dw) / 2,
    oy = (h - dh) / 2;
  const at = (i) => [ox + points[i][0] * dw, oy + points[i][1] * dh];
  c.lineWidth = 2.4;
  c.strokeStyle = "#45e1c1";
  for (const [a, b] of bones) {
    if ((points[a][3] ?? 1) < 0.15 || (points[b][3] ?? 1) < 0.15) continue;
    c.beginPath();
    c.moveTo(...at(a));
    c.lineTo(...at(b));
    c.stroke();
  }
  c.fillStyle = "#fff";
  for (let i = 11; i < 33; i++) {
    if ((points[i][3] ?? 1) < 0.15) continue;
    c.beginPath();
    c.arc(...at(i), 3, 0, Math.PI * 2);
    c.fill();
  }
}
function ensureLoop() {
  if (!loopStarted) {
    loopStarted = true;
    requestAnimationFrame(frame);
  }
}
function frame(now) {
  const v = $("video");
  if (v.readyState >= 2 && v.currentTime !== lastFrame) {
    lastFrame = v.currentTime;
    let world = null,
      image = null;
    if (source === "annotated" && example) {
      const ix = Math.min(
        example.frames - 1,
        Math.max(0, Math.floor(v.currentTime * example.fps)),
      );
      world = example.world[ix];
      image = example.image[ix];
    } else {
      requestPose(v, now);
      world = liveWorld;
      image = liveImage;
    }
    if (source === "annotated") liveWorld = world;
    drawPose(image);
  }

  drawReferenceVideo();
  drawWorkSkeleton(now);
  drawReplay(now);
  requestAnimationFrame(frame);
}
async function startCapture() {
  if (source === "annotated") {
    message("标注片段请使用识别完整样本；也可重提取姿态检验完整流程");
    return;
  }
  if (source === "annotated") {
    await $("video")
      .play()
      .catch(() => {});
  } else if (!$("video").srcObject && !$("video").src) {
    message("请先打开摄像头或选择视频");
    return;
  }
  if (source !== "annotated") await ensurePose();
  resetRecord();
  $("record").disabled = true;
  $("camera").disabled = true;
  $("exercise").disabled = true;
  const token = ++captureToken;
  for (let t = 3; t > 0; t--) {
    $("videoState").textContent = `准备动作 · ${t}`;
    await sleep(1000);
    if (token !== captureToken) return;
  }
  recorded = [];
  recording = true;
  captureStart = performance.now();
  lastStored = -1;
  $("referenceVideo").currentTime = 0;
  $("referenceVideo")
    .play()
    .catch(() => {});
  if (source === "video") {
    $("video").currentTime = 0;
    $("video")
      .play()
      .catch(() => {});
  }
  $("finish").disabled = false;
  $("recordState").textContent = "录制中，请完成一次动作再结束";
}
async function finishCapture() {
  if (!recording) return;
  recording = false;
  const raw = recorded.slice();
  $("referenceVideo").pause();
  resetRecord();
  $("videoState").textContent = "录制结束";
  if (!raw.length) {
    message("还没识别到动作，请让要比较的部位进入画面后再试");
    return;
  }
  currentRaw = raw;
  example = null;
  $("sourceTag").textContent = source === "camera" ? "摄像头动作记录" : "视频动作记录";
  $("sampleMeta").textContent = `录制 ${raw.length} 帧 · 无人工质量标签`;
  await classify({ world: raw });
}
function scoreBars(scores) {
  const max = Math.max(...scores),
    values = scores.map((x) => Math.exp(x - max)),
    sum = values.reduce((a, b) => a + b, 0);
  return values.map((x) => x / sum);
}
async function classify(body) {
  const button = $("predict");
  button.disabled = true;
  try {
    const ex = Number($("exercise").value),
      keys = [$("modelA").value, $("modelB").value];
    if (keys[0] === keys[1]) throw Error("请选择两个不同的模型");
    const r = await api("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ exercise: ex, models: keys, ...body }),
    });
    if (r.mode === "partial") {
      latest = null;
      currentAngles = r.features;
      reference = r.reference;
      document.querySelector(".result-title h2").textContent = "可见部位对照";
      $("resultContext").textContent = "仅比较画面中可见的关节，未入镜部位不参与。";
      const seen = r.partial.joints.filter((j) => j.error !== null);
      $("results").innerHTML =
        `<article class="prediction-card"><h2>局部动作匹配</h2><div class="decision">${r.partial.score.toFixed(0)} / 100</div><p>${seen.map((j) => j.name + "：平均角度差 " + j.error.toFixed(0) + "°").join("<br>")}</p><p class="score-note">与训练人员规范动作的中位曲线对照；局部匹配分不等同于原分类模型的判断。</p></article>`;
      $("previous").textContent = "本次为局部动作对照";
      if (
        !currentAngles.some((row) =>
          Number.isFinite(row[Number($("traceMetric").value)]),
        )
      ) {
        const k = [0, 1, 3, 7, 17].find((k) =>
          currentAngles.some((row) => Number.isFinite(row[k])),
        );
        if (k !== undefined) $("traceMetric").value = String(k);
      }
      drawTrace();
      return;
    }
    document.querySelector(".result-title h2").textContent = "同一输入的模型判断";
    if (latest) {
      previous = latest;
      $("previous").innerHTML = previous
        .map(
          (x) =>
            `<div class="previous-row">${db.names[x.key]}<br><strong>${db.quality[x.prediction]}</strong></div>`,
        )
        .join("");
    }
    latest = r.results;
    currentAngles = r.features;
    reference = r.reference;
    $("resultContext").textContent =
      r.truth === null
        ? "本次录制没有人工标签，可对照动作过程理解模型判断。"
        : "人工标注：" + db.quality[r.truth];
    $("results").innerHTML = r.results
      .map((x) => {
        const bars = scoreBars(x.scores);
        return `<article class="prediction-card"><h2>${db.names[x.key]}</h2><div class="decision ${x.prediction ? "deviation" : ""}">${db.quality[x.prediction]}</div><details><summary>查看模型得分</summary><div class="model-details">${x.milliseconds.toFixed(2)} ms · ${r.frames} 帧${r.truth === null ? "" : ` · ${x.prediction === r.truth ? "与标注一致" : "与标注不一致"}`}</div><div class="score-plot">${bars.map((s, i) => `<div class="score"><span>${i ? "偏差" : "符合"}</span><span class="track"><i style="width:${100 * s}%"></i></span><span>${(100 * s).toFixed(1)}%</span></div>`).join("")}</div><p class="score-note">归一化判别得分，用于本模型内比较。</p></details></article>`;
      })
      .join("");
    drawTrace();
  } catch (e) {
    message(e.message);
  } finally {
    button.disabled = false;
  }
}
function drawTrace() {
  if (!currentAngles || !$("capture").classList.contains("active")) return;
  const [c, w, h] = fitCanvas($("trace"));
  c.clearRect(0, 0, w, h);
  const k = Number($("traceMetric").value),
    a = currentAngles.map((r) => r[k]),
    ref = reference?.map((r) => r[k]);
  if (!a.some(Number.isFinite)) {
    c.fillStyle = "#61748e";
    c.fillText("这个部位未识别到，可切换其他观察指标", 20, 40);
    return;
  }
  const all = (ref ? a.concat(ref) : a).filter(Number.isFinite);
  let lo = Math.min(...all),
    hi = Math.max(...all);
  const margin = Math.max((hi - lo) * 0.12, 0.02);
  lo -= margin;
  hi += margin;
  const left = 45,
    top = 25,
    bottom = h - 27;
  c.font = '11px "Microsoft YaHei"';
  for (let j = 0; j < 3; j++) {
    const y = top + ((bottom - top) * j) / 2;
    c.strokeStyle = "#e6ebf2";
    c.beginPath();
    c.moveTo(left, y);
    c.lineTo(w - 12, y);
    c.stroke();
    c.fillStyle = "#8a97a9";
    c.fillText((hi - ((hi - lo) * j) / 2).toFixed(2), 3, y + 4);
  }
  const line = (arr, color, dash) => {
    c.strokeStyle = color;
    c.setLineDash(dash);
    c.lineWidth = 1.8;
    c.beginPath();
    let pen = false;
    arr.forEach((v, i) => {
      if (!Number.isFinite(v)) {
        pen = false;
        return;
      }
      const x = left + ((w - left - 12) * i) / Math.max(1, arr.length - 1),
        y = top + ((bottom - top) * (hi - v)) / (hi - lo);
      pen ? c.lineTo(x, y) : c.moveTo(x, y);
      pen = true;
    });
    c.stroke();
    c.setLineDash([]);
  };
  if (ref) line(ref, "#9babbf", [5, 4]);
  line(a, "#2c67c4", []);
  c.fillStyle = "#61748e";
  c.fillText("本次动作" + (ref ? "  /  灰虚线：训练集正确动作中位数" : ""), left, 14);
  c.fillText("起始", left, h - 5);
  c.fillText("完成", w - 40, h - 5);
}
function table(id, heads, rows) {
  $(id).innerHTML =
    "<thead><tr>" +
    heads.map((s) => `<th>${s}</th>`).join("") +
    "</tr></thead><tbody>" +
    rows
      .map((r) => "<tr>" + r.map((x) => `<td>${x}</td>`).join("") + "</tr>")
      .join("") +
    "</tbody>";
}
function renderBenchmark() {
  const ex = Number($("researchExercise").value);
  table(
    "benchmark",
    ["方法", "测试数", "准确率", "Macro-F1", "偏差召回率", "训练 / s", "测试推理 / s"],
    db.benchmark
      .filter((r) => r.exercise === ex)
      .map((r) => [
        r.name,
        r.test.n,
        percent(r.test.accuracy),
        r.test.macro_f1.toFixed(4),
        percent(r.test.recall[1]),
        r.train_seconds.toFixed(2),
        r.prediction_seconds.toFixed(3),
      ]),
  );
}
async function loadErrors() {
  errorReplayToken++;
  replay = null;
  errorReference = null;
  const ex = $("errorExercise").value,
    key = $("errorModel").value,
    q = new URLSearchParams({
      exercise: ex,
      model: key,
      only: $("errorsOnly").checked ? "1" : "0",
    });
  if (matrixFilter) {
    q.set("truth", matrixFilter[0]);
    q.set("prediction", matrixFilter[1]);
    q.set("only", "0");
  }
  const r = await api("/api/errors?" + q),
    cm = r.metrics.confusion,
    max = Math.max(...cm.flat());
  $("matrix").innerHTML =
    "<table><thead><tr><th>真实↓ / 预测→</th><th>符合</th><th>偏差</th></tr></thead><tbody>" +
    cm
      .map(
        (a, i) =>
          `<tr><th>${i ? "偏差" : "符合"}</th>${a.map((n, j) => `<td data-cell="${i},${j}" style="background:rgba(44,100,190,${0.05 + (0.7 * n) / max});color:${n / max > 0.6 ? "white" : "#355278"}">${n}</td>`).join("")}</tr>`,
      )
      .join("") +
    "</tbody></table>";
  $("errorRates").textContent =
    `准确率 ${percent(r.metrics.accuracy)} · 偏差召回率 ${percent(r.metrics.recall[1])}`;
  $("errorCount").textContent =
    `匹配 ${r.total} 个视角样本${r.total > 100 ? "，显示前100个" : ""}`;
  $("errorSamples").innerHTML =
    r.samples
      .map(
        (s) =>
          `<button data-sample="${s.index}">#${s.index} · P${String(s.person + 1).padStart(2, "0")} · 机位${s.view} · ${s.angle}°<small>${db.quality[s.truth]} → ${db.quality[s.prediction]} · ${db.error_dictionary[s.error] || s.error}</small></button>`,
      )
      .join("") || "<p>当前条件下没有样本。</p>";
  $("matrix")
    .querySelectorAll("[data-cell]")
    .forEach(
      (b) =>
        (b.onclick = () => {
          matrixFilter = b.dataset.cell.split(",");
          loadErrors().catch((e) => message(e.message));
        }),
    );
  $("errorSamples")
    .querySelectorAll("[data-sample]")
    .forEach(
      (b) =>
        (b.onclick = async () => {
          const token = ++errorReplayToken;
          try {
            const sample = await api("/api/sample?index=" + b.dataset.sample);
            const ref = await fetchReference(sample.exercise);
            if (token !== errorReplayToken) return;
            replay = sample.world;
            errorReference = ref.world;
            replayStart = performance.now();
            replayPaused = false;
            $("replayToggle").textContent = "暂停回放";
            $("skeletonCaption").textContent =
              `样本 #${sample.index} · ${db.quality[sample.truth]} · ${db.error_dictionary[sample.error] || sample.error}`;
            ensureLoop();
          } catch (e) {
            message(e.message);
          }
        }),
    );
}

function drawReplay(now) {
  if (!$("mistakes").classList.contains("active")) return;
  const elapsed = (replayPaused ? replayPausedAt : now) - replayStart;
  const phase = replay?.length ? (elapsed / 1000 / (replay.length / 30)) % 1 : 0;
  drawWorld(
    $("referenceSkeletonReplay"),
    samplePhase(errorReference, phase),
    "#6a7b94",
    "选择样本以载入参考",
  );
  drawWorld(
    $("skeletonReplay"),
    samplePhase(replay, phase),
    "#326bc0",
    "选择一个动作样本",
  );
}

async function init() {
  try {
    db = await api("/api/results");
    $("connection").textContent = "本地实验服务已连接";
    const opts = Object.entries(db.names)
      .map(([k, n]) => `<option value="${k}">${n}</option>`)
      .join("");
    ["modelA", "modelB", "errorModel"].forEach((id) => ($(id).innerHTML = opts));
    selectModels();
    $("errorModel").value = "qda";
    $("stats").innerHTML = [
      ["分类配置", Object.keys(db.names).length],
      ["保存模型", db.benchmark.length],
      ["实际动作重复", db.data.source_repetitions],
      ["保留视角样本", db.data.camera_observations],
    ]
      .map(
        ([n, v]) =>
          `<div class="stat">${n}<strong>${v.toLocaleString()}</strong></div>`,
      )
      .join("");
    $("dataDetails").textContent =
      `包含5名人员、3种动作及3个同步机位。原始${db.data.source_repetitions}次动作重复，经过预定义关键点有效性筛选后保留${db.data.camera_observations}个视角样本。主实验使用P01—P03拟合、P04验证，选参后用P01—P04重训，P05测试。另开展五折嵌套留一人员实验。`;
    renderBenchmark();
    renderExamples();
    const first = db.examples.find((r) => r.exercise === 6);
    if (first) {
      await loadExample(first.group);
      if (example && $("exercise").value === "6")
        await classify({ index: example.index });
    }
  } catch (e) {
    $("connection").textContent = "服务未就绪";
    message(e.message);
  }
}
$("playback").onclick = togglePlayback;
document
  .querySelectorAll("nav button")
  .forEach((b) => (b.onclick = () => showPage(b.dataset.page)));
$("camera").onclick = openCamera;
$("reextract").onclick = async () => {
  try {
    if (!example) {
      message("请先选择真实标注片段");
      return;
    }
    await ensurePose();
    const v = $("video");
    v.pause();
    v.currentTime = 0;
    v.loop = false;
    source = "video";
    example = null;
    currentRaw = null;
    liveWorld = null;
    liveImage = null;
    recorded = [];
    recording = true;
    captureStart = performance.now();
    lastStored = -1;
    lastFrame = -1;
    $("finish").disabled = false;
    $("record").disabled = true;
    $("sourceTag").textContent = "视频姿态重提取";
    $("poseState").textContent = "MediaPipe Full · 从真实画面重新提取";
    $("sampleMeta").textContent = "重提取流程 · 不替换基准实验";
    ensureLoop();
    v.play().catch((e) => message(e.message));
  } catch (e) {
    message(e.message);
  }
};
$("video").addEventListener("ended", () => {
  if (recording) finishCapture().catch((e) => message(e.message));
});
$("stopCamera").onclick = () => {
  stopCamera();
  $("videoState").textContent = "摄像头已关闭";
};
$("record").onclick = () =>
  startCapture().catch((e) => {
    resetRecord();
    message(e.message);
  });
$("finish").onclick = () => finishCapture().catch((e) => message(e.message));
$("predict").onclick = () =>
  example
    ? classify({ index: example.index })
    : currentRaw
      ? classify({ world: currentRaw })
      : message("请先录制一次动作");
function originalExerciseChange() {
  selectModels();
  loadReference(Number($("exercise").value)).catch((e) => message(e.message));
  const r = db.examples.find((r) => r.exercise === Number($("exercise").value));
  if (source === "camera") {
    example = null;
    currentRaw = null;
    renderExamples();
    $("results").innerHTML = "";
    $("videoState").textContent = "已切换动作，请录制一次完整动作";
  } else if (r) loadExample(r.group).catch((e) => message(e.message));
}
$("researchExercise").onchange = renderBenchmark;
$("refreshErrors").onclick = () => {
  matrixFilter = null;
  loadErrors().catch((e) => message(e.message));
};
$("traceMetric").onchange = drawTrace;
$("uploadVideo").onchange = async () => {
  const f = $("uploadVideo").files[0];
  if (!f) return;
  try {
    stopCamera();
    await ensurePose();
    if (uploadUrl) URL.revokeObjectURL(uploadUrl);
    uploadUrl = URL.createObjectURL(f);
    example = null;
    source = "video";
    currentRaw = null;
    $("video").src = uploadUrl;
    $("video").controls = true;
    $("video").loop = false;
    $("video").muted = true;
    lastFrame = -1;
    $("sourceTag").textContent = "本地视频";
    $("sampleMeta").textContent = f.name;
    $("videoState").textContent = "播放视频后录制一段完整动作";
    $("annotation").textContent =
      "上传视频只在本机浏览器内打开；请确认所选动作与视频内容一致。";
    $("results").innerHTML = "";
    ensureLoop();
    $("video")
      .play()
      .catch(() => {});
  } catch (e) {
    message(e.message);
  }
};
window.addEventListener("resize", drawTrace);
window.addEventListener("pagehide", () => {
  if (stream) stream.getTracks().forEach((t) => t.stop());
});
init();

const customReferences = new Map();
let lastExercise = "6",
  pendingReference = null;
function workspaceMode(value) {
  const follow = value === "bafa" || customReferences.has(value);
  const toolbar = $("exercise").closest(".toolbar");
  for (const node of toolbar.children)
    if (!node.contains($("exercise")) && node.id !== "addReference")
      node.hidden = follow;
  document.querySelector("#capture .workspace-grid").hidden = follow;
  $("followWorkspace").hidden = !follow;
  $("sourceTag").hidden = follow;
  document.querySelector("#capture .heading h1").textContent = follow
    ? "动作视频对照"
    : "动作质量识别";
  document.querySelector("#capture .heading p").textContent = follow
    ? "选择参考动作，使用摄像头或本人视频进行对照。"
    : "选择真实片段或录制动作，查看比较结果。";
  if (follow) {
    stopCamera();
    $("video").pause();
    $("referenceVideo").pause();
    pendingReference = customReferences.get(value) || null;
    $("followFrame").src =
      "/web/follow.html?embedded=1&selection=" + encodeURIComponent(value);
  } else {
    $("followFrame").src = "about:blank";
    originalExerciseChange();
  }
  lastExercise = value;
}
$("exercise").onchange = () => {
  const value = $("exercise").value;
  if (value === "add-reference") {
    $("exercise").value = lastExercise;
    $("referenceUpload").click();
    return;
  }
  workspaceMode(value);
};
$("referenceUpload").onchange = () => {
  const file = $("referenceUpload").files[0];
  if (!file) return;
  const key = "custom-" + Date.now();
  customReferences.set(key, file);
  const option = document.createElement("option");
  option.value = key;
  option.textContent = file.name.replace(/\.[^.]+$/, "");
  $("exercise").insertBefore(
    option,
    $("exercise").querySelector('[value="add-reference"]'),
  );
  $("exercise").value = key;
  workspaceMode(key);
  $("referenceUpload").value = "";
};
window.addEventListener("message", (e) => {
  if (e.origin !== location.origin || e.source !== $("followFrame").contentWindow)
    return;
  if (e.data?.type === "follow-height" && Number.isFinite(e.data.height))
    $("followFrame").style.height = Math.max(600, e.data.height) + "px";
  if (e.data?.type === "follow-ready" && pendingReference) {
    $("followFrame").contentWindow.postMessage(
      { type: "reference-file", file: pendingReference },
      location.origin,
    );
  }
});

async function fetchReference(ex) {
  if (referenceCache.has(ex)) return referenceCache.get(ex);
  const row = db.examples.find((r) => r.exercise === Number(ex) && r.truth === 0);
  if (!row) throw Error("该动作没有参考片段");
  const promise = api("/api/example/" + row.group);
  referenceCache.set(ex, promise);
  try {
    return await promise;
  } catch (e) {
    referenceCache.delete(ex);
    throw e;
  }
}
async function loadReference(ex) {
  const token = ++referenceToken;
  const ref = await fetchReference(ex);
  if (token !== referenceToken || String(ex) !== $("exercise").value) return;
  referenceExample = ref;
  const v = $("referenceVideo");
  const next = "/web/media/" + ref.file;
  if (v.getAttribute("src") !== next) {
    v.src = next;
    v.load();
  }
  $("referenceMeta").textContent =
    ex === 1 ? "右臂侧平举" : ex === 6 ? "深蹲" : "右肩后伸";
  v.play().catch(() => {});
  ensureLoop();
}
function togglePlayback() {
  const input = $("video"),
    ref = $("referenceVideo");
  const playing = source === "camera" ? !ref.paused : !input.paused;
  if (playing) {
    ref.pause();
    if (source !== "camera") input.pause();
  } else {
    ref.play().catch((e) => message(e.message));
    if (source !== "camera") input.play().catch((e) => message(e.message));
  }
}
function samplePhase(frames, phase) {
  return frames?.length
    ? frames[
        Math.min(
          frames.length - 1,
          Math.floor(Math.max(0, Math.min(0.999999, phase)) * frames.length),
        )
      ]
    : null;
}
function drawWorld(canvas, points, color, empty) {
  const [ctx, w, h] = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  if (!points) {
    ctx.fillStyle = "#8290a3";
    ctx.font = '13px "Microsoft YaHei",sans-serif';
    ctx.textAlign = "center";
    ctx.fillText(empty, w / 2, h / 2);
    return;
  }
  const valid = (i) =>
    points[i] &&
    points[i].slice(0, 3).every(Number.isFinite) &&
    (points[i][3] ?? 1) >= 0.15;
  const indices = Array.from({ length: 33 }, (_, i) => i).filter(valid);
  if (!indices.length) return;
  const center =
    valid(23) && valid(24)
      ? [(points[23][0] + points[24][0]) / 2, (points[23][1] + points[24][1]) / 2]
      : [0, 0];
  const span = Math.max(
    0.8,
    ...indices.map((i) => Math.abs(points[i][0] - center[0]) * 2),
    ...indices.map((i) => Math.abs(points[i][1] - center[1]) * 2),
  );
  const scale = (Math.min(w, h) * 0.82) / span;
  const at = (i) => [
    w / 2 + (points[i][0] - center[0]) * scale,
    h / 2 + (points[i][1] - center[1]) * scale,
  ];
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.5;
  for (const [a, b] of bones) {
    if (!valid(a) || !valid(b)) continue;
    ctx.beginPath();
    ctx.moveTo(...at(a));
    ctx.lineTo(...at(b));
    ctx.stroke();
  }
  ctx.fillStyle = color;
  for (const i of indices) {
    if (i < 11) continue;
    ctx.beginPath();
    ctx.arc(...at(i), 3, 0, Math.PI * 2);
    ctx.fill();
  }
}
function drawReferenceVideo() {
  if (!referenceExample) return;
  syncReferenceClock();
  const v = $("referenceVideo"),
    canvas = $("referenceOverlay");
  const [ctx, w, h] = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  if (v.readyState < 2) return;
  const ix = Math.min(
    referenceExample.frames - 1,
    Math.floor(v.currentTime * referenceExample.fps),
  );
  const points = referenceExample.image[ix];
  if (!points) return;
  const scale = Math.min(w / v.videoWidth, h / v.videoHeight),
    dw = v.videoWidth * scale,
    dh = v.videoHeight * scale,
    ox = (w - dw) / 2,
    oy = (h - dh) / 2;
  ctx.strokeStyle = "#a5bdde";
  ctx.lineWidth = 2;
  for (const [a, b] of bones) {
    if ((points[a][3] ?? 1) < 0.15 || (points[b][3] ?? 1) < 0.15) continue;
    ctx.beginPath();
    ctx.moveTo(ox + points[a][0] * dw, oy + points[a][1] * dh);
    ctx.lineTo(ox + points[b][0] * dw, oy + points[b][1] * dh);
    ctx.stroke();
  }
}
function drawWorkSkeleton(now) {
  if (
    !$("capture").classList.contains("active") ||
    $("followWorkspace").hidden === false
  )
    return;
  const rv = $("referenceVideo"),
    v = $("video");
  const phase =
    Number.isFinite(rv.duration) && rv.duration > 0 ? rv.currentTime / rv.duration : 0;
  drawWorld(
    $("workReferenceSkeleton"),
    samplePhase(referenceExample?.world, phase),
    "#6a7b94",
    "正在准备参考骨架",
  );
  let own = liveWorld;
  if (source === "annotated" && example)
    own = samplePhase(
      currentRaw,
      Number.isFinite(v.duration) && v.duration > 0 ? v.currentTime / v.duration : 0,
    );
  else if (!stream && !recording && currentRaw?.length)
    own = samplePhase(
      currentRaw,
      Number.isFinite(v.duration) && v.duration > 0
        ? v.currentTime / v.duration
        : ((now - replayStart) / 1000 / (currentRaw.length / 30)) % 1,
    );
  drawWorld($("workInputSkeleton"), own, "#326bc0", source === "camera" || source === "video" ? ($("poseState").textContent || "正在检测人体…") : "打开摄像头或选择动作视频");
}
for (const [button, video] of [
  ["referenceMirror", "referenceVideo"],
  ["inputMirror", "video"],
]) {
  $(button).setAttribute("aria-pressed", "false");
  $(button).onclick = () => {
    const stage = $(video).closest(".video-stage"),
      on = stage.classList.toggle("mirrored");
    $(button).setAttribute("aria-pressed", String(on));
    $(button).textContent = on ? "取消镜像" : "镜像";
  };
}
$("replayToggle").onclick = () => {
  if (!replay) return;
  if (replayPaused) {
    replayStart += performance.now() - replayPausedAt;
    replayPaused = false;
  } else {
    replayPausedAt = performance.now();
    replayPaused = true;
  }
  $("replayToggle").textContent = replayPaused ? "继续回放" : "暂停回放";
};

function syncReferenceClock() {
  const input = $("video"),
    ref = $("referenceVideo");
  if (
    stream ||
    !Number.isFinite(input.duration) ||
    !Number.isFinite(ref.duration) ||
    input.duration <= 0 ||
    ref.duration <= 0
  )
    return;
  const target = (input.currentTime / input.duration) * ref.duration;
  if (Math.abs(ref.currentTime - target) > 0.12)
    ref.currentTime = Math.min(ref.duration - 0.001, Math.max(0, target));
  ref.playbackRate = Math.max(
    0.25,
    Math.min(4, (ref.duration / input.duration) * input.playbackRate),
  );
  if (input.paused) {
    if (!ref.paused) ref.pause();
  } else if (ref.paused) ref.play().catch(() => {});
}
