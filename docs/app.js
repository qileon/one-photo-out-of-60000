(function () {
  "use strict";

  var rawData = window.DEMO_DATA;
  var Net = window.TwinNet;
  var dataset = Net.decodeDataset(rawData);

  var BATCH_SIZE = Net.DEFAULT_BATCH_SIZE;
  var LR = Net.DEFAULT_LR;
  var MOMENTUM = Net.DEFAULT_MOMENTUM;
  var TOTAL_STEPS = Net.DEFAULT_STEPS;
  var TARGET_DURATION_MS = 14000;
  var EVAL_EVERY = 10;
  var PICKER_COUNT = 40;
  var MAX_DIFF_SHOWN = 60;

  var choiceInputs = Array.prototype.slice.call(document.querySelectorAll('input[name="choice"]'));
  var seedInput = document.getElementById("seed-input");
  var trainBtn = document.getElementById("train-btn");
  var resetBtn = document.getElementById("reset-btn");
  var changeSummaryEl = document.getElementById("change-summary");
  var pickerSelectedEl = document.getElementById("picker-selected");
  var photoGridEl = document.getElementById("photo-grid");
  var diffCounterEl = document.getElementById("diff-counter");
  var stepStatusEl = document.getElementById("step-status");
  var accAEl = document.getElementById("acc-a");
  var accBEl = document.getElementById("acc-b");
  var distStatusEl = document.getElementById("dist-status");
  var chartNoteEl = document.getElementById("chart-note");
  var chartCanvas = document.getElementById("dist-chart");
  var diffGridEl = document.getElementById("diff-grid");
  var diffGridMetaEl = document.getElementById("diff-grid-meta");

  var state = {
    choice: "replace",
    photoIdx: 0,
    seed: 1,
    running: false,
    paused: false,
    finished: false,
    step: 0,
    rafId: null,
    runStartMs: 0,
    elapsedBeforePauseMs: 0,
    batches: null,
    pert: null,
    netA: null,
    netB: null,
    curve: [],
    lastDiffs: [],
  };

  function drawDigitToCanvas(canvas, u8Arr, offset, size) {
    canvas.width = size;
    canvas.height = size;
    var ctx = canvas.getContext("2d");
    var img = ctx.createImageData(size, size);
    var d = img.data;
    for (var i = 0; i < size * size; i++) {
      var v = u8Arr[offset + i];
      var p = i * 4;
      d[p] = v;
      d[p + 1] = v;
      d[p + 2] = v;
      d[p + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }

  function getSelectedSeed() {
    var val = parseInt(seedInput.value, 10);
    if (!isFinite(val) || val < 0) val = 1;
    return val;
  }

  function formatRelDist(val) {
    if (val === 0) return "0";
    if (val < 1e-3) return val.toExponential(2);
    return val.toFixed(4);
  }

  function describeChange() {
    var pert = Net.applyPerturbation(dataset, state.choice, state.photoIdx, state.seed);
    var d = pert.detail;
    var num = state.photoIdx + 1;
    var lbl = dataset.trainY[state.photoIdx];
    if (d.choice === "nothing") {
      return "No change. Both networks see the exact same 1,000 photos.";
    }
    if (d.choice === "pixel") {
      return (
        "Photo #" + num + " (digit " + lbl + "): pixel (" + d.row + ", " + d.col + ") changes from " +
        d.oldVal + "/255 to " + d.newVal + "/255."
      );
    }
    if (d.choice === "replace") {
      return (
        "Photo #" + num + " (digit " + d.oldLabel + ") is replaced by training photo #" +
        (d.donorIdx + 1) + " (digit " + d.newLabel + ")."
      );
    }
    if (d.choice === "label") {
      return (
        "Photo #" + num + " stays the same image, but its label changes from " +
        d.oldLabel + " to " + d.newLabel + "."
      );
    }
    return "";
  }

  function buildPhotoPicker() {
    photoGridEl.innerHTML = "";
    var frag = document.createDocumentFragment();
    for (var i = 0; i < PICKER_COUNT; i++) {
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "photo-btn";
      btn.dataset.idx = String(i);
      btn.setAttribute("aria-pressed", i === state.photoIdx ? "true" : "false");
      btn.setAttribute("aria-label", "Training photo " + (i + 1) + ", digit " + dataset.trainY[i]);

      var c = document.createElement("canvas");
      c.className = "photo-thumb";
      drawDigitToCanvas(c, dataset.trainU8, i * Net.INPUT_DIM, dataset.size);
      btn.appendChild(c);

      var cap = document.createElement("span");
      cap.textContent = String(dataset.trainY[i]);
      btn.appendChild(cap);

      btn.addEventListener("click", onPhotoClick);
      frag.appendChild(btn);
    }
    photoGridEl.appendChild(frag);
  }

  function updatePickerSelection() {
    var buttons = photoGridEl.querySelectorAll(".photo-btn");
    for (var i = 0; i < buttons.length; i++) {
      var idx = parseInt(buttons[i].dataset.idx, 10);
      buttons[i].setAttribute("aria-pressed", idx === state.photoIdx ? "true" : "false");
    }
    pickerSelectedEl.textContent =
      "Photo #" + (state.photoIdx + 1) + " (digit " + dataset.trainY[state.photoIdx] + ")";
  }

  function renderDiffGrid(diffs) {
    state.lastDiffs = diffs;
    diffGridEl.innerHTML = "";
    if (!diffs.length) {
      diffGridMetaEl.textContent = "0 shown";
      var empty = document.createElement("p");
      empty.className = "empty-note";
      empty.textContent =
        state.step === 0
          ? "When the two networks disagree on a test digit, it will appear here."
          : "Both networks currently agree on all 1,000 test digits.";
      diffGridEl.appendChild(empty);
      return;
    }

    var shown = Math.min(diffs.length, MAX_DIFF_SHOWN);
    diffGridMetaEl.textContent =
      shown < diffs.length ? shown + " of " + diffs.length + " shown" : shown + " shown";

    var frag = document.createDocumentFragment();
    for (var i = 0; i < shown; i++) {
      var item = diffs[i];
      var card = document.createElement("div");
      card.className = "diff-item";

      var c = document.createElement("canvas");
      c.className = "diff-thumb";
      c.setAttribute(
        "aria-label",
        "Test digit " + dataset.testY[item.idx] + ", A predicts " + item.predA + ", B predicts " + item.predB
      );
      drawDigitToCanvas(c, dataset.testU8, item.idx * Net.INPUT_DIM, dataset.size);
      card.appendChild(c);

      var cap = document.createElement("span");
      cap.className = "diff-caption";
      cap.textContent = "A: " + item.predA + ", B: " + item.predB;
      card.appendChild(cap);

      frag.appendChild(card);
    }
    diffGridEl.appendChild(frag);
  }

  function drawChart() {
    var rect = chartCanvas.parentElement.getBoundingClientRect();
    var cssW = Math.max(240, Math.floor(rect.width));
    var cssH = Math.max(140, Math.floor(rect.height));
    var dpr = window.devicePixelRatio || 1;
    chartCanvas.width = Math.floor(cssW * dpr);
    chartCanvas.height = Math.floor(cssH * dpr);

    var ctx = chartCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    var styles = getComputedStyle(document.documentElement);
    var colorText = styles.getPropertyValue("--text").trim() || "#191919";
    var colorMuted = styles.getPropertyValue("--muted").trim() || "#666666";
    var colorBorder = styles.getPropertyValue("--border").trim() || "#e7e7e7";
    var colorAccent = styles.getPropertyValue("--accent").trim() || "#257de0";

    ctx.clearRect(0, 0, cssW, cssH);

    var padL = 50;
    var padR = 14;
    var padT = 12;
    var padB = 26;
    var plotW = cssW - padL - padR;
    var plotH = cssH - padT - padB;

    var posPoints = [];
    for (var i = 0; i < state.curve.length; i++) {
      if (state.curve[i].relDist > 0) posPoints.push(state.curve[i]);
    }

    var minExp = -6;
    var maxExp = 0;
    if (posPoints.length > 0) {
      var minVal = posPoints[0].relDist;
      var maxVal = posPoints[0].relDist;
      for (var k = 1; k < posPoints.length; k++) {
        if (posPoints[k].relDist < minVal) minVal = posPoints[k].relDist;
        if (posPoints[k].relDist > maxVal) maxVal = posPoints[k].relDist;
      }
      minExp = Math.min(-5, Math.floor(Math.log10(minVal)));
      maxExp = Math.max(-1, Math.ceil(Math.log10(maxVal)));
      if (maxExp <= minExp) maxExp = minExp + 2;
    }

    function xFor(step) {
      return padL + (step / TOTAL_STEPS) * plotW;
    }
    function yFor(val) {
      var lv = Math.log10(val);
      var t = (lv - minExp) / (maxExp - minExp);
      t = Math.max(0, Math.min(1, t));
      return padT + plotH * (1 - t);
    }

    ctx.font = "11px system-ui, -apple-system, sans-serif";
    ctx.textBaseline = "middle";

    // Horizontal log grid lines
    var expStep = maxExp - minExp > 6 ? 2 : 1;
    for (var e = minExp; e <= maxExp; e += expStep) {
      var y = padT + plotH * (1 - (e - minExp) / (maxExp - minExp));
      ctx.strokeStyle = colorBorder;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();

      ctx.fillStyle = colorMuted;
      ctx.textAlign = "right";
      ctx.fillText("1e" + e, padL - 6, y);
    }

    // X ticks
    var xTicks = [0, 200, 400, 600, TOTAL_STEPS];
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (var tIdx = 0; tIdx < xTicks.length; tIdx++) {
      var xVal = xTicks[tIdx];
      var xPos = xFor(xVal);
      ctx.strokeStyle = colorBorder;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(xPos, padT);
      ctx.lineTo(xPos, padT + plotH);
      ctx.stroke();

      ctx.fillStyle = colorMuted;
      ctx.fillText(String(xVal), xPos, padT + plotH + 6);
    }

    // Axes
    ctx.strokeStyle = colorMuted;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL, padT + plotH);
    ctx.lineTo(padL + plotW, padT + plotH);
    ctx.stroke();

    if (posPoints.length === 0) {
      ctx.fillStyle = colorMuted;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      var msg =
        state.step === 0
          ? "No steps run yet"
          : "Distance is 0 (networks are identical)";
      ctx.fillText(msg, padL + plotW / 2, padT + plotH / 2);
      return;
    }

    // Plot curve
    ctx.strokeStyle = colorAccent;
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.beginPath();
    for (var p = 0; p < posPoints.length; p++) {
      var px = xFor(posPoints[p].step);
      var py = yFor(posPoints[p].relDist);
      if (p === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // End dot
    var last = posPoints[posPoints.length - 1];
    ctx.fillStyle = colorAccent;
    ctx.beginPath();
    ctx.arc(xFor(last.step), yFor(last.relDist), 3, 0, Math.PI * 2);
    ctx.fill();

    // Subtle step label
    ctx.fillStyle = colorText;
    ctx.textAlign = "right";
    ctx.textBaseline = "top";
    ctx.fillText(formatRelDist(last.relDist), padL + plotW - 2, padT + 2);
  }

  function updateMetrics(forceEval) {
    var wd = Net.weightDistance(state.netA, state.netB);
    state.curve.push({ step: state.step, relDist: wd.relDist });

    stepStatusEl.textContent = "Step " + state.step + " of " + TOTAL_STEPS;
    distStatusEl.textContent = "Relative weight distance: " + formatRelDist(wd.relDist);

    if (forceEval || state.step % EVAL_EVERY === 0 || state.step === TOTAL_STEPS) {
      var evA = Net.evaluate(state.netA, dataset.testX, dataset.testY, dataset.nTest);
      var evB = Net.evaluate(state.netB, dataset.testX, dataset.testY, dataset.nTest);
      var diffs = [];
      for (var i = 0; i < dataset.nTest; i++) {
        if (evA.preds[i] !== evB.preds[i]) {
          diffs.push({ idx: i, predA: evA.preds[i], predB: evB.preds[i] });
        }
      }
      diffCounterEl.textContent = "Answers that differ: " + diffs.length + " of " + dataset.nTest.toLocaleString("en-US");
      accAEl.textContent = (evA.acc * 100).toFixed(1) + "%";
      accBEl.textContent = (evB.acc * 100).toFixed(1) + "%";
      renderDiffGrid(diffs);
    }

    chartNoteEl.textContent =
      state.finished
        ? "Finished"
        : state.running
          ? "Training..."
          : state.paused
            ? "Paused"
            : "Press Train to start";
    drawChart();
  }

  function initNetworks() {
    state.seed = getSelectedSeed();
    state.batches = Net.makeBatches(dataset.nTrain, BATCH_SIZE, TOTAL_STEPS, state.seed);
    state.pert = Net.applyPerturbation(dataset, state.choice, state.photoIdx, state.seed);
    state.netA = Net.createNetwork(state.seed);
    state.netB = Net.cloneNetwork(state.netA);
    state.step = 0;
    state.curve = [];
    state.elapsedBeforePauseMs = 0;
    state.finished = false;
  }

  function stopLoop() {
    if (state.rafId !== null) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
  }

  function resetAll() {
    stopLoop();
    state.running = false;
    state.paused = false;
    initNetworks();
    trainBtn.textContent = "Train";
    changeSummaryEl.textContent = describeChange();
    updatePickerSelection();
    updateMetrics(true);
  }

  function tick(now) {
    if (!state.running) return;
    var elapsed = state.elapsedBeforePauseMs + (now - state.runStartMs);
    var targetStep = Math.min(
      TOTAL_STEPS,
      Math.max(state.step + 1, Math.floor((elapsed / TARGET_DURATION_MS) * TOTAL_STEPS))
    );

    var frameStart = performance.now();
    while (state.step < targetStep) {
      var start = state.step * BATCH_SIZE;
      Net.trainStep(state.netA, dataset.trainX, dataset.trainY, state.batches, start, BATCH_SIZE, LR, MOMENTUM);
      Net.trainStep(state.netB, state.pert.trainX, state.pert.trainY, state.batches, start, BATCH_SIZE, LR, MOMENTUM);
      state.step += 1;
      if (performance.now() - frameStart > 12) break;
    }

    if (state.step >= TOTAL_STEPS) {
      state.running = false;
      state.paused = false;
      state.finished = true;
      trainBtn.textContent = "Train again";
      updateMetrics(true);
      return;
    }

    updateMetrics(false);
    state.rafId = requestAnimationFrame(tick);
  }

  function onTrainClick() {
    if (state.running) {
      // Pause
      stopLoop();
      state.elapsedBeforePauseMs += performance.now() - state.runStartMs;
      state.running = false;
      state.paused = true;
      trainBtn.textContent = "Resume";
      chartNoteEl.textContent = "Paused";
      return;
    }

    if (state.finished) {
      initNetworks();
    }

    state.running = true;
    state.paused = false;
    state.runStartMs = performance.now();
    trainBtn.textContent = "Pause";
    chartNoteEl.textContent = "Training...";
    state.rafId = requestAnimationFrame(tick);
  }

  function onPhotoClick(ev) {
    var idx = parseInt(ev.currentTarget.dataset.idx, 10);
    if (!isFinite(idx)) return;
    state.photoIdx = idx;
    resetAll();
  }

  choiceInputs.forEach(function (inp) {
    inp.addEventListener("change", function () {
      if (inp.checked) {
        state.choice = inp.value;
        resetAll();
      }
    });
  });

  seedInput.addEventListener("change", function () {
    resetAll();
  });

  trainBtn.addEventListener("click", onTrainClick);
  resetBtn.addEventListener("click", resetAll);

  window.addEventListener("resize", function () {
    drawChart();
  });

  if (window.matchMedia) {
    var mq = window.matchMedia("(prefers-color-scheme: dark)");
    if (mq.addEventListener) {
      mq.addEventListener("change", drawChart);
    }
  }

  buildPhotoPicker();
  resetAll();
})();
