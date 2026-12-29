(function (root) {
  "use strict";

  var INPUT_DIM = 196;
  var HIDDEN_DIM = 48;
  var OUTPUT_DIM = 10;
  var TOTAL_PARAMS =
    HIDDEN_DIM * INPUT_DIM + HIDDEN_DIM + OUTPUT_DIM * HIDDEN_DIM + OUTPUT_DIM;

  function makeRng(seed) {
    var a = (seed | 0) >>> 0;
    return function nextFloat() {
      a = (a + 0x6d2b79f5) >>> 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function makeRandInt(rng) {
    return function randInt(max) {
      return Math.floor(rng() * max);
    };
  }

  function makeNormal(rng) {
    var spare = null;
    return function nextNormal() {
      if (spare !== null) {
        var val = spare;
        spare = null;
        return val;
      }
      var u = 0;
      var v = 0;
      while (u <= 1e-12) u = rng();
      while (v <= 1e-12) v = rng();
      var mag = Math.sqrt(-2.0 * Math.log(u));
      var angle = 2.0 * Math.PI * v;
      spare = mag * Math.sin(angle);
      return mag * Math.cos(angle);
    };
  }

  function decodeBase64ToUint8(b64) {
    if (typeof Buffer !== "undefined" && typeof Buffer.from === "function") {
      var buf = Buffer.from(b64, "base64");
      var out = new Uint8Array(buf.length);
      for (var i = 0; i < buf.length; i++) out[i] = buf[i];
      return out;
    }
    var bin = atob(b64);
    var arr = new Uint8Array(bin.length);
    for (var j = 0; j < bin.length; j++) {
      arr[j] = bin.charCodeAt(j);
    }
    return arr;
  }

  function decodeDataset(raw) {
    var trainU8 = decodeBase64ToUint8(raw.trainImagesB64);
    var trainY = decodeBase64ToUint8(raw.trainLabelsB64);
    var testU8 = decodeBase64ToUint8(raw.testImagesB64);
    var testY = decodeBase64ToUint8(raw.testLabelsB64);

    var trainX = new Float64Array(trainU8.length);
    for (var i = 0; i < trainU8.length; i++) {
      trainX[i] = trainU8[i] / 255.0;
    }
    var testX = new Float64Array(testU8.length);
    for (var j = 0; j < testU8.length; j++) {
      testX[j] = testU8[j] / 255.0;
    }
    return {
      size: raw.size,
      nTrain: raw.nTrain,
      nTest: raw.nTest,
      trainU8: trainU8,
      trainX: trainX,
      trainY: trainY,
      testU8: testU8,
      testX: testX,
      testY: testY,
    };
  }

  function makeBatches(nTrain, batchSize, steps, seed) {
    var rng = makeRng((seed | 0) ^ 0x9e3779b9);
    var needed = steps * batchSize;
    var out = new Int32Array(needed);
    var perm = new Int32Array(nTrain);
    for (var i = 0; i < nTrain; i++) perm[i] = i;

    var pos = 0;
    while (pos < needed) {
      for (var k = nTrain - 1; k > 0; k--) {
        var r = Math.floor(rng() * (k + 1));
        var tmp = perm[k];
        perm[k] = perm[r];
        perm[r] = tmp;
      }
      var take = Math.min(nTrain, needed - pos);
      for (var j = 0; j < take; j++) {
        out[pos++] = perm[j];
      }
    }
    return out;
  }

  function packWeights(net, target) {
    var dst = target || new Float64Array(TOTAL_PARAMS);
    var off = 0;
    dst.set(net.w1, off);
    off += net.w1.length;
    dst.set(net.b1, off);
    off += net.b1.length;
    dst.set(net.w2, off);
    off += net.w2.length;
    dst.set(net.b2, off);
    return dst;
  }

  function createNetwork(seed) {
    var rng = makeRng(seed | 0);
    var randn = makeNormal(rng);

    var w1 = new Float64Array(HIDDEN_DIM * INPUT_DIM);
    var b1 = new Float64Array(HIDDEN_DIM);
    var w2 = new Float64Array(OUTPUT_DIM * HIDDEN_DIM);
    var b2 = new Float64Array(OUTPUT_DIM);

    var scale1 = Math.sqrt(2.0 / INPUT_DIM);
    for (var i = 0; i < w1.length; i++) w1[i] = randn() * scale1;

    var scale2 = Math.sqrt(2.0 / HIDDEN_DIM);
    for (var j = 0; j < w2.length; j++) w2[j] = randn() * scale2;

    var net = {
      w1: w1,
      b1: b1,
      w2: w2,
      b2: b2,
      vW1: new Float64Array(w1.length),
      vB1: new Float64Array(b1.length),
      vW2: new Float64Array(w2.length),
      vB2: new Float64Array(b2.length),
      gW1: new Float64Array(w1.length),
      gB1: new Float64Array(b1.length),
      gW2: new Float64Array(w2.length),
      gB2: new Float64Array(b2.length),
      h: new Float64Array(HIDDEN_DIM),
      logits: new Float64Array(OUTPUT_DIM),
      probs: new Float64Array(OUTPUT_DIM),
      dH: new Float64Array(HIDDEN_DIM),
      w0: null,
    };
    net.w0 = packWeights(net);
    return net;
  }

  function cloneNetwork(net) {
    return {
      w1: new Float64Array(net.w1),
      b1: new Float64Array(net.b1),
      w2: new Float64Array(net.w2),
      b2: new Float64Array(net.b2),
      vW1: new Float64Array(net.vW1),
      vB1: new Float64Array(net.vB1),
      vW2: new Float64Array(net.vW2),
      vB2: new Float64Array(net.vB2),
      gW1: new Float64Array(net.w1.length),
      gB1: new Float64Array(net.b1.length),
      gW2: new Float64Array(net.w2.length),
      gB2: new Float64Array(net.b2.length),
      h: new Float64Array(HIDDEN_DIM),
      logits: new Float64Array(OUTPUT_DIM),
      probs: new Float64Array(OUTPUT_DIM),
      dH: new Float64Array(HIDDEN_DIM),
      w0: new Float64Array(net.w0),
    };
  }

  function forwardLossAndGrads(net, xFlat, yArr, batchIndices, start, batchSize) {
    var w1 = net.w1;
    var b1 = net.b1;
    var w2 = net.w2;
    var b2 = net.b2;
    var gW1 = net.gW1;
    var gB1 = net.gB1;
    var gW2 = net.gW2;
    var gB2 = net.gB2;
    var h = net.h;
    var logits = net.logits;
    var probs = net.probs;
    var dH = net.dH;

    gW1.fill(0);
    gB1.fill(0);
    gW2.fill(0);
    gB2.fill(0);

    var totalLoss = 0.0;
    var invB = 1.0 / batchSize;

    for (var s = 0; s < batchSize; s++) {
      var idx = batchIndices[start + s];
      var xOff = idx * INPUT_DIM;
      var target = yArr[idx];

      // Hidden layer: ReLU(W1 x + b1)
      for (var j = 0; j < HIDDEN_DIM; j++) {
        var sum = b1[j];
        var wOff = j * INPUT_DIM;
        for (var i = 0; i < INPUT_DIM; i++) {
          sum += w1[wOff + i] * xFlat[xOff + i];
        }
        h[j] = sum > 0.0 ? sum : 0.0;
      }

      // Output logits: W2 h + b2
      var maxLogit = -Infinity;
      for (var c = 0; c < OUTPUT_DIM; c++) {
        var oSum = b2[c];
        var oOff = c * HIDDEN_DIM;
        for (var j2 = 0; j2 < HIDDEN_DIM; j2++) {
          oSum += w2[oOff + j2] * h[j2];
        }
        logits[c] = oSum;
        if (oSum > maxLogit) maxLogit = oSum;
      }

      // Softmax and cross-entropy loss
      var expSum = 0.0;
      for (var c2 = 0; c2 < OUTPUT_DIM; c2++) {
        var e = Math.exp(logits[c2] - maxLogit);
        probs[c2] = e;
        expSum += e;
      }
      var invExp = 1.0 / expSum;
      for (var c3 = 0; c3 < OUTPUT_DIM; c3++) {
        probs[c3] *= invExp;
      }
      totalLoss += -Math.log(Math.max(probs[target], 1e-15));

      // Backprop through output layer
      dH.fill(0);
      for (var c4 = 0; c4 < OUTPUT_DIM; c4++) {
        var dLogit = (probs[c4] - (c4 === target ? 1.0 : 0.0)) * invB;
        gB2[c4] += dLogit;
        var oOff2 = c4 * HIDDEN_DIM;
        for (var j3 = 0; j3 < HIDDEN_DIM; j3++) {
          gW2[oOff2 + j3] += dLogit * h[j3];
          dH[j3] += dLogit * w2[oOff2 + j3];
        }
      }

      // Backprop through ReLU and first layer
      for (var j4 = 0; j4 < HIDDEN_DIM; j4++) {
        if (h[j4] <= 0.0) continue;
        var dPre = dH[j4];
        gB1[j4] += dPre;
        var wOff2 = j4 * INPUT_DIM;
        for (var i2 = 0; i2 < INPUT_DIM; i2++) {
          var xv = xFlat[xOff + i2];
          if (xv !== 0.0) {
            gW1[wOff2 + i2] += dPre * xv;
          }
        }
      }
    }

    return totalLoss * invB;
  }

  function trainStep(net, xFlat, yArr, batchIndices, start, batchSize, lr, momentum) {
    var loss = forwardLossAndGrads(net, xFlat, yArr, batchIndices, start, batchSize);

    var w1 = net.w1;
    var b1 = net.b1;
    var w2 = net.w2;
    var b2 = net.b2;
    var vW1 = net.vW1;
    var vB1 = net.vB1;
    var vW2 = net.vW2;
    var vB2 = net.vB2;
    var gW1 = net.gW1;
    var gB1 = net.gB1;
    var gW2 = net.gW2;
    var gB2 = net.gB2;

    for (var i = 0; i < w1.length; i++) {
      var v1 = momentum * vW1[i] + gW1[i];
      vW1[i] = v1;
      w1[i] -= lr * v1;
    }
    for (var j = 0; j < b1.length; j++) {
      var vb1 = momentum * vB1[j] + gB1[j];
      vB1[j] = vb1;
      b1[j] -= lr * vb1;
    }
    for (var k = 0; k < w2.length; k++) {
      var v2 = momentum * vW2[k] + gW2[k];
      vW2[k] = v2;
      w2[k] -= lr * v2;
    }
    for (var m = 0; m < b2.length; m++) {
      var vb2 = momentum * vB2[m] + gB2[m];
      vB2[m] = vb2;
      b2[m] -= lr * vb2;
    }
    return loss;
  }

  function evaluate(net, xFlat, yArr, nSamples) {
    var w1 = net.w1;
    var b1 = net.b1;
    var w2 = net.w2;
    var b2 = net.b2;
    var h = net.h;
    var preds = new Uint8Array(nSamples);
    var correct = 0;

    for (var s = 0; s < nSamples; s++) {
      var xOff = s * INPUT_DIM;
      for (var j = 0; j < HIDDEN_DIM; j++) {
        var sum = b1[j];
        var wOff = j * INPUT_DIM;
        for (var i = 0; i < INPUT_DIM; i++) {
          sum += w1[wOff + i] * xFlat[xOff + i];
        }
        h[j] = sum > 0.0 ? sum : 0.0;
      }
      var bestClass = 0;
      var bestVal = -Infinity;
      for (var c = 0; c < OUTPUT_DIM; c++) {
        var oSum = b2[c];
        var oOff = c * HIDDEN_DIM;
        for (var j2 = 0; j2 < HIDDEN_DIM; j2++) {
          oSum += w2[oOff + j2] * h[j2];
        }
        if (oSum > bestVal) {
          bestVal = oSum;
          bestClass = c;
        }
      }
      preds[s] = bestClass;
      if (bestClass === yArr[s]) correct++;
    }

    return {
      preds: preds,
      correct: correct,
      acc: correct / nSamples,
    };
  }

  function weightDistance(netA, netB) {
    var distSq = 0.0;
    var moveSq = 0.0;
    var w0 = netA.w0;
    var off = 0;

    for (var i = 0; i < netA.w1.length; i++, off++) {
      var d = netB.w1[i] - netA.w1[i];
      var m = netA.w1[i] - w0[off];
      distSq += d * d;
      moveSq += m * m;
    }
    for (var j = 0; j < netA.b1.length; j++, off++) {
      var db1 = netB.b1[j] - netA.b1[j];
      var mb1 = netA.b1[j] - w0[off];
      distSq += db1 * db1;
      moveSq += mb1 * mb1;
    }
    for (var k = 0; k < netA.w2.length; k++, off++) {
      var d2 = netB.w2[k] - netA.w2[k];
      var m2 = netA.w2[k] - w0[off];
      distSq += d2 * d2;
      moveSq += m2 * m2;
    }
    for (var mIdx = 0; mIdx < netA.b2.length; mIdx++, off++) {
      var db2 = netB.b2[mIdx] - netA.b2[mIdx];
      var mb2 = netA.b2[mIdx] - w0[off];
      distSq += db2 * db2;
      moveSq += mb2 * mb2;
    }

    var dist = Math.sqrt(distSq);
    var baseMove = Math.sqrt(moveSq);
    var relDist = baseMove > 0.0 ? dist / baseMove : 0.0;
    return { dist: dist, baseMove: baseMove, relDist: relDist };
  }

  function weightsBitIdentical(netA, netB) {
    var pairs = [
      [netA.w1, netB.w1],
      [netA.b1, netB.b1],
      [netA.w2, netB.w2],
      [netA.b2, netB.b2],
    ];
    for (var p = 0; p < pairs.length; p++) {
      var a = pairs[p][0];
      var b = pairs[p][1];
      for (var i = 0; i < a.length; i++) {
        if (a[i] !== b[i]) return false;
      }
    }
    return true;
  }

  function applyPerturbation(dataset, choice, photoIdx, seed) {
    if (choice === "nothing") {
      return {
        trainX: dataset.trainX,
        trainY: dataset.trainY,
        detail: { choice: "nothing", photoIdx: photoIdx },
      };
    }

    var rng = makeRng(((seed | 0) * 2654435761) ^ ((photoIdx + 1) * 40503));
    var randInt = makeRandInt(rng);

    if (choice === "pixel") {
      var trainX = new Float64Array(dataset.trainX);
      var xOff = photoIdx * INPUT_DIM;
      // Pick a pixel inside the image; prefer a lit pixel if present, else center.
      var lit = [];
      for (var p = 0; p < INPUT_DIM; p++) {
        if (dataset.trainU8[xOff + p] > 0) lit.push(p);
      }
      var pix = lit.length > 0 ? lit[randInt(lit.length)] : randInt(INPUT_DIM);
      var oldVal = dataset.trainU8[xOff + pix];
      var delta = oldVal === 0 ? 1 : oldVal === 255 ? -1 : randInt(2) === 1 ? 1 : -1;
      var newVal = oldVal + delta;
      trainX[xOff + pix] = newVal / 255.0;
      return {
        trainX: trainX,
        trainY: dataset.trainY,
        detail: {
          choice: "pixel",
          photoIdx: photoIdx,
          pixel: pix,
          row: Math.floor(pix / dataset.size),
          col: pix % dataset.size,
          oldVal: oldVal,
          newVal: newVal,
        },
      };
    }

    if (choice === "replace") {
      var trainX2 = new Float64Array(dataset.trainX);
      var trainY2 = new Uint8Array(dataset.trainY);
      var donor = randInt(dataset.nTrain - 1);
      if (donor >= photoIdx) donor += 1;
      var dstOff = photoIdx * INPUT_DIM;
      var srcOff = donor * INPUT_DIM;
      for (var i = 0; i < INPUT_DIM; i++) {
        trainX2[dstOff + i] = dataset.trainX[srcOff + i];
      }
      trainY2[photoIdx] = dataset.trainY[donor];
      return {
        trainX: trainX2,
        trainY: trainY2,
        detail: {
          choice: "replace",
          photoIdx: photoIdx,
          donorIdx: donor,
          oldLabel: dataset.trainY[photoIdx],
          newLabel: dataset.trainY[donor],
        },
      };
    }

    if (choice === "label") {
      var trainY3 = new Uint8Array(dataset.trainY);
      var oldLabel = dataset.trainY[photoIdx];
      var newLabel = randInt(9);
      if (newLabel >= oldLabel) newLabel += 1;
      trainY3[photoIdx] = newLabel;
      return {
        trainX: dataset.trainX,
        trainY: trainY3,
        detail: {
          choice: "label",
          photoIdx: photoIdx,
          oldLabel: oldLabel,
          newLabel: newLabel,
        },
      };
    }

    throw new Error("Unknown choice: " + choice);
  }

  var api = {
    INPUT_DIM: INPUT_DIM,
    HIDDEN_DIM: HIDDEN_DIM,
    OUTPUT_DIM: OUTPUT_DIM,
    TOTAL_PARAMS: TOTAL_PARAMS,
    DEFAULT_BATCH_SIZE: 16,
    DEFAULT_LR: 0.1,
    DEFAULT_MOMENTUM: 0.9,
    DEFAULT_STEPS: 800,
    makeRng: makeRng,
    decodeDataset: decodeDataset,
    makeBatches: makeBatches,
    packWeights: packWeights,
    createNetwork: createNetwork,
    cloneNetwork: cloneNetwork,
    forwardLossAndGrads: forwardLossAndGrads,
    trainStep: trainStep,
    evaluate: evaluate,
    weightDistance: weightDistance,
    weightsBitIdentical: weightsBitIdentical,
    applyPerturbation: applyPerturbation,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.TwinNet = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
