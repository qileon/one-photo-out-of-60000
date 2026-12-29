"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const rawData = require("../docs/data.js");
const TwinNet = require("../docs/net.js");

const dataset = TwinNet.decodeDataset(rawData);

test("two runs with no change are bit-identical", () => {
  const seed = 7;
  const steps = 40;
  const batchSize = TwinNet.DEFAULT_BATCH_SIZE;
  const batches = TwinNet.makeBatches(dataset.nTrain, batchSize, steps, seed);

  const netA = TwinNet.createNetwork(seed);
  const netB = TwinNet.cloneNetwork(netA);

  for (let s = 0; s < steps; s++) {
    const start = s * batchSize;
    TwinNet.trainStep(netA, dataset.trainX, dataset.trainY, batches, start, batchSize, TwinNet.DEFAULT_LR, TwinNet.DEFAULT_MOMENTUM);
    TwinNet.trainStep(netB, dataset.trainX, dataset.trainY, batches, start, batchSize, TwinNet.DEFAULT_LR, TwinNet.DEFAULT_MOMENTUM);
  }

  assert.equal(TwinNet.weightsBitIdentical(netA, netB), true);
  const dist = TwinNet.weightDistance(netA, netB);
  assert.equal(dist.dist, 0);
  assert.equal(dist.relDist, 0);
});

test("gradient check matches finite differences", () => {
  const net = TwinNet.createNetwork(123);
  const batchIndices = new Int32Array([0, 1, 2, 3]);
  const eps = 1e-6;

  TwinNet.forwardLossAndGrads(net, dataset.trainX, dataset.trainY, batchIndices, 0, 4);
  const analytic = {
    w1: new Float64Array(net.gW1),
    b1: new Float64Array(net.gB1),
    w2: new Float64Array(net.gW2),
    b2: new Float64Array(net.gB2),
  };

  function checkParam(arr, gradArr, indices, name) {
    for (const idx of indices) {
      const orig = arr[idx];
      arr[idx] = orig + eps;
      const lossPlus = TwinNet.forwardLossAndGrads(net, dataset.trainX, dataset.trainY, batchIndices, 0, 4);
      arr[idx] = orig - eps;
      const lossMinus = TwinNet.forwardLossAndGrads(net, dataset.trainX, dataset.trainY, batchIndices, 0, 4);
      arr[idx] = orig;

      const numGrad = (lossPlus - lossMinus) / (2 * eps);
      const anaGrad = gradArr[idx];
      const relErr = Math.abs(numGrad - anaGrad) / Math.max(1e-8, Math.abs(numGrad) + Math.abs(anaGrad));
      assert.ok(
        relErr < 1e-5,
        `${name}[${idx}] mismatch: analytic=${anaGrad}, numeric=${numGrad}, relErr=${relErr}`
      );
    }
  }

  checkParam(net.w1, analytic.w1, [5, 82, 410, 1205, 5003, 9100], "w1");
  checkParam(net.b1, analytic.b1, [0, 7, 19, 35, 47], "b1");
  checkParam(net.w2, analytic.w2, [0, 13, 99, 250, 479], "w2");
  checkParam(net.b2, analytic.b2, [0, 3, 6, 9], "b2");
});

test("one changed picture gives different weights", () => {
  const seed = 3;
  const steps = 60;
  const batchSize = TwinNet.DEFAULT_BATCH_SIZE;
  const batches = TwinNet.makeBatches(dataset.nTrain, batchSize, steps, seed);
  const photoIdx = batches[0];

  const pert = TwinNet.applyPerturbation(dataset, "replace", photoIdx, seed);
  const netA = TwinNet.createNetwork(seed);
  const netB = TwinNet.cloneNetwork(netA);

  for (let s = 0; s < steps; s++) {
    const start = s * batchSize;
    TwinNet.trainStep(netA, dataset.trainX, dataset.trainY, batches, start, batchSize, TwinNet.DEFAULT_LR, TwinNet.DEFAULT_MOMENTUM);
    TwinNet.trainStep(netB, pert.trainX, pert.trainY, batches, start, batchSize, TwinNet.DEFAULT_LR, TwinNet.DEFAULT_MOMENTUM);
  }

  assert.equal(TwinNet.weightsBitIdentical(netA, netB), false);
  const dist = TwinNet.weightDistance(netA, netB);
  assert.ok(dist.dist > 0, "expected positive weight distance");
});

test("trained network reaches accuracy above 80% on 1,000 test images", () => {
  const seed = 1;
  const steps = TwinNet.DEFAULT_STEPS;
  const batchSize = TwinNet.DEFAULT_BATCH_SIZE;
  const batches = TwinNet.makeBatches(dataset.nTrain, batchSize, steps, seed);
  const net = TwinNet.createNetwork(seed);

  for (let s = 0; s < steps; s++) {
    TwinNet.trainStep(
      net,
      dataset.trainX,
      dataset.trainY,
      batches,
      s * batchSize,
      batchSize,
      TwinNet.DEFAULT_LR,
      TwinNet.DEFAULT_MOMENTUM
    );
  }

  const res = TwinNet.evaluate(net, dataset.testX, dataset.testY, dataset.nTest);
  assert.ok(res.acc > 0.8, `expected accuracy > 0.80, got ${res.acc}`);
});
