import test from 'node:test';
import assert from 'node:assert/strict';
import {
  evaluateGate3Verdict,
  evaluateGate4Verdict,
  synthesizeAlphaSweep,
  synthesizeGate3LayerCurve,
} from './killGates';

test('Gate 3 triggers HARD_KILL_BUG when Tier 0 invariance exceeds 1e-3', () => {
  const verdict = evaluateGate3Verdict({
    middle60GlobalCos: 0.95,
    meanLocalCos: 0.99,
    meanDrift: 0.02,
    tier0MaxLogitDiff: 2.5e-3,
    lmcBarrierDropPct: 40,
    spikeConcentrated: false,
  });
  assert.equal(verdict.status, 'HARD_KILL_BUG');
});

test('Gate 3 distinguishes breakthrough, piecewise block, and hard kill', () => {
  const bt = evaluateGate3Verdict({
    middle60GlobalCos: 0.84,
    meanLocalCos: 0.92,
    meanDrift: 0.09,
    tier0MaxLogitDiff: 2e-5,
    lmcBarrierDropPct: 24,
    spikeConcentrated: false,
  });
  assert.equal(bt.status, 'BREAKTHROUGH_GLOBAL_R_HOLDS');

  const pw = evaluateGate3Verdict({
    middle60GlobalCos: 0.61,
    meanLocalCos: 0.88,
    meanDrift: 0.21,
    tier0MaxLogitDiff: 2e-5,
    lmcBarrierDropPct: 10,
    spikeConcentrated: true,
  });
  assert.equal(pw.status, 'PIECEWISE_BLOCK_SIGNAL');

  const kill = evaluateGate3Verdict({
    middle60GlobalCos: 0.32,
    meanLocalCos: 0.89,
    meanDrift: 0.48,
    tier0MaxLogitDiff: 2e-5,
    lmcBarrierDropPct: 0,
    spikeConcentrated: false,
  });
  assert.equal(kill.status, 'HARD_KILL_GLOBAL_R_FAILS');
});

test('Gate 3 curve synthesizer produces exact layer count and bounded values', () => {
  const rows = synthesizeGate3LayerCurve(
    {
      middle60GlobalCos: 0.72,
      meanLocalCos: 0.89,
      meanDrift: 0.16,
      tier0MaxLogitDiff: 1e-5,
      lmcBarrierDropPct: 12,
      spikeConcentrated: true,
    },
    24
  );
  assert.equal(rows.length, 24);
  assert.equal(rows[0].drift, 0);
  assert.ok(rows[4].drift > rows[8].drift);
});

test('Gate 4 verdict engine enforces Tier 0 parity and Tier 2 kill-gates', () => {
  const sweepT0 = synthesizeAlphaSweep(0.25, 0.995, 11.2, 1.1);
  const v0 = evaluateGate4Verdict('tier0_twin', 0.25, 0.25, 1.0, sweepT0);
  assert.equal(v0.status, 'BREAKTHROUGH_TIER0_PARITY');

  const sweepT2Bt = synthesizeAlphaSweep(0.25, 0.62, 12.4, 5.2);
  const v2Bt = evaluateGate4Verdict('tier2_cross_model', 0.25, 0.25, 0.95, sweepT2Bt);
  assert.equal(v2Bt.status, 'BREAKTHROUGH_ZERO_SHOT_TRANSFER');

  const sweepT2Kill = synthesizeAlphaSweep(0.25, 0.31, 12.4, 28.0);
  const v2Kill = evaluateGate4Verdict('tier2_cross_model', 0.25, 0.25, 0.95, sweepT2Kill);
  assert.equal(v2Kill.status, 'HARD_KILL_ZERO_SHOT_WRITEBACK_BARRIER');
});
