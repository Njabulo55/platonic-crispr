export interface Gate3Inputs {
  middle60GlobalCos: number;
  meanLocalCos: number;
  meanDrift: number;
  tier0MaxLogitDiff: number;
  lmcBarrierDropPct: number;
  spikeConcentrated: boolean;
}

export interface Gate3VerdictResult {
  status:
    | 'HARD_KILL_BUG'
    | 'BREAKTHROUGH_GLOBAL_R_HOLDS'
    | 'PIECEWISE_BLOCK_SIGNAL'
    | 'HARD_KILL_GLOBAL_R_FAILS'
    | 'INCONCLUSIVE_WEAK_ALIGNMENT';
  label: string;
  tone: 'emerald' | 'amber' | 'rose' | 'slate';
  recommendedNext: string;
  reasons: string[];
}

export interface AlphaPoint {
  alpha: number;
  accuracy: number;
  ppl: number;
  deltaPplPct: number;
}

export interface Gate4VerdictResult {
  status:
    | 'BREAKTHROUGH_TIER0_PARITY'
    | 'PASS_TIER0_CONTROL'
    | 'HARD_KILL_PIPELINE_BUG'
    | 'BREAKTHROUGH_ZERO_SHOT_TRANSFER'
    | 'PARTIAL_SIGNAL_DIAGNOSTIC_GOLD'
    | 'HARD_KILL_ZERO_SHOT_WRITEBACK_BARRIER'
    | 'MARGINAL_SIGNAL';
  label: string;
  tone: 'emerald' | 'amber' | 'rose' | 'slate';
  bestAlpha: number;
  bestAccuracy: number;
  bestGainPp: number;
  recoveryRatio: number;
  deltaPplPctAtBest: number;
  recommendedNext: string;
}

export function evaluateGate3Verdict(input: Gate3Inputs): Gate3VerdictResult {
  const {
    middle60GlobalCos,
    meanLocalCos,
    meanDrift,
    tier0MaxLogitDiff,
    lmcBarrierDropPct,
    spikeConcentrated,
  } = input;

  if (tier0MaxLogitDiff > 1e-3) {
    return {
      status: 'HARD_KILL_BUG',
      label: 'Hard Kill: Invariance Bug',
      tone: 'rose',
      recommendedNext: 'Fix RMSNorm gain folding or global rotation before running alignment.',
      reasons: [`Tier 0 max logit diff ${tier0MaxLogitDiff.toExponential(2)} exceeds 1e-3 tolerance.`],
    };
  }

  if (middle60GlobalCos > 0.75 && meanDrift < 0.15) {
    const reasons = [
      `Middle-60% global cosine ${middle60GlobalCos.toFixed(3)} exceeds 0.75 threshold.`,
      `Mean rotational depth drift ${meanDrift.toFixed(3)} stays below 0.15.`,
    ];
    if (lmcBarrierDropPct >= 20) {
      reasons.push(`Tier 1 LMC barrier drops ${lmcBarrierDropPct.toFixed(1)}% (>= 20%).`);
    }
    return {
      status: 'BREAKTHROUGH_GLOBAL_R_HOLDS',
      label: 'Breakthrough: Global R Holds',
      tone: 'emerald',
      recommendedNext: 'Proceed to Gate 4 using global R and benchmark against local affine maps.',
      reasons,
    };
  }

  if (
    (middle60GlobalCos >= 0.45 && middle60GlobalCos <= 0.75) ||
    spikeConcentrated ||
    (lmcBarrierDropPct >= 5 && lmcBarrierDropPct < 20)
  ) {
    const reasons = [
      `Global cosine ${middle60GlobalCos.toFixed(3)} vs local ${meanLocalCos.toFixed(3)}; mean drift ${meanDrift.toFixed(3)}.`,
    ];
    if (spikeConcentrated) {
      reasons.push('Depth drift concentrates at 1-2 layer phase boundaries rather than uniformly.');
    }
    return {
      status: 'PIECEWISE_BLOCK_SIGNAL',
      label: 'Piecewise Block Signal',
      tone: 'amber',
      recommendedNext: 'Fit piecewise-constant blocks (R_early, R_mid, R_late) and use per-layer affine maps in Gate 4.',
      reasons,
    };
  }

  if ((middle60GlobalCos < 0.45 && meanLocalCos > 0.8) || meanDrift > 0.35) {
    return {
      status: 'HARD_KILL_GLOBAL_R_FAILS',
      label: 'Hard Kill: Global R Fails',
      tone: 'rose',
      recommendedNext: 'Abandon single global R; switch to per-layer affine maps for Gate 4 plasmid transfer.',
      reasons: [
        `Global cosine ${middle60GlobalCos.toFixed(3)} collapses while local R_l reaches ${meanLocalCos.toFixed(3)}.`,
        `Mean rotational depth drift ${meanDrift.toFixed(3)} indicates layer-varying basis rotation.`,
      ],
    };
  }

  return {
    status: 'INCONCLUSIVE_WEAK_ALIGNMENT',
    label: 'Inconclusive Alignment',
    tone: 'slate',
    recommendedNext: 'Verify right-side padding, last-token index math, and the R^2 diagonal ridge.',
    reasons: ['Both global and local cosine similarity remain below diagnostic thresholds.'],
  };
}

export function synthesizeGate3LayerCurve(input: Gate3Inputs, nLayers = 24) {
  const rows: Array<{
    layer: number;
    cosLocal: number;
    cosGlobal: number;
    drift: number;
  }> = [];

  const clamp01 = (v: number) => Math.max(0.05, Math.min(0.995, v));

  for (let l = 0; l < nLayers; l++) {
    const depth = l / Math.max(nLayers - 1, 1);
    const edgePenalty = 0.08 * Math.pow(2 * depth - 1, 4);
    const cosLocal = clamp01(input.meanLocalCos - edgePenalty + 0.02 * Math.sin(l * 0.6));
    const cosGlobal = clamp01(input.middle60GlobalCos - 1.3 * edgePenalty + 0.025 * Math.cos(l * 0.5));

    let drift = input.meanDrift;
    if (l === 0) {
      drift = 0;
    } else if (input.spikeConcentrated) {
      const isSpike = l === 4 || l === nLayers - 4;
      drift = isSpike ? Math.min(0.85, input.meanDrift * 2.4 + 0.14) : Math.max(0.03, input.meanDrift * 0.45);
    } else {
      drift = Math.max(0.01, Math.min(0.95, input.meanDrift * (0.88 + 0.24 * Math.sin(l * 0.7))));
    }

    rows.push({
      layer: l,
      cosLocal: Number(cosLocal.toFixed(4)),
      cosGlobal: Number(cosGlobal.toFixed(4)),
      drift: Number(drift.toFixed(4)),
    });
  }
  return rows;
}

export function synthesizeAlphaSweep(
  baseAcc: number,
  peakAcc: number,
  basePpl: number,
  pplSlopeAtOne: number
): AlphaPoint[] {
  const alphas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5];
  return alphas.map((alpha) => {
    if (alpha === 0) {
      return { alpha, accuracy: Number(baseAcc.toFixed(4)), ppl: Number(basePpl.toFixed(3)), deltaPplPct: 0 };
    }
    // Smooth gain curve peaking near alpha=1.0 then tapering slightly at 1.5
    const gainProfile = Math.exp(-1.15 * Math.pow(alpha - 1.0, 2));
    const acc = Math.max(0.1, Math.min(1.0, baseAcc + (peakAcc - baseAcc) * gainProfile));
    const deltaPplPct = Math.max(0, pplSlopeAtOne * Math.pow(alpha, 1.75));
    const ppl = basePpl * (1 + deltaPplPct / 100);
    return {
      alpha,
      accuracy: Number(acc.toFixed(4)),
      ppl: Number(ppl.toFixed(3)),
      deltaPplPct: Number(deltaPplPct.toFixed(2)),
    };
  });
}

export function evaluateGate4Verdict(
  tier: 'tier0_twin' | 'tier2_cross_model',
  baseBAcc: number,
  donorABaseAcc: number,
  donorALoraAcc: number,
  sweep: AlphaPoint[]
): Gate4VerdictResult {
  const donorGain = Math.max(donorALoraAcc - donorABaseAcc, 1e-6);
  const nonzero = sweep.filter((r) => r.alpha > 0);
  const pplCap = tier === 'tier0_twin' ? 5.0 : 20.0;
  const safe = nonzero.filter((r) => r.deltaPplPct <= pplCap);
  const pool = safe.length > 0 ? safe : nonzero;
  const best = pool.reduce((acc, cur) => (cur.accuracy > acc.accuracy ? cur : acc), pool[0]);

  const bestGain = best.accuracy - baseBAcc;
  const bestGainPp = bestGain * 100;
  const recoveryRatio = bestGain / donorGain;

  if (tier === 'tier0_twin') {
    if (recoveryRatio >= 0.98 && best.deltaPplPct <= 2.0) {
      return {
        status: 'BREAKTHROUGH_TIER0_PARITY',
        label: 'Pass: Tier 0 Exact Parity',
        tone: 'emerald',
        bestAlpha: best.alpha,
        bestAccuracy: best.accuracy,
        bestGainPp: Number(bestGainPp.toFixed(2)),
        recoveryRatio: Number(recoveryRatio.toFixed(4)),
        deltaPplPctAtBest: best.deltaPplPct,
        recommendedNext: 'Control passed with >=98% parity and <=2% PPL drift. Proceed to Tier 2.',
      };
    }
    if (recoveryRatio >= 0.95 && best.deltaPplPct <= 5.0) {
      return {
        status: 'PASS_TIER0_CONTROL',
        label: 'Pass: Tier 0 Control',
        tone: 'emerald',
        bestAlpha: best.alpha,
        bestAccuracy: best.accuracy,
        bestGainPp: Number(bestGainPp.toFixed(2)),
        recoveryRatio: Number(recoveryRatio.toFixed(4)),
        deltaPplPctAtBest: best.deltaPplPct,
        recommendedNext: 'Tier 0 passed within tolerance. Proceed to Tier 2 cross-model transfer.',
      };
    }
    return {
      status: 'HARD_KILL_PIPELINE_BUG',
      label: 'Hard Kill: Pipeline Bug',
      tone: 'rose',
      bestAlpha: best.alpha,
      bestAccuracy: best.accuracy,
      bestGainPp: Number(bestGainPp.toFixed(2)),
      recoveryRatio: Number(recoveryRatio.toFixed(4)),
      deltaPplPctAtBest: best.deltaPplPct,
      recommendedNext: 'Tier 0 recovery is below 95% of Donor A gain. Debug hooks, folding, or transcoder math.',
    };
  }

  if (recoveryRatio >= 0.4 && best.deltaPplPct < 10.0 && bestGainPp >= 10.0) {
    return {
      status: 'BREAKTHROUGH_ZERO_SHOT_TRANSFER',
      label: 'Breakthrough: Zero-Shot Transfer',
      tone: 'emerald',
      bestAlpha: best.alpha,
      bestAccuracy: best.accuracy,
      bestGainPp: Number(bestGainPp.toFixed(2)),
      recoveryRatio: Number(recoveryRatio.toFixed(4)),
      deltaPplPctAtBest: best.deltaPplPct,
      recommendedNext: 'Cross-model zero-shot plasmid transfer confirmed. Run Task 4.2 fact stretch test and Theta-3B roundtrip.',
    };
  }

  if (bestGainPp >= 15.0 && best.deltaPplPct < 10.0) {
    return {
      status: 'PARTIAL_SIGNAL_DIAGNOSTIC_GOLD',
      label: 'Partial Signal: Diagnostic Gold',
      tone: 'amber',
      bestAlpha: best.alpha,
      bestAccuracy: best.accuracy,
      bestGainPp: Number(bestGainPp.toFixed(2)),
      recoveryRatio: Number(recoveryRatio.toFixed(4)),
      deltaPplPctAtBest: best.deltaPplPct,
      recommendedNext: 'Run layer ablation (drop final 3 layers) and benchmark Fast-Absorption Distillation.',
    };
  }

  const allUsefulBlowUp = nonzero.every(
    (r) => (r.accuracy - baseBAcc) * 100 < 10.0 || r.deltaPplPct > 20.0
  );
  if (bestGainPp < 10.0 || allUsefulBlowUp) {
    return {
      status: 'HARD_KILL_ZERO_SHOT_WRITEBACK_BARRIER',
      label: 'Hard Kill: Write-Back Barrier',
      tone: 'rose',
      bestAlpha: best.alpha,
      bestAccuracy: best.accuracy,
      bestGainPp: Number(bestGainPp.toFixed(2)),
      recoveryRatio: Number(recoveryRatio.toFixed(4)),
      deltaPplPctAtBest: best.deltaPplPct,
      recommendedNext: 'Trigger Mandatory Fast-Absorption Distillation Check (50-step teacher LoRA vs supervised LoRA).',
    };
  }

  return {
    status: 'MARGINAL_SIGNAL',
    label: 'Marginal Signal',
    tone: 'amber',
    bestAlpha: best.alpha,
    bestAccuracy: best.accuracy,
    bestGainPp: Number(bestGainPp.toFixed(2)),
    recoveryRatio: Number(recoveryRatio.toFixed(4)),
    deltaPplPctAtBest: best.deltaPplPct,
    recommendedNext: 'Inspect layer ablation and run the 50-step Fast-Absorption Distillation fallback.',
  };
}
