import React, { useMemo, useState } from 'react';
import {
  evaluateGate3Verdict,
  evaluateGate4Verdict,
  synthesizeAlphaSweep,
  synthesizeGate3LayerCurve,
} from '../utils/killGates';

type GateTab = 'gate3' | 'gate4';

const TONE_CLASSES: Record<string, string> = {
  emerald: 'bg-emerald-50 border-emerald-200 text-emerald-900',
  amber: 'bg-amber-50 border-amber-200 text-amber-900',
  rose: 'bg-rose-50 border-rose-200 text-rose-900',
  slate: 'bg-slate-100 border-slate-200 text-slate-900',
};

export const KillGateLabView: React.FC = () => {
  const [activeGate, setActiveGate] = useState<GateTab>('gate3');

  // Gate 3 calibration controls
  const [midGlobalCos, setMidGlobalCos] = useState(0.64);
  const [meanLocalCos, setMeanLocalCos] = useState(0.89);
  const [meanDrift, setMeanDrift] = useState(0.19);
  const [lmcDrop, setLmcDrop] = useState(14);
  const [tier0LogitErrExp, setTier0LogitErrExp] = useState(-5);
  const [spikeConcentrated, setSpikeConcentrated] = useState(true);
  const [hoveredLayer, setHoveredLayer] = useState<number | null>(null);

  // Gate 4 calibration controls
  const [g4Tier, setG4Tier] = useState<'tier0_twin' | 'tier2_cross_model'>('tier2_cross_model');
  const [donorBaseAcc, setDonorBaseAcc] = useState(0.25);
  const [donorLoraAcc, setDonorLoraAcc] = useState(0.96);
  const [hostBaseAcc, setHostBaseAcc] = useState(0.25);
  const [peakHostAcc, setPeakHostAcc] = useState(0.58);
  const [pplSlope, setPplSlope] = useState(6.5);
  const [hoveredAlphaIdx, setHoveredAlphaIdx] = useState<number | null>(null);

  const g3Inputs = useMemo(
    () => ({
      middle60GlobalCos: midGlobalCos,
      meanLocalCos,
      meanDrift,
      tier0MaxLogitDiff: Math.pow(10, tier0LogitErrExp),
      lmcBarrierDropPct: lmcDrop,
      spikeConcentrated,
    }),
    [midGlobalCos, meanLocalCos, meanDrift, tier0LogitErrExp, lmcDrop, spikeConcentrated]
  );

  const g3Verdict = useMemo(() => evaluateGate3Verdict(g3Inputs), [g3Inputs]);
  const g3Curve = useMemo(() => synthesizeGate3LayerCurve(g3Inputs, 24), [g3Inputs]);

  const g4Sweep = useMemo(
    () => synthesizeAlphaSweep(hostBaseAcc, peakHostAcc, 11.8, pplSlope),
    [hostBaseAcc, peakHostAcc, pplSlope]
  );
  const g4Verdict = useMemo(
    () => evaluateGate4Verdict(g4Tier, hostBaseAcc, donorBaseAcc, donorLoraAcc, g4Sweep),
    [g4Tier, hostBaseAcc, donorBaseAcc, donorLoraAcc, g4Sweep]
  );

  // Chart geometry constants
  const W = 720;
  const H = 300;
  const PAD_L = 52;
  const PAD_R = 48;
  const PAD_T = 22;
  const PAD_B = 40;
  const plotW = W - PAD_L - PAD_R;
  const plotH = H - PAD_T - PAD_B;

  const g3X = (layer: number) => PAD_L + (layer / 23) * plotW;
  const g3Y = (val: number) => PAD_T + (1 - Math.max(0, Math.min(1, val))) * plotH;

  const localPath = g3Curve
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${g3X(pt.layer).toFixed(1)} ${g3Y(pt.cosLocal).toFixed(1)}`)
    .join(' ');
  const globalPath = g3Curve
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${g3X(pt.layer).toFixed(1)} ${g3Y(pt.cosGlobal).toFixed(1)}`)
    .join(' ');
  const driftPath = g3Curve
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${g3X(pt.layer).toFixed(1)} ${g3Y(pt.drift).toFixed(1)}`)
    .join(' ');

  const g4X = (idx: number) => PAD_L + (idx / Math.max(g4Sweep.length - 1, 1)) * plotW;
  const g4YAcc = (acc: number) => PAD_T + (1 - Math.max(0, Math.min(1, acc))) * plotH;
  const maxPplAxis = Math.max(25, Math.ceil(Math.max(...g4Sweep.map((r) => r.deltaPplPct)) / 5) * 5);
  const g4YPpl = (dppl: number) => PAD_T + (1 - Math.min(dppl, maxPplAxis) / maxPplAxis) * plotH;

  const accPath = g4Sweep
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${g4X(i).toFixed(1)} ${g4YAcc(pt.accuracy).toFixed(1)}`)
    .join(' ');
  const pplPath = g4Sweep
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${g4X(i).toFixed(1)} ${g4YPpl(pt.deltaPplPct).toFixed(1)}`)
    .join(' ');

  const hoveredG3 = hoveredLayer !== null ? g3Curve[hoveredLayer] : g3Curve[12];
  const hoveredG4 = hoveredAlphaIdx !== null ? g4Sweep[hoveredAlphaIdx] : g4Sweep[4];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold text-slate-900">Kill-Gate Diagnostic Lab</h1>
          <p className="text-sm text-slate-600 mt-1">
            Interactive simulator matching <code className="font-mono text-xs">src/verdicts.py</code>{' '}
            thresholds for Gate 3 gauge canonicalization and Gate 4 zero-shot plasmid grafting.
          </p>
        </div>

        <div className="flex items-center gap-1 p-1 bg-slate-200/70 rounded-lg" role="tablist" aria-label="Kill-gate mode">
          <button
            type="button"
            role="tab"
            aria-selected={activeGate === 'gate3'}
            onClick={() => setActiveGate('gate3')}
            className={`px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activeGate === 'gate3'
                ? 'bg-white text-slate-900 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Gate 3: Global Gauge &amp; Drift
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeGate === 'gate4'}
            onClick={() => setActiveGate('gate4')}
            className={`px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activeGate === 'gate4'
                ? 'bg-white text-slate-900 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Gate 4: Alpha Sweep &amp; PPL
          </button>
        </div>
      </div>

      {activeGate === 'gate3' ? (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left Control Column */}
          <div className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-5 space-y-5">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-900">Gate 3 Diagnostics</h2>
              <div className="flex items-center gap-2 text-xs">
                <button
                  type="button"
                  onClick={() => {
                    setMidGlobalCos(0.84);
                    setMeanLocalCos(0.92);
                    setMeanDrift(0.09);
                    setLmcDrop(26);
                    setTier0LogitErrExp(-5);
                    setSpikeConcentrated(false);
                  }}
                  className="text-blue-600 hover:underline cursor-pointer"
                >
                  Breakthrough
                </button>
                <span className="text-slate-300">/</span>
                <button
                  type="button"
                  onClick={() => {
                    setMidGlobalCos(0.34);
                    setMeanLocalCos(0.88);
                    setMeanDrift(0.46);
                    setLmcDrop(0);
                    setTier0LogitErrExp(-5);
                    setSpikeConcentrated(false);
                  }}
                  className="text-blue-600 hover:underline cursor-pointer"
                >
                  Hard Kill
                </button>
              </div>
            </div>

            <div className="space-y-4">
              <label className="block space-y-1.5">
                <div className="flex justify-between text-xs">
                  <span className="text-slate-700 font-medium">Middle-60% Global R Cosine</span>
                  <span className="font-mono tabular-nums text-slate-900">{midGlobalCos.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={0.99}
                  step={0.01}
                  value={midGlobalCos}
                  onChange={(e) => setMidGlobalCos(parseFloat(e.target.value))}
                  className="w-full accent-blue-600"
                />
              </label>

              <label className="block space-y-1.5">
                <div className="flex justify-between text-xs">
                  <span className="text-slate-700 font-medium">Mean Local R_l Cosine</span>
                  <span className="font-mono tabular-nums text-slate-900">{meanLocalCos.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.3}
                  max={0.99}
                  step={0.01}
                  value={meanLocalCos}
                  onChange={(e) => setMeanLocalCos(parseFloat(e.target.value))}
                  className="w-full accent-blue-600"
                />
              </label>

              <label className="block space-y-1.5">
                <div className="flex justify-between text-xs">
                  <span className="text-slate-700 font-medium">Mean Rotational Depth Drift</span>
                  <span className="font-mono tabular-nums text-slate-900">{meanDrift.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.01}
                  max={0.7}
                  step={0.01}
                  value={meanDrift}
                  onChange={(e) => setMeanDrift(parseFloat(e.target.value))}
                  className="w-full accent-blue-600"
                />
              </label>

              <label className="block space-y-1.5">
                <div className="flex justify-between text-xs">
                  <span className="text-slate-700 font-medium">Tier 1 LMC Barrier Drop</span>
                  <span className="font-mono tabular-nums text-slate-900">{lmcDrop.toFixed(0)}%</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={50}
                  step={1}
                  value={lmcDrop}
                  onChange={(e) => setLmcDrop(parseFloat(e.target.value))}
                  className="w-full accent-blue-600"
                />
              </label>

              <label className="block space-y-1.5">
                <div className="flex justify-between text-xs">
                  <span className="text-slate-700 font-medium">Tier 0 Max Logit Diff (10^x)</span>
                  <span className="font-mono tabular-nums text-slate-900">
                    {Math.pow(10, tier0LogitErrExp).toExponential(1)}
                  </span>
                </div>
                <input
                  type="range"
                  min={-6}
                  max={-2}
                  step={0.5}
                  value={tier0LogitErrExp}
                  onChange={(e) => setTier0LogitErrExp(parseFloat(e.target.value))}
                  className="w-full accent-blue-600"
                />
              </label>

              <label className="flex items-center gap-2.5 pt-1 cursor-pointer">
                <input
                  type="checkbox"
                  checked={spikeConcentrated}
                  onChange={(e) => setSpikeConcentrated(e.target.checked)}
                  className="rounded border-slate-300 text-blue-600 focus:ring-blue-500"
                />
                <span className="text-xs text-slate-700">
                  Concentrate depth drift at phase boundaries (L4 &amp; L20)
                </span>
              </label>
            </div>
          </div>

          {/* Right Viewport */}
          <div className="lg:col-span-8 space-y-5">
            <div className={`border rounded-lg p-5 space-y-2 ${TONE_CLASSES[g3Verdict.tone]}`}>
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="text-base font-semibold">{g3Verdict.label}</h3>
                <span className="text-xs font-mono opacity-80">{g3Verdict.status}</span>
              </div>
              <p className="text-sm">{g3Verdict.recommendedNext}</p>
              <ul className="text-xs space-y-1 pt-1 opacity-90 list-disc pl-4">
                {g3Verdict.reasons.map((r) => (
                  <li key={r}>{r}</li>
                ))}
              </ul>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    Layer-Wise Procrustes Cosine &amp; Rotational Depth Drift (L=24)
                  </h3>
                  <div className="flex flex-wrap items-center gap-4 text-xs text-slate-500 mt-1">
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-3 h-0.5 bg-blue-600 inline-block" /> Global R Cosine
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <svg width="14" height="4" aria-hidden="true">
                        <line x1="0" y1="2" x2="14" y2="2" stroke="#64748b" strokeWidth="2" strokeDasharray="3 2" />
                      </svg>
                      Local R_l Cosine
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-3 h-0.5 bg-amber-600 inline-block" /> Depth Drift
                    </span>
                  </div>
                </div>
                <div className="text-xs font-mono tabular-nums text-slate-700 bg-slate-50 border border-slate-200 rounded px-2.5 py-1.5">
                  L{hoveredG3.layer.toString().padStart(2, '0')} · global={hoveredG3.cosGlobal.toFixed(3)} ·
                  local={hoveredG3.cosLocal.toFixed(3)} · drift={hoveredG3.drift.toFixed(3)}
                </div>
              </div>

              <svg
                viewBox={`0 0 ${W} ${H}`}
                className="w-full h-auto cursor-crosshair select-none"
                role="img"
                aria-label="Gate 3 layer-wise cosine similarity and rotational depth drift chart"
                onMouseLeave={() => setHoveredLayer(null)}
              >
                {[0, 0.25, 0.5, 0.75, 1.0].map((tick) => (
                  <g key={tick}>
                    <line
                      x1={PAD_L}
                      x2={W - PAD_R}
                      y1={g3Y(tick)}
                      y2={g3Y(tick)}
                      stroke="#e2e8f0"
                      strokeWidth={1}
                    />
                    <text
                      x={PAD_L - 8}
                      y={g3Y(tick) + 4}
                      textAnchor="end"
                      className="fill-slate-400 text-[10px] font-mono"
                    >
                      {tick.toFixed(2)}
                    </text>
                  </g>
                ))}

                {/* Breakthrough threshold guide (0.75) and drift cap (0.15) */}
                <line
                  x1={PAD_L}
                  x2={W - PAD_R}
                  y1={g3Y(0.75)}
                  y2={g3Y(0.75)}
                  stroke="#059669"
                  strokeDasharray="4 4"
                  strokeWidth={1}
                />
                <text x={W - PAD_R - 4} y={g3Y(0.75) - 4} textAnchor="end" className="fill-emerald-700 text-[10px] font-mono">
                  0.75 global target
                </text>

                <path d={localPath} fill="none" stroke="#64748b" strokeWidth={1.75} strokeDasharray="5 3" />
                <path d={globalPath} fill="none" stroke="#2563eb" strokeWidth={2.25} />
                <path d={driftPath} fill="none" stroke="#d97706" strokeWidth={2} />

                {/* Interactive hover zones */}
                {g3Curve.map((pt) => (
                  <g key={pt.layer}>
                    <rect
                      x={g3X(pt.layer) - plotW / 48}
                      y={PAD_T}
                      width={plotW / 24}
                      height={plotH}
                      fill="transparent"
                      onMouseEnter={() => setHoveredLayer(pt.layer)}
                    />
                    {hoveredG3.layer === pt.layer && (
                      <>
                        <line
                          x1={g3X(pt.layer)}
                          x2={g3X(pt.layer)}
                          y1={PAD_T}
                          y2={H - PAD_B}
                          stroke="#94a3b8"
                          strokeDasharray="2 2"
                        />
                        <circle cx={g3X(pt.layer)} cy={g3Y(pt.cosGlobal)} r={4} fill="#2563eb" />
                        <circle cx={g3X(pt.layer)} cy={g3Y(pt.drift)} r={3.5} fill="#d97706" />
                      </>
                    )}
                  </g>
                ))}

                {[0, 4, 8, 12, 16, 20, 23].map((l) => (
                  <text
                    key={l}
                    x={g3X(l)}
                    y={H - 14}
                    textAnchor="middle"
                    className="fill-slate-500 text-[10px] font-mono"
                  >
                    L{l}
                  </text>
                ))}
              </svg>
            </div>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Gate 4 Left Control Column */}
          <div className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-5 space-y-5">
            <h2 className="text-sm font-semibold text-slate-900">Gate 4 Graft Parameters</h2>

            <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
              <button
                type="button"
                onClick={() => {
                  setG4Tier('tier0_twin');
                  setPeakHostAcc(0.96);
                  setPplSlope(1.2);
                }}
                className={`flex-1 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer ${
                  g4Tier === 'tier0_twin' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600'
                }`}
              >
                Tier 0 Twin
              </button>
              <button
                type="button"
                onClick={() => {
                  setG4Tier('tier2_cross_model');
                  setPeakHostAcc(0.58);
                  setPplSlope(6.5);
                }}
                className={`flex-1 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer ${
                  g4Tier === 'tier2_cross_model' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600'
                }`}
              >
                Tier 2 Cross-Model
              </button>
            </div>

            <div className="space-y-4">
              <label className="block space-y-1.5">
                <div className="flex justify-between text-xs">
                  <span className="text-slate-700 font-medium">Donor A LoRA Accuracy</span>
                  <span className="font-mono tabular-nums text-slate-900">{(donorLoraAcc * 100).toFixed(1)}%</span>
                </div>
                <input
                  type="range"
                  min={0.5}
                  max={1.0}
                  step={0.01}
                  value={donorLoraAcc}
                  onChange={(e) => setDonorLoraAcc(parseFloat(e.target.value))}
                  className="w-full accent-blue-600"
                />
              </label>

              <label className="block space-y-1.5">
                <div className="flex justify-between text-xs">
                  <span className="text-slate-700 font-medium">Host B Base Accuracy</span>
                  <span className="font-mono tabular-nums text-slate-900">{(hostBaseAcc * 100).toFixed(1)}%</span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={0.4}
                  step={0.01}
                  value={hostBaseAcc}
                  onChange={(e) => {
                    const v = parseFloat(e.target.value);
                    setHostBaseAcc(v);
                    setDonorBaseAcc(v);
                  }}
                  className="w-full accent-blue-600"
                />
              </label>

              <label className="block space-y-1.5">
                <div className="flex justify-between text-xs">
                  <span className="text-slate-700 font-medium">Zero-Shot Peak Accuracy (alpha=1.0)</span>
                  <span className="font-mono tabular-nums text-slate-900">{(peakHostAcc * 100).toFixed(1)}%</span>
                </div>
                <input
                  type="range"
                  min={0.25}
                  max={1.0}
                  step={0.01}
                  value={peakHostAcc}
                  onChange={(e) => setPeakHostAcc(parseFloat(e.target.value))}
                  className="w-full accent-blue-600"
                />
              </label>

              <label className="block space-y-1.5">
                <div className="flex justify-between text-xs">
                  <span className="text-slate-700 font-medium">WikiText-2 Delta PPL at alpha=1.0</span>
                  <span className="font-mono tabular-nums text-slate-900">+{pplSlope.toFixed(1)}%</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={35}
                  step={0.5}
                  value={pplSlope}
                  onChange={(e) => setPplSlope(parseFloat(e.target.value))}
                  className="w-full accent-blue-600"
                />
              </label>
            </div>
          </div>

          {/* Gate 4 Right Viewport */}
          <div className="lg:col-span-8 space-y-5">
            <div className={`border rounded-lg p-5 space-y-2 ${TONE_CLASSES[g4Verdict.tone]}`}>
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="text-base font-semibold">{g4Verdict.label}</h3>
                <span className="text-xs font-mono tabular-nums">
                  alpha*={g4Verdict.bestAlpha.toFixed(2)} · gain={g4Verdict.bestGainPp >= 0 ? '+' : ''}
                  {g4Verdict.bestGainPp.toFixed(1)} pp · recovery={(g4Verdict.recoveryRatio * 100).toFixed(1)}% ·
                  delta PPL={g4Verdict.deltaPplPctAtBest >= 0 ? '+' : ''}
                  {g4Verdict.deltaPplPctAtBest.toFixed(1)}%
                </span>
              </div>
              <p className="text-sm">{g4Verdict.recommendedNext}</p>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    Dual-Axis Alpha Sweep: Task Accuracy vs. WikiText-2 Delta PPL
                  </h3>
                  <div className="flex items-center gap-4 text-xs text-slate-500 mt-1">
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-3 h-0.5 bg-blue-600 inline-block" /> Task Accuracy (%)
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-3 h-0.5 bg-rose-600 inline-block" /> Delta PPL (%)
                    </span>
                  </div>
                </div>
                <div className="text-xs font-mono tabular-nums text-slate-700 bg-slate-50 border border-slate-200 rounded px-2.5 py-1.5">
                  alpha={hoveredG4.alpha.toFixed(2)} · acc={(hoveredG4.accuracy * 100).toFixed(1)}% ·
                  PPL={hoveredG4.ppl.toFixed(2)} (+{hoveredG4.deltaPplPct.toFixed(1)}%)
                </div>
              </div>

              <svg
                viewBox={`0 0 ${W} ${H}`}
                className="w-full h-auto cursor-crosshair select-none"
                role="img"
                aria-label="Gate 4 dual-axis alpha sweep chart"
                onMouseLeave={() => setHoveredAlphaIdx(null)}
              >
                {[0, 0.25, 0.5, 0.75, 1.0].map((tick) => (
                  <g key={tick}>
                    <line
                      x1={PAD_L}
                      x2={W - PAD_R}
                      y1={g4YAcc(tick)}
                      y2={g4YAcc(tick)}
                      stroke="#e2e8f0"
                      strokeWidth={1}
                    />
                    <text
                      x={PAD_L - 8}
                      y={g4YAcc(tick) + 4}
                      textAnchor="end"
                      className="fill-blue-700 text-[10px] font-mono"
                    >
                      {(tick * 100).toFixed(0)}%
                    </text>
                    <text
                      x={W - PAD_R + 8}
                      y={g4YAcc(tick) + 4}
                      textAnchor="start"
                      className="fill-rose-700 text-[10px] font-mono"
                    >
                      +{(tick * maxPplAxis).toFixed(0)}%
                    </text>
                  </g>
                ))}

                <line
                  x1={PAD_L}
                  x2={W - PAD_R}
                  y1={g4YPpl(10)}
                  y2={g4YPpl(10)}
                  stroke="#e11d48"
                  strokeDasharray="4 4"
                  strokeWidth={1}
                />
                <text x={PAD_L + 6} y={g4YPpl(10) - 5} textAnchor="start" className="fill-rose-700 text-[10px] font-mono">
                  +10% PPL cap
                </text>

                <path d={accPath} fill="none" stroke="#2563eb" strokeWidth={2.5} />
                <path d={pplPath} fill="none" stroke="#e11d48" strokeWidth={2} strokeDasharray="5 3" />

                {g4Sweep.map((pt, idx) => (
                  <g key={pt.alpha}>
                    <rect
                      x={g4X(idx) - plotW / 14}
                      y={PAD_T}
                      width={plotW / 7}
                      height={plotH}
                      fill="transparent"
                      onMouseEnter={() => setHoveredAlphaIdx(idx)}
                    />
                    <circle cx={g4X(idx)} cy={g4YAcc(pt.accuracy)} r={4} fill="#2563eb" />
                    <circle cx={g4X(idx)} cy={g4YPpl(pt.deltaPplPct)} r={3.5} fill="#e11d48" />
                    <text
                      x={g4X(idx)}
                      y={H - 14}
                      textAnchor="middle"
                      className="fill-slate-500 text-[10px] font-mono"
                    >
                      {pt.alpha.toFixed(2)}
                    </text>
                  </g>
                ))}
              </svg>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
