import React, { useState } from 'react';
import { Check, Copy, Terminal } from 'lucide-react';

interface ThetaBridgeViewProps {
  onInspectFile: (path: string) => void;
}

export const ThetaBridgeView: React.FC<ThetaBridgeViewProps> = ({ onInspectFile }) => {
  const [dLatent, setDLatent] = useState<number>(1024);
  const [nLayers, setNLayers] = useState<number>(13);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const dModel = 2048;
  const paramsPerPlasmid = 2 * dModel * dLatent + dLatent + dModel;
  const totalPlasmidParams = paramsPerPlasmid * nLayers;
  const thetaWindowWeights = 524288; // 2048 tokens * 256 weights/slice
  const windowsPerLayer = paramsPerPlasmid / thetaWindowWeights;

  const cmdSym = `python3 -m scripts.run_theta_t1_t2 \\\n  --theta_model weightspacelabs/theta-3B \\\n  --fallback_theta_model weightspacelabs/theta-1B \\\n  --run_t1 --run_t2 \\\n  --svd_rank 32 \\\n  --out_dir results/theta_t1_t2`;

  const cmdRoundtrip = `python3 -m scripts.submit_kaggle \\\n  --username <kaggle_user> \\\n  --tier theta_t1_t2 \\\n  --run_theta`;

  const copyText = async (key: string, val: string) => {
    try {
      await navigator.clipboard.writeText(val);
      setCopiedKey(key);
      setTimeout(() => setCopiedKey((prev) => (prev === key ? null : prev)), 1500);
    } catch {
      // Ignore clipboard errors
    }
  };

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-semibold text-slate-900">Weight Space Labs Theta Bridge (T1 + T2)</h1>
        <p className="text-sm text-slate-600 mt-1 max-w-3xl">
          Two falsification experiments built on <code className="font-mono text-xs">wsl-theta</code>{' '}
          (<code className="font-mono text-xs">weightspacelabs/theta-3B</code> with automatic{' '}
          <code className="font-mono text-xs">theta-1B</code> T4 VRAM fallback), strictly separating LLM
          harvesting from Theta inference so 2× T4 15 GB cards stay cleanly inside VRAM limits.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Experiment T1: Outer-Gauge Canonicalization */}
        <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
          <div className="space-y-1">
            <div className="text-xs font-mono text-slate-500">Experiment T1 · Theta Section 2.2</div>
            <h2 className="text-lg font-semibold text-slate-900">
              Outer-Gauge Canonicalization (embed_tokens &amp; lm_head)
            </h2>
          </div>

          <p className="text-sm text-slate-600 leading-relaxed">
            Encodes matched <code className="font-mono text-xs">DataDecide-dclm-1B</code>{' '}
            <code className="font-mono text-xs">seed-default</code> vs.{' '}
            <code className="font-mono text-xs">seed-large-aux-2</code> slices before and after
            rotating Seed A into Seed B&apos;s frame via activation-fitted{' '}
            <code className="font-mono text-xs">R_emb</code> and{' '}
            <code className="font-mono text-xs">R_15</code> (zero internal neuron permutation ambiguity).
          </p>

          <dl className="grid grid-cols-2 gap-4 pt-2 border-t border-slate-100 text-xs">
            <div>
              <dt className="text-slate-500">Measured Signals</dt>
              <dd className="text-slate-800 mt-1">
                128-d latent cosine &amp; L2, recon MSE, decoded top-1 vocab retrieval, and z_0.5 midpoint WikiText-2 PPL on frozen Seed B.
              </dd>
            </div>
            <div>
              <dt className="text-slate-500">Falsification Criterion</dt>
              <dd className="text-slate-800 mt-1">
                Directly measures whether Theta&apos;s 50k-model pretraining absorbed O(d) gauge symmetry or if Plato&apos;s Key unlocks cross-seed alignment.
              </dd>
            </div>
          </dl>

          <div className="relative pt-1">
            <pre className="bg-slate-900 text-slate-100 rounded-md p-3.5 pr-12 text-xs font-mono overflow-x-auto leading-relaxed">
              <code>{cmdSym}</code>
            </pre>
            <button
              type="button"
              onClick={() => copyText('sym', cmdSym)}
              aria-label="Copy Theta T1 + T2 runner command"
              className="absolute top-3.5 right-2.5 p-1.5 rounded bg-slate-800 text-slate-300 hover:text-white cursor-pointer"
            >
              {copiedKey === 'sym' ? (
                <Check className="w-3.5 h-3.5 text-emerald-400" aria-hidden="true" />
              ) : (
                <Copy className="w-3.5 h-3.5" aria-hidden="true" />
              )}
            </button>
          </div>

          <button
            type="button"
            onClick={() => onInspectFile('scripts/run_theta_t1_t2.py')}
            className="inline-flex items-center gap-1.5 text-xs font-mono text-blue-600 hover:text-blue-800 cursor-pointer"
          >
            <Terminal className="w-3.5 h-3.5" aria-hidden="true" />
            Inspect scripts/run_theta_t1_t2.py
          </button>
        </section>

        {/* Experiment T2: Latent Skill-Cassette Roundtrip & Composition */}
        <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
          <div className="space-y-1">
            <div className="text-xs font-mono text-slate-500">Experiment T2 · AI CRISPR Loop</div>
            <h2 className="text-lg font-semibold text-slate-900">
              Latent Skill-Cassette Roundtrip &amp; Composition
            </h2>
          </div>

          <p className="text-sm text-slate-600 leading-relaxed">
            Passes verified permanent AlphaEdit updates (<code className="font-mono text-xs">ΔW_ff_out</code>{' '}
            and compact zero-padding rank-32 SVD cassettes) from Tier 1A (<code className="font-mono text-xs">[ZORVIX]</code>,{' '}
            <code className="font-mono text-xs">[KALDOR]</code>) and Tier 2 (<code className="font-mono text-xs">TinyLlama L18–21</code>)
            through Theta, then compares latent composition vs. direct weight sum vs. joint null-space AlphaEdit.
          </p>

          <dl className="grid grid-cols-2 gap-4 pt-2 border-t border-slate-100 text-xs">
            <div>
              <dt className="text-slate-500">Composition Controls (Tier 1A)</dt>
              <dd className="text-slate-800 mt-1">
                (a) ΔW_Z + ΔW_K direct sum, (b) D_θ(β₁ z_Z + β₂ z_K) latent sum/interp, (c) joint AlphaEdit with K_Z null-space protection.
              </dd>
            </div>
            <div>
              <dt className="text-slate-500">Rigorous Kill-Gate</dt>
              <dd className="text-slate-800 mt-1">
                Positive signal only if latent composition matches/beats direct weight sum on the [ZORVIX]/[KALDOR] Pareto frontier without losing &gt;50% of unencoded gain.
              </dd>
            </div>
          </dl>

          <div className="relative pt-1">
            <pre className="bg-slate-900 text-slate-100 rounded-md p-3.5 pr-12 text-xs font-mono overflow-x-auto leading-relaxed">
              <code>{cmdRoundtrip}</code>
            </pre>
            <button
              type="button"
              onClick={() => copyText('rt', cmdRoundtrip)}
              aria-label="Copy Kaggle Theta T1 + T2 push command"
              className="absolute top-3.5 right-2.5 p-1.5 rounded bg-slate-800 text-slate-300 hover:text-white cursor-pointer"
            >
              {copiedKey === 'rt' ? (
                <Check className="w-3.5 h-3.5 text-emerald-400" aria-hidden="true" />
              ) : (
                <Copy className="w-3.5 h-3.5" aria-hidden="true" />
              )}
            </button>
          </div>

          <button
            type="button"
            onClick={() => onInspectFile('src/theta_bridge.py')}
            className="inline-flex items-center gap-1.5 text-xs font-mono text-blue-600 hover:text-blue-800 cursor-pointer"
          >
            <Terminal className="w-3.5 h-3.5" aria-hidden="true" />
            Inspect src/theta_bridge.py
          </button>
        </section>
      </div>

      {/* Interactive Theta Window Sizing Calculator */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-5">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-base font-semibold text-slate-900">
            Theta 524k-Weight Window Budget Calculator (d_model = 2048)
          </h2>
          <span className="text-xs font-mono text-slate-500">
            1 Theta window = 2,048 tokens × 256 weights = 524,288 weights
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <label className="block space-y-2">
            <div className="flex justify-between text-xs">
              <span className="font-medium text-slate-700">Plasmid Latent Width (d_latent)</span>
              <span className="font-mono tabular-nums text-slate-900">{dLatent}</span>
            </div>
            <input
              type="range"
              min={128}
              max={2048}
              step={128}
              value={dLatent}
              onChange={(e) => setDLatent(Number(e.target.value))}
              className="w-full accent-blue-600"
            />
          </label>

          <label className="block space-y-2">
            <div className="flex justify-between text-xs">
              <span className="font-medium text-slate-700">Target Grafted Layers</span>
              <span className="font-mono tabular-nums text-slate-900">{nLayers} layers</span>
            </div>
            <input
              type="range"
              min={1}
              max={24}
              step={1}
              value={nLayers}
              onChange={(e) => setNLayers(Number(e.target.value))}
              className="w-full accent-blue-600"
            />
          </label>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 pt-2 border-t border-slate-100">
          <div>
            <div className="text-xs text-slate-500">Weights per Layer Plasmid</div>
            <div className="text-2xl font-mono font-semibold text-slate-900 tabular-nums mt-1">
              {(paramsPerPlasmid / 1e6).toFixed(2)}M
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Theta Windows / Layer</div>
            <div className="text-2xl font-mono font-semibold text-blue-700 tabular-nums mt-1">
              {windowsPerLayer.toFixed(2)}×
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Total Bank Parameters</div>
            <div className="text-2xl font-mono font-semibold text-slate-900 tabular-nums mt-1">
              {(totalPlasmidParams / 1e6).toFixed(2)}M
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};
