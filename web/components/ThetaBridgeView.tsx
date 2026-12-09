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

  const cmdSym = `python3 -m scripts.run_theta_gate3_symmetry \\\n  --model_a HuggingFaceTB/SmolLM2-1.7B \\\n  --model_b TinyLlama/TinyLlama_v1.1 \\\n  --gate3_dir artifacts/gate3_smol_tiny \\\n  --theta_model weightspacelabs/theta-3B \\\n  --out_dir results/theta_gate3_symmetry`;

  const cmdRoundtrip = `python3 -m scripts.run_theta_plasmid_roundtrip \\\n  --plasmid_dir_a artifacts/plasmids_smol \\\n  --plasmid_dir_b artifacts/plasmids_smol_kaldor \\\n  --theta_model weightspacelabs/theta-3B \\\n  --host_model HuggingFaceTB/SmolLM2-1.7B \\\n  --out_dir results/theta_plasmid_roundtrip`;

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
        <h1 className="text-2xl font-semibold text-slate-900">Weight Space Labs Theta Bridge</h1>
        <p className="text-sm text-slate-600 mt-1 max-w-3xl">
          Two falsification experiments built on <code className="font-mono text-xs">wsl-theta</code>{' '}
          (<code className="font-mono text-xs">WeightSpacePipeline.from_pretrained("weightspacelabs/theta-3B")</code>)
          with LAPE positional encoding and 512-d AdaLN text description conditioning.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Experiment A: Section 2.2 Symmetry Test */}
        <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
          <div className="space-y-1">
            <div className="text-xs font-mono text-slate-500">Gate 3 × Theta Section 2.2</div>
            <h2 className="text-lg font-semibold text-slate-900">
              Does Global O(d) Canonicalization Collapse Theta Latent Distance?
            </h2>
          </div>

          <p className="text-sm text-slate-600 leading-relaxed">
            Theta deliberately omits permutation and rotational equivariance, betting that internet-scale
            pretraining over 50k checkpoints absorbs weight symmetries. This test encodes two
            independently trained RMSNorm models before and after applying Gate 3's exact RMSNorm
            folding and global rotation <code className="font-mono text-xs">R^T</code> to Model B.
          </p>

          <dl className="grid grid-cols-2 gap-4 pt-2 border-t border-slate-100 text-xs">
            <div>
              <dt className="text-slate-500">Measured Signals</dt>
              <dd className="text-slate-800 mt-1">Latent L2 &amp; cosine distance, reconstruction MSE, linear latent interpolation PPL</dd>
            </div>
            <div>
              <dt className="text-slate-500">Falsification Criterion</dt>
              <dd className="text-slate-800 mt-1">
                If rotating B collapses latent distance (&gt;5% L2 drop), Plato's Key solves a symmetry barrier Theta did not absorb.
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
              aria-label="Copy Theta Section 2.2 symmetry test command"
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
            onClick={() => onInspectFile('scripts/run_theta_gate3_symmetry.py')}
            className="inline-flex items-center gap-1.5 text-xs font-mono text-blue-600 hover:text-blue-800 cursor-pointer"
          >
            <Terminal className="w-3.5 h-3.5" aria-hidden="true" />
            Inspect scripts/run_theta_gate3_symmetry.py
          </button>
        </section>

        {/* Experiment B: Upgraded Gate 1 */}
        <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
          <div className="space-y-1">
            <div className="text-xs font-mono text-slate-500">Upgraded Gate 1</div>
            <h2 className="text-lg font-semibold text-slate-900">
              Theta-3B Plasmid Roundtrip &amp; AdaLN Text-Conditioned Interpolation
            </h2>
          </div>

          <p className="text-sm text-slate-600 leading-relaxed">
            Before training any custom LoRA-VAE, pass Gate 4 <code className="font-mono text-xs">TopKResidualPlasmid</code>{' '}
            modules directly through Theta-3B with LAPE and AdaLN task descriptions. Measures roundtrip
            functional R² survival and tests steering between Plasmid 1 (<code className="font-mono text-xs">[ZORVIX]</code>)
            and Plasmid 2 (<code className="font-mono text-xs">[KALDOR]</code>).
          </p>

          <dl className="grid grid-cols-2 gap-4 pt-2 border-t border-slate-100 text-xs">
            <div>
              <dt className="text-slate-500">AdaLN Conditioning Check</dt>
              <dd className="text-slate-800 mt-1">Decodes z_A under description_B and sweeps lambda in [0.0, 0.25, 0.5, 0.75, 1.0].</dd>
            </div>
            <div>
              <dt className="text-slate-500">Implementation Module</dt>
              <dd className="text-slate-800 mt-1">
                <button
                  type="button"
                  onClick={() => onInspectFile('src/theta_bridge.py')}
                  className="font-mono text-blue-600 hover:underline cursor-pointer"
                >
                  src/theta_bridge.py
                </button>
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
              aria-label="Copy Theta plasmid roundtrip command"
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
            onClick={() => onInspectFile('scripts/run_theta_plasmid_roundtrip.py')}
            className="inline-flex items-center gap-1.5 text-xs font-mono text-blue-600 hover:text-blue-800 cursor-pointer"
          >
            <Terminal className="w-3.5 h-3.5" aria-hidden="true" />
            Inspect scripts/run_theta_plasmid_roundtrip.py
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
