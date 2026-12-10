import React, { useState } from 'react';
import { Check, Copy, Play, Terminal } from 'lucide-react';
import {
  MECHANISTIC_TAKEAWAYS,
  MODEL_MATRIX,
  PIPELINE_STAGES,
  VERIFIED_LADDER,
} from '../data/experimentSpec';

export interface TestCaseResult {
  name: string;
  suite: string;
  status: 'passed' | 'skipped' | 'failed';
  detail: string;
}

export interface TestRunReport {
  ok: boolean;
  durationMs: number;
  summary: { total: number; passed: number; skipped: number; failed: number };
  cases: TestCaseResult[];
  rawOutput: string;
}

interface OverviewViewProps {
  fileCount: number;
  testReport: TestRunReport | null;
  runningTests: boolean;
  onRunTests: () => void;
  onInspectFile: (path: string) => void;
}

export const OverviewView: React.FC<OverviewViewProps> = ({
  fileCount,
  testReport,
  runningTests,
  onRunTests,
  onInspectFile,
}) => {
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1500);
    } catch {
      // Clipboard blocked in sandboxed iframe; ignore gracefully
    }
  };

  return (
    <div className="space-y-10">
      {/* Hero / Experiment Brief */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        <div className="lg:col-span-8 space-y-4">
          <p className="text-xs font-mono tracking-wider uppercase text-slate-500">
            Gate 3 &amp; Gate 4 Research Specification · Weight Space Labs Theta Integration
          </p>
          <h1
            className="text-3xl sm:text-4xl font-semibold tracking-tight text-slate-900 leading-tight"
            style={{ textWrap: 'balance' }}
          >
            Platonic Gauge Canonicalization &amp; Zero-Shot Skill Plasmid Transfer
          </h1>
          <p className="text-base text-slate-600 leading-relaxed max-w-3xl">
            Falsification codebase testing whether activation-space Orthogonal Procrustes alignment
            induces a universal residual-stream coordinate system for weight-space operations,
            sparse TopK residual transcoder grafting, and Theta-3B symmetry canonicalization.
          </p>
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2 pt-1 text-xs text-slate-500 font-mono tabular-nums">
            <span>{fileCount} repository files</span>
            <span aria-hidden="true">·</span>
            <span>Target hardware: 1x GPU (16–24 GB VRAM)</span>
            <span aria-hidden="true">·</span>
            <span>600 train / 200 val SQuAD anchors</span>
          </div>
        </div>

        {/* Live Repository Verification Panel */}
        <div className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-5 space-y-4">
          <div className="flex items-center justify-between gap-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Repository Verification</h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Live Python unittest suite over local workspace
              </p>
            </div>
            <button
              type="button"
              onClick={onRunTests}
              disabled={runningTests}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Play className="w-3.5 h-3.5" aria-hidden="true" />
              {runningTests ? 'Running...' : 'Run Tests'}
            </button>
          </div>

          {testReport ? (
            <div className="space-y-3 pt-2 border-t border-slate-100">
              <div className="grid grid-cols-3 gap-3">
                <div>
                  <div className="text-xs text-slate-500">Passed</div>
                  <div className="text-2xl font-mono font-semibold text-emerald-700 tabular-nums">
                    {testReport.summary.passed}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-slate-500">Skipped</div>
                  <div className="text-2xl font-mono font-semibold text-amber-700 tabular-nums">
                    {testReport.summary.skipped}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-slate-500">Failed</div>
                  <div className="text-2xl font-mono font-semibold text-slate-900 tabular-nums">
                    {testReport.summary.failed}
                  </div>
                </div>
              </div>
              <p className="text-xs text-slate-600 leading-relaxed">
                Completed in <span className="font-mono tabular-nums">{testReport.durationMs} ms</span>.
                PyTorch-dependent tests skip automatically when run without a GPU/PyTorch environment
                and execute automatically on Kaggle GPU.
              </p>
            </div>
          ) : (
            <p className="text-xs text-slate-500 pt-2 border-t border-slate-100">
              Run the suite to verify AST imports, RMSNorm + O(d) invariance math, dataset leakage
              checks, kill-gate boundaries, and Kaggle bundle integrity.
            </p>
          )}
        </div>
      </section>

      {/* Empirical Thesis Log: Verified Generalization Ladder */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-lg font-semibold text-slate-900">
            00. Thesis Log: Verified Generalization Ladder
          </h2>
          <span className="text-xs font-mono text-emerald-700">
            All 3 tiers cleared · Theta T1 + T2 unlocked
          </span>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg overflow-x-auto">
          <table className="w-full text-left border-collapse text-sm">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-500">
                <th className="py-3 px-4 whitespace-nowrap">Axis / Tier</th>
                <th className="py-3 px-4 whitespace-nowrap">Model Pair &amp; Window</th>
                <th className="py-3 px-4 whitespace-nowrap">Gate 3 Alignment</th>
                <th className="py-3 px-4 whitespace-nowrap">Host Base → Oracle</th>
                <th className="py-3 px-4 whitespace-nowrap">Zero-Label AlphaEdit</th>
                <th className="py-3 px-4 whitespace-nowrap">Collateral (ΔPPL / Spurious)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {VERIFIED_LADDER.map((row) => (
                <tr key={row.tier} className="hover:bg-slate-50/70 transition-colors">
                  <td className="py-3.5 px-4 align-top">
                    <div className="font-semibold text-slate-900 whitespace-nowrap">{row.tier}</div>
                    <div className="text-xs text-slate-500 mt-0.5">{row.axis}</div>
                  </td>
                  <td className="py-3.5 px-4 font-mono text-xs text-slate-700 align-top">
                    <div>{row.modelPair}</div>
                    <div className="text-slate-500 mt-0.5">{row.window}</div>
                  </td>
                  <td className="py-3.5 px-4 font-mono text-xs text-slate-700 align-top">
                    {row.gate3Alignment}
                  </td>
                  <td className="py-3.5 px-4 font-mono text-xs text-slate-800 align-top">
                    {row.baseToOracle}
                  </td>
                  <td className="py-3.5 px-4 font-mono text-xs font-semibold text-emerald-800 align-top">
                    {row.alphaEdit}
                  </td>
                  <td className="py-3.5 px-4 font-mono text-xs text-slate-600 align-top">
                    {row.collateral}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <p className="text-xs text-slate-500 leading-relaxed">
          *Tier 1B used <code className="font-mono">step69369-seed-default</code> on both models
          (raw <code className="font-mono">lm_head</code> cos 0.2239); run a{' '}
          <code className="font-mono">dclm@default → c4@large-aux-2</code> control before paper finalization.
        </p>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {MECHANISTIC_TAKEAWAYS.map((item) => (
            <div key={item.title} className="bg-white border border-slate-200 rounded-lg p-4 space-y-1.5">
              <h3 className="text-xs font-semibold text-slate-900">{item.title}</h3>
              <p className="text-xs text-slate-600 leading-relaxed">{item.detail}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Experimental Model Matrix */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-lg font-semibold text-slate-900">01. Experimental Model Matrix</h2>
          <span className="text-xs text-slate-500">
            Execute in strict order: pass Tier 0 invariance before touching Tier 2
          </span>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg overflow-x-auto">
          <table className="w-full text-left border-collapse text-sm">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-500">
                <th className="py-3 px-4 whitespace-nowrap">Tier</th>
                <th className="py-3 px-4 whitespace-nowrap">Model A (Donor)</th>
                <th className="py-3 px-4 whitespace-nowrap">Model B (Host)</th>
                <th className="py-3 px-4">Architecture &amp; Norm</th>
                <th className="py-3 px-4">Pass Requirement</th>
                <th className="py-3 px-4 whitespace-nowrap">Config</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {MODEL_MATRIX.map((row) => (
                <tr key={row.tier} className="hover:bg-slate-50/70 transition-colors">
                  <td className="py-3.5 px-4 font-medium text-slate-900 whitespace-nowrap align-top">
                    {row.tier}
                  </td>
                  <td className="py-3.5 px-4 font-mono text-xs text-slate-700 align-top">
                    {row.donor}
                  </td>
                  <td className="py-3.5 px-4 font-mono text-xs text-slate-700 align-top">
                    {row.host}
                  </td>
                  <td className="py-3.5 px-4 text-xs text-slate-600 align-top">
                    {row.architecture}
                  </td>
                  <td className="py-3.5 px-4 text-xs text-slate-700 leading-relaxed align-top">
                    {row.passRequirement}
                  </td>
                  <td className="py-3.5 px-4 align-top whitespace-nowrap">
                    <button
                      type="button"
                      onClick={() => onInspectFile(row.configFile)}
                      className="text-xs font-mono text-blue-600 hover:text-blue-800 underline underline-offset-2 cursor-pointer"
                    >
                      {row.configFile.replace('configs/', '')}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* 5-Stage Execution Runbook */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-lg font-semibold text-slate-900">02. Five-Stage Execution Runbook</h2>
          <button
            type="button"
            onClick={() => onInspectFile('scripts/run_pipeline.sh')}
            className="text-xs font-mono text-blue-600 hover:text-blue-800 underline underline-offset-2 cursor-pointer"
          >
            Inspect scripts/run_pipeline.sh
          </button>
        </div>

        <div className="divide-y divide-slate-200 bg-white border border-slate-200 rounded-lg">
          {PIPELINE_STAGES.map((stage) => (
            <div key={stage.index} className="p-5 grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
              <div className="lg:col-span-5 space-y-1.5">
                <div className="flex items-center gap-2 text-xs font-mono text-slate-500">
                  <span>Stage {stage.index}</span>
                  <span aria-hidden="true">·</span>
                  <span>{stage.runtime}</span>
                </div>
                <h3 className="text-sm font-semibold text-slate-900">{stage.title}</h3>
                <p className="text-xs text-slate-600 leading-relaxed">{stage.summary}</p>
                <button
                  type="button"
                  onClick={() => onInspectFile(stage.script)}
                  className="inline-flex items-center gap-1 text-xs font-mono text-blue-600 hover:text-blue-800 pt-1 cursor-pointer"
                >
                  <Terminal className="w-3.5 h-3.5" aria-hidden="true" />
                  Open {stage.script}
                </button>
              </div>
              <div className="lg:col-span-7 relative">
                <pre className="bg-slate-900 text-slate-100 rounded-md p-3.5 pr-12 text-xs font-mono overflow-x-auto leading-relaxed">
                  <code>{stage.command}</code>
                </pre>
                <button
                  type="button"
                  onClick={() => handleCopy(stage.index, stage.command)}
                  aria-label={`Copy command for stage ${stage.index}`}
                  className="absolute top-2.5 right-2.5 p-1.5 rounded bg-slate-800 text-slate-300 hover:text-white hover:bg-slate-700 transition-colors cursor-pointer"
                >
                  {copiedId === stage.index ? (
                    <Check className="w-3.5 h-3.5 text-emerald-400" aria-hidden="true" />
                  ) : (
                    <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                  )}
                </button>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Expandable Test Case Log if tests ran */}
      {testReport && testReport.cases.length > 0 && (
        <section className="space-y-3">
          <h2 className="text-lg font-semibold text-slate-900">03. Latest Verification Breakdown</h2>
          <div className="bg-white border border-slate-200 rounded-lg overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs font-mono">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-slate-500">
                  <th className="py-2.5 px-4">Test Case</th>
                  <th className="py-2.5 px-4">Suite</th>
                  <th className="py-2.5 px-4 whitespace-nowrap">Result</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {testReport.cases.map((tc) => (
                  <tr key={`${tc.suite}.${tc.name}`}>
                    <td className="py-2 px-4 text-slate-800">{tc.name}</td>
                    <td className="py-2 px-4 text-slate-500">{tc.suite}</td>
                    <td className="py-2 px-4 whitespace-nowrap">
                      <span
                        className={
                          tc.status === 'passed'
                            ? 'text-emerald-700 font-medium'
                            : tc.status === 'skipped'
                              ? 'text-amber-700'
                              : 'text-rose-700 font-semibold'
                        }
                      >
                        {tc.status === 'passed'
                          ? 'PASS'
                          : tc.status === 'skipped'
                            ? `SKIP (${tc.detail.replace(/^skipped\s*/i, '')})`
                            : 'FAIL'}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
};
