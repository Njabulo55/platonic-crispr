import React, { useEffect, useState } from 'react';
import { Download, FolderOutput, Package, Play, RefreshCw } from 'lucide-react';

interface BundleResponse {
  tier: string;
  runTheta: boolean;
  bundleBytes: number;
  kernelMetadata: Record<string, unknown>;
  notebook: Record<string, unknown>;
}

interface PushResponse {
  ok: boolean;
  ref: string;
  actualSlug?: string;
  tier: string;
  runTheta: boolean;
  bundleBytes: number;
  kaggleResponse: {
    ref?: string;
    url?: string;
    versionNumber?: number;
    error?: string;
    [key: string]: unknown;
  };
}

interface StatusResponse {
  ok: boolean;
  ref: string;
  status: {
    status?: string;
    failureMessage?: string;
    [key: string]: unknown;
  } | string;
}

interface OutputFileEntry {
  fileName?: string;
  url?: string;
  totalBytes?: number;
}

interface OutputResponse {
  ok: boolean;
  ref: string;
  output: {
    files?: OutputFileEntry[];
    log?: string;
    [key: string]: unknown;
  } | string;
}

interface KaggleRunnerViewProps {
  hasKaggleCredentials: boolean;
  kaggleUsername: string | null;
}

const DEFAULT_SLUGS: Record<'tier0' | 'tier1' | 'tier2', string> = {
  tier0: 'platonic-crispr-tier0-experiment',
  tier1: 'platonic-crispr-tier1-experiment',
  tier2: 'platonic-crispr-tier2-experiment',
};

export const KaggleRunnerView: React.FC<KaggleRunnerViewProps> = ({
  hasKaggleCredentials,
  kaggleUsername,
}) => {
  const [tier, setTier] = useState<'tier0' | 'tier1' | 'tier2'>('tier0');
  const [runTheta, setRunTheta] = useState<boolean>(false);
  const [username, setUsername] = useState<string>(kaggleUsername || 'your-kaggle-username');
  const [slug, setSlug] = useState<string>(DEFAULT_SLUGS.tier0);

  const [bundling, setBundling] = useState<boolean>(false);
  const [pushing, setPushing] = useState<boolean>(false);
  const [checkingStatus, setCheckingStatus] = useState<boolean>(false);
  const [fetchingOutput, setFetchingOutput] = useState<boolean>(false);

  const [error, setError] = useState<string | null>(null);
  const [bundle, setBundle] = useState<BundleResponse | null>(null);
  const [pushResult, setPushResult] = useState<PushResponse | null>(null);
  const [statusResult, setStatusResult] = useState<StatusResponse | null>(null);
  const [outputResult, setOutputResult] = useState<OutputResponse | null>(null);

  useEffect(() => {
    if (kaggleUsername && (username === 'your-kaggle-username' || !username)) {
      setUsername(kaggleUsername);
    }
  }, [kaggleUsername, username]);

  const handleSelectTier = (nextTier: 'tier0' | 'tier1' | 'tier2') => {
    const prevDefault = DEFAULT_SLUGS[tier];
    setTier(nextTier);
    if (slug === prevDefault) {
      setSlug(DEFAULT_SLUGS[nextTier]);
    }
    if (nextTier === 'tier0') {
      setRunTheta(false);
    } else if (nextTier === 'tier2') {
      setRunTheta(true);
    }
  };

  const handleBuildBundle = async () => {
    setBundling(true);
    setError(null);
    try {
      const resp = await fetch('/api/kaggle/bundle', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ tier, runTheta, username, slug }),
      });
      if (!resp.ok) {
        const errData = await resp.json().catch(() => ({}));
        throw new Error(errData.error || `HTTP ${resp.status}`);
      }
      const data = (await resp.json()) as BundleResponse;
      setBundle(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to build Kaggle bundle');
    } finally {
      setBundling(false);
    }
  };

  const handlePushKernel = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!hasKaggleCredentials) {
      await handleBuildBundle();
      return;
    }
    setPushing(true);
    setError(null);
    try {
      const resp = await fetch('/api/kaggle/push', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ tier, runTheta, username, slug }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || !data.ok) {
        throw new Error(data.error || `Kaggle API HTTP ${resp.status}`);
      }
      const typed = data as PushResponse;
      setPushResult(typed);
      if (typed.actualSlug && typed.actualSlug !== slug) {
        setSlug(typed.actualSlug);
      }
      setStatusResult(null);
      setOutputResult(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to push kernel to Kaggle');
    } finally {
      setPushing(false);
    }
  };

  const handleCheckStatus = async () => {
    setCheckingStatus(true);
    setError(null);
    try {
      const params = new URLSearchParams({ username, slug });
      const resp = await fetch(`/api/kaggle/status?${params.toString()}`);
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.error || `Status HTTP ${resp.status}`);
      }
      setStatusResult(data as StatusResponse);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to query kernel status');
    } finally {
      setCheckingStatus(false);
    }
  };

  const handleFetchOutput = async () => {
    setFetchingOutput(true);
    setError(null);
    try {
      const params = new URLSearchParams({ username, slug });
      const resp = await fetch(`/api/kaggle/output?${params.toString()}`);
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.error || `Output HTTP ${resp.status}`);
      }
      setOutputResult(data as OutputResponse);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch kernel outputs');
    } finally {
      setFetchingOutput(false);
    }
  };

  const handleDownloadNotebook = () => {
    if (!bundle) return;
    const blob = new Blob([JSON.stringify(bundle.notebook, null, 2)], {
      type: 'application/x-ipynb+json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${slug || 'platonic-crispr'}.ipynb`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const parsedStatus =
    statusResult && typeof statusResult.status === 'object' && statusResult.status !== null
      ? statusResult.status
      : null;

  const parsedOutputFiles: OutputFileEntry[] =
    outputResult &&
    typeof outputResult.output === 'object' &&
    outputResult.output !== null &&
    Array.isArray(outputResult.output.files)
      ? outputResult.output.files
      : [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-slate-900">Kaggle GPU Runner &amp; Packager</h1>
        <p className="text-sm text-slate-600 mt-1 max-w-3xl">
          Packages the entire <code className="font-mono text-xs">platonic-crispr</code> codebase
          (configs, Python modules, scripts, and PyTorch unit tests) into a self-contained Kaggle GPU
          notebook and dispatches runs directly to Kaggle T4/P100 accelerators.
        </p>
      </div>

      {hasKaggleCredentials ? (
        <div className="bg-emerald-50 border border-emerald-200 rounded-lg p-4 text-xs text-emerald-950 leading-relaxed flex flex-wrap items-center justify-between gap-3">
          <div>
            <span className="font-semibold">Kaggle API Ready:</span> Server secrets authenticated
            {kaggleUsername ? (
              <>
                {' '}
                for account <code className="font-mono font-semibold">{kaggleUsername}</code>
              </>
            ) : null}
            . Start with <span className="font-semibold">Tier 0 Control</span> to verify FP32
            folding invariance and exact rotation recovery before launching Tier 2 cross-model transfer.
          </div>
        </div>
      ) : (
        <div className="bg-amber-50 border border-amber-200 rounded-lg p-4 text-xs text-amber-900 leading-relaxed">
          <span className="font-semibold">Local Sandbox Notice:</span> Kaggle credentials
          (<code className="font-mono">KAGGLE_USERNAME</code> / <code className="font-mono">KAGGLE_API_KEY</code>)
          are not mounted in this preview container. Generate and download the self-contained{' '}
          <code className="font-mono">.ipynb</code> below to upload directly to Kaggle.
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <form
          onSubmit={handlePushKernel}
          className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6 space-y-5"
        >
          <h2 className="text-sm font-semibold text-slate-900">Execution Configuration</h2>

          <div className="space-y-2">
            <span className="block text-xs font-medium text-slate-700">Target Experiment Tier</span>
            <div className="grid grid-cols-3 gap-1.5 p-1 bg-slate-100 rounded-md">
              {[
                { id: 'tier0', label: 'Tier 0' },
                { id: 'tier1', label: 'Tier 1' },
                { id: 'tier2', label: 'Tier 2' },
              ].map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => handleSelectTier(t.id as 'tier0' | 'tier1' | 'tier2')}
                  className={`py-1.5 text-xs font-medium rounded transition-colors cursor-pointer ${
                    tier === t.id ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600'
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>
            <p className="text-xs text-slate-500">
              {tier === 'tier0' && 'SmolLM2-1.7B rotated-twin control (FP32 invariance + exact R recovery).'}
              {tier === 'tier1' && 'OLMo-1B / DataDecide clean-room independent seed pair.'}
              {tier === 'tier2' && 'SmolLM2-1.7B donor to TinyLlama-1.1B cross-family grafting.'}
            </p>
          </div>

          <label className="block space-y-1.5">
            <span className="text-xs font-medium text-slate-700">Kaggle Username</span>
            <input
              type="text"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              className="w-full px-3 py-2 text-xs font-mono border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
          </label>

          <label className="block space-y-1.5">
            <span className="text-xs font-medium text-slate-700">Kernel Slug</span>
            <input
              type="text"
              value={slug}
              onChange={(e) => setSlug(e.target.value)}
              className="w-full px-3 py-2 text-xs font-mono border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
          </label>

          <label className="flex items-center gap-2.5 cursor-pointer">
            <input
              type="checkbox"
              checked={runTheta}
              onChange={(e) => setRunTheta(e.target.checked)}
              className="rounded border-slate-300 text-blue-600"
            />
            <span className="text-xs text-slate-700">
              Include Weight Space Labs Theta stages (<code className="font-mono">wsl-theta</code>)
            </span>
          </label>

          <div className="space-y-2.5 pt-1">
            {hasKaggleCredentials && (
              <button
                type="submit"
                disabled={pushing || bundling}
                className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 rounded-md disabled:opacity-60 transition-colors cursor-pointer"
              >
                <Play className="w-3.5 h-3.5" aria-hidden="true" />
                {pushing ? 'Pushing Kernel to Kaggle GPU...' : 'Push & Run on Kaggle GPU'}
              </button>
            )}

            <button
              type="button"
              onClick={handleBuildBundle}
              disabled={bundling || pushing}
              className={`w-full inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-medium rounded-md disabled:opacity-60 transition-colors cursor-pointer ${
                hasKaggleCredentials
                  ? 'text-slate-700 bg-white border border-slate-300 hover:bg-slate-50'
                  : 'text-white bg-blue-600 hover:bg-blue-700'
              }`}
            >
              <Package className="w-4 h-4" aria-hidden="true" />
              {bundling ? 'Packaging Repository...' : 'Generate Local .ipynb Bundle'}
            </button>
          </div>

          {error && (
            <div className="p-3 bg-rose-50 border border-rose-200 rounded-md text-xs text-rose-800 break-words">
              {error}
            </div>
          )}
        </form>

        <div className="lg:col-span-7 space-y-6">
          {hasKaggleCredentials && (
            <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-sm font-semibold text-slate-900">Live Kaggle GPU Monitor</h2>
                  <p className="text-xs font-mono text-slate-500 mt-0.5">
                    {username}/{slug}
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={handleCheckStatus}
                    disabled={checkingStatus}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md disabled:opacity-60 transition-colors cursor-pointer"
                  >
                    <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
                    {checkingStatus ? 'Checking...' : 'Check Status'}
                  </button>
                  <button
                    type="button"
                    onClick={handleFetchOutput}
                    disabled={fetchingOutput}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md disabled:opacity-60 transition-colors cursor-pointer"
                  >
                    <FolderOutput className="w-3.5 h-3.5" aria-hidden="true" />
                    {fetchingOutput ? 'Fetching...' : 'List Outputs'}
                  </button>
                </div>
              </div>

              {pushResult && (
                <div className="pt-3 border-t border-slate-100 space-y-2 text-xs">
                  <div className="flex flex-wrap items-center gap-4 font-mono text-slate-700 tabular-nums">
                    <span>Ref: {pushResult.ref}</span>
                    {pushResult.kaggleResponse?.versionNumber !== undefined && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span>Version: v{pushResult.kaggleResponse.versionNumber}</span>
                      </>
                    )}
                    <span aria-hidden="true">·</span>
                    <span>Payload: {(pushResult.bundleBytes / 1024).toFixed(1)} KB</span>
                  </div>
                  {pushResult.kaggleResponse?.url && (
                    <div className="text-slate-600">
                      Kaggle Notebook:{' '}
                      <a
                        href={pushResult.kaggleResponse.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="font-mono text-blue-600 hover:underline break-all"
                      >
                        {pushResult.kaggleResponse.url}
                      </a>
                    </div>
                  )}
                </div>
              )}

              {statusResult && (
                <div className="pt-3 border-t border-slate-100 space-y-1.5 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-slate-700">Kernel Execution State</span>
                    <span className="font-mono font-semibold text-slate-900 uppercase">
                      {parsedStatus?.status || (typeof statusResult.status === 'string' ? statusResult.status : 'unknown')}
                    </span>
                  </div>
                  {parsedStatus?.failureMessage && (
                    <p className="text-rose-700 font-mono text-xs break-words">
                      {parsedStatus.failureMessage}
                    </p>
                  )}
                </div>
              )}

              {outputResult && (
                <div className="pt-3 border-t border-slate-100 space-y-2 text-xs">
                  <div className="font-medium text-slate-700">
                    Kernel Output Artifacts ({parsedOutputFiles.length})
                  </div>
                  {parsedOutputFiles.length > 0 ? (
                    <div className="border border-slate-200 rounded-md divide-y divide-slate-100">
                      {parsedOutputFiles.map((file, idx) => (
                        <div
                          key={file.fileName || idx}
                          className="px-3 py-2 flex items-center justify-between gap-4 font-mono text-xs"
                        >
                          <span className="text-slate-800 truncate">{file.fileName || 'artifact'}</span>
                          <span className="text-slate-500 tabular-nums shrink-0">
                            {typeof file.totalBytes === 'number'
                              ? `${(file.totalBytes / 1024).toFixed(1)} KB`
                              : '—'}
                          </span>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <p className="text-slate-500">
                      No output files available yet. Wait for kernel status to reach{' '}
                      <code className="font-mono">complete</code>.
                    </p>
                  )}
                </div>
              )}

              {!pushResult && !statusResult && !outputResult && (
                <p className="text-xs text-slate-500 pt-2 border-t border-slate-100">
                  Click <span className="font-medium text-slate-700">Push &amp; Run on Kaggle GPU</span> to
                  submit this tier, or <span className="font-medium text-slate-700">Check Status</span> to
                  poll an existing kernel slug.
                </p>
              )}
            </div>
          )}

          <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-slate-900">Generated Kernel Artifact</h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Live output from <code className="font-mono">scripts/submit_kaggle.py</code>
                </p>
              </div>
              {bundle && (
                <button
                  type="button"
                  onClick={handleDownloadNotebook}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" aria-hidden="true" />
                  Download .ipynb
                </button>
              )}
            </div>

            {bundle ? (
              <div className="space-y-4 pt-2 border-t border-slate-100">
                <div className="flex flex-wrap items-center gap-4 text-xs font-mono text-slate-600 tabular-nums">
                  <span>Tier: {bundle.tier}</span>
                  <span aria-hidden="true">·</span>
                  <span>Theta: {bundle.runTheta ? 'enabled' : 'disabled'}</span>
                  <span aria-hidden="true">·</span>
                  <span>Embedded repo payload: {(bundle.bundleBytes / 1024).toFixed(1)} KB</span>
                </div>

                <div className="space-y-1.5">
                  <div className="text-xs font-medium text-slate-700">kernel-metadata.json</div>
                  <pre className="bg-slate-900 text-slate-100 rounded-md p-3.5 text-xs font-mono overflow-x-auto leading-relaxed">
                    <code>{JSON.stringify(bundle.kernelMetadata, null, 2)}</code>
                  </pre>
                </div>

                <div className="space-y-1.5">
                  <div className="text-xs font-medium text-slate-700">CLI Push Command</div>
                  <pre className="bg-slate-100 text-slate-800 rounded-md p-3 text-xs font-mono whitespace-pre-wrap break-words leading-relaxed">
                    <code>{`python3 -m scripts.submit_kaggle \\\n  --username ${username} \\\n  --slug ${slug} \\\n  --tier ${tier}${runTheta ? ' \\\n  --run_theta' : ''} \\\n  --push`}</code>
                  </pre>
                </div>
              </div>
            ) : (
              <div className="py-10 text-center text-xs text-slate-500 border border-dashed border-slate-200 rounded-md">
                Click <span className="font-medium text-slate-700">Generate Local .ipynb Bundle</span> to
                inspect metadata or download a standalone notebook copy.
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
