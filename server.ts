import express from 'express';
import { execFile } from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';
import { promisify } from 'node:util';
import { createServer as createViteServer } from 'vite';

const execFileAsync = promisify(execFile);
const PORT = Number(process.env.PORT || 3000);
const REPO_ROOT = process.cwd();

const ALLOWED_DIRS = new Set(['configs', 'src', 'scripts', 'notebooks', 'tests']);
const ALLOWED_ROOT_FILES = new Set(['README.md', 'requirements.txt', 'pyproject.toml']);

interface RepoFileEntry {
  path: string;
  group: string;
  sizeBytes: number;
}

async function listRepoFiles(): Promise<RepoFileEntry[]> {
  const entries: RepoFileEntry[] = [];

  for (const name of ALLOWED_ROOT_FILES) {
    const abs = path.join(REPO_ROOT, name);
    try {
      const st = await fs.stat(abs);
      if (st.isFile()) {
        entries.push({ path: name, group: 'root', sizeBytes: st.size });
      }
    } catch {
      // Ignore missing optional root files
    }
  }

  for (const dir of ALLOWED_DIRS) {
    const absDir = path.join(REPO_ROOT, dir);
    try {
      const items = await fs.readdir(absDir, { withFileTypes: true });
      for (const item of items) {
        if (!item.isFile() || item.name.endsWith('.pyc')) continue;
        const rel = `${dir}/${item.name}`;
        const st = await fs.stat(path.join(absDir, item.name));
        entries.push({ path: rel, group: dir, sizeBytes: st.size });
      }
    } catch {
      // Ignore missing dir
    }
  }

  return entries.sort((a, b) => a.path.localeCompare(b.path));
}

function resolveSafeRepoFile(relPath: string): string | null {
  if (!relPath || relPath.includes('\0') || path.isAbsolute(relPath)) return null;
  const normalized = path.posix.normalize(relPath.replaceAll('\\', '/'));
  if (normalized.startsWith('..')) return null;

  const firstSeg = normalized.split('/')[0];
  if (!ALLOWED_ROOT_FILES.has(normalized) && !ALLOWED_DIRS.has(firstSeg)) {
    return null;
  }

  const resolved = path.resolve(REPO_ROOT, normalized);
  if (!resolved.startsWith(REPO_ROOT + path.sep)) return null;
  return resolved;
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, service: 'platonic-crispr' });
  });

  app.get('/api/repo', async (_req, res) => {
    try {
      const files = await listRepoFiles();
      const detectedKaggleVars = Object.keys(process.env)
        .filter((k) => /kaggle/i.test(k) && Boolean(process.env[k]))
        .sort();
      const hasKaggleEnv = Boolean(
        (process.env.KAGGLE_USERNAME && process.env.KAGGLE_KEY) ||
          process.env.KAGGLE_API_TOKEN ||
          detectedKaggleVars.length > 0
      );
      res.json({
        files,
        environment: {
          hasKaggleCredentials: hasKaggleEnv,
          detectedKaggleVars,
          kaggleUsername: process.env.KAGGLE_USERNAME || null,
          pythonRuntime: 'Python 3.11',
          gpuAvailable: false,
        },
      });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to list repository files' });
    }
  });

  app.get('/api/file', async (req, res) => {
    const rel = String(req.query.path || '');
    const safeAbs = resolveSafeRepoFile(rel);
    if (!safeAbs) {
      res.status(400).json({ error: 'Invalid or disallowed file path.' });
      return;
    }
    try {
      const content = await fs.readFile(safeAbs, 'utf-8');
      const st = await fs.stat(safeAbs);
      res.json({ path: rel, sizeBytes: st.size, content });
    } catch {
      res.status(404).json({ error: 'File not found.' });
    }
  });

  app.post('/api/run-tests', async (_req, res) => {
    const startMs = Date.now();
    try {
      const { stdout, stderr } = await execFileAsync(
        'python3',
        ['-m', 'unittest', 'discover', '-s', 'tests', '-v'],
        { cwd: REPO_ROOT, timeout: 15000 }
      );
      const output = `${stdout}\n${stderr}`.trim();
      const lines = output.split('\n');
      const cases = lines
        .map((line) => {
          const m = line.match(/^(\S+)\s+\(([^)]+)\)\s+\.\.\.\s+(ok|skipped.*|FAIL|ERROR)/);
          if (!m) return null;
          return {
            name: m[1],
            suite: m[2],
            status: m[3].startsWith('skipped') ? 'skipped' : m[3] === 'ok' ? 'passed' : 'failed',
            detail: m[3],
          };
        })
        .filter((x): x is NonNullable<typeof x> => x !== null);

      const passed = cases.filter((c) => c.status === 'passed').length;
      const skipped = cases.filter((c) => c.status === 'skipped').length;
      const failed = cases.filter((c) => c.status === 'failed').length;

      res.json({
        ok: failed === 0,
        durationMs: Date.now() - startMs,
        summary: { total: cases.length, passed, skipped, failed },
        cases,
        rawOutput: output,
      });
    } catch (err: unknown) {
      const e = err as { stdout?: string; stderr?: string; message?: string };
      res.status(500).json({
        ok: false,
        durationMs: Date.now() - startMs,
        error: e.message || 'Unit test execution failed',
        rawOutput: `${e.stdout || ''}\n${e.stderr || ''}`.trim(),
      });
    }
  });

  app.get('/api/tasks', async (req, res) => {
    const task = String(req.query.task || 'procedural');
    const seed = Number.parseInt(String(req.query.seed || '42'), 10);
    const allowedTasks = new Set([
      'procedural',
      'procedural_alt',
      'procedural_alpha',
      'procedural_beta',
      'procedural_zorvix_adjacent',
      'procedural_kaldor_adjacent',
      'topic_sentences',
      'fact_memorization',
    ]);
    if (!allowedTasks.has(task) || Number.isNaN(seed) || seed < 0 || seed > 100000) {
      res.status(400).json({ error: 'Invalid task or seed parameter.' });
      return;
    }

    const pyCode = [
      'import json, sys',
      'from collections import Counter',
      'from src.synthetic_skill import build_task_dataset',
      'tr, te = build_task_dataset(sys.argv[1], int(sys.argv[2]))',
      'payload = {',
      '  "task": sys.argv[1],',
      '  "seed": int(sys.argv[2]),',
      '  "trainCount": len(tr),',
      '  "testCount": len(te),',
      '  "trainLabelDist": dict(Counter(r["label"] for r in tr)),',
      '  "testLabelDist": dict(Counter(r["label"] for r in te)),',
      '  "uniqueTrainItems": len(set(r["item"] for r in tr)),',
      '  "uniqueTestItems": len(set(r["item"] for r in te)),',
      '  "trainSample": tr[:12],',
      '  "testSample": te[:12],',
      '}',
      'print(json.dumps(payload))',
    ].join('\n');

    try {
      const { stdout } = await execFileAsync('python3', ['-c', pyCode, task, String(seed)], {
        cwd: REPO_ROOT,
        timeout: 10000,
      });
      res.json(JSON.parse(stdout));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to build synthetic dataset' });
    }
  });

  const ALLOWED_TIERS = new Set([
    'tier0',
    'tier1',
    'tier1a_gate4',
    'tier1a_direct_delta',
    'tier1b_tier2_direct_delta',
    'tier2_refinement',
    'theta_t1_t2',
    'theta_push3',
    'gate35_gate45',
    'tier1b_cograft',
    'tier2_gate35_gate45',
    'option_a_cograft_rescue',
    'distinct_domain_cograft',
    'offline_assets_prep',
    'falcon_mamba_assets_prep',
    'multitoken_7b_gga',
    'kill_gate_7b_gga',
    'aligned_kill_gate_7b_gga',
    'fulldepth_sparse_7b_gga',
    'sparse6_3seed_7b_gga',
    'mamba_cross_arch_7b_gga',
    'mamba_3seed_lockin_7b_gga',
    'mamba_stage1a_diag_7b_gga',
    'controls_ceilings_audit_7b_gga',
    'mistral_mechanistic_closure_7b_gga',
    'gsm8k_assets_prep',
    'tier2',
  ]);

  function sanitizeSlugList(raw: unknown, pattern: RegExp): string[] {
    if (!Array.isArray(raw)) return [];
    return raw
      .map((s: unknown) => String(s || '').trim())
      .filter((s: string) => pattern.test(s));
  }

  app.post('/api/kaggle/bundle', async (req, res) => {
    const tier = String(req.body?.tier || 'tier2');
    const runTheta = Boolean(req.body?.runTheta);
    const username = String(req.body?.username || 'your-kaggle-username').replace(/[^a-zA-Z0-9_-]/g, '');
    const slug = String(req.body?.slug || 'platonic-crispr-gate3-gate4').replace(/[^a-zA-Z0-9_-]/g, '');
    const enableGpu =
      req.body?.enableGpu !== undefined
        ? Boolean(req.body.enableGpu)
        : tier !== 'offline_assets_prep' && tier !== 'falcon_mamba_assets_prep' && tier !== 'gsm8k_assets_prep';
    const enableInternet =
      req.body?.enableInternet !== undefined
        ? Boolean(req.body.enableInternet)
        : tier !== 'multitoken_7b_gga' &&
          tier !== 'kill_gate_7b_gga' &&
          tier !== 'aligned_kill_gate_7b_gga' &&
          tier !== 'fulldepth_sparse_7b_gga' &&
          tier !== 'sparse6_3seed_7b_gga' &&
          tier !== 'mamba_cross_arch_7b_gga' &&
          tier !== 'mamba_3seed_lockin_7b_gga' &&
          tier !== 'mamba_stage1a_diag_7b_gga' &&
          tier !== 'controls_ceilings_audit_7b_gga' &&
          tier !== 'mistral_mechanistic_closure_7b_gga';
    const machineShapeRaw = typeof req.body?.machineShape === 'string' ? req.body.machineShape.trim() : '';
    const machineShape = /^[a-zA-Z0-9_-]+$/.test(machineShapeRaw) ? machineShapeRaw : '';
    const kernelSources = sanitizeSlugList(req.body?.kernelSources, /^[a-zA-Z0-9_-]+\/[a-zA-Z0-9_-]+$/);
    const datasetSources = sanitizeSlugList(req.body?.datasetSources, /^[a-zA-Z0-9_-]+\/[a-zA-Z0-9_-]+$/);
    const competitionSources = sanitizeSlugList(req.body?.competitionSources, /^[a-zA-Z0-9_-]+$/);
    const modelSources = sanitizeSlugList(
      req.body?.modelSources,
      /^[a-zA-Z0-9_-]+\/[a-zA-Z0-9_.-]+\/[a-zA-Z0-9_.-]+\/[a-zA-Z0-9_.-]+(\/[0-9]+)?$/
    );

    if (!ALLOWED_TIERS.has(tier)) {
      res.status(400).json({ error: 'Unsupported tier.' });
      return;
    }

    const pyCode = [
      'import json, sys',
      'from pathlib import Path',
      'from scripts.submit_kaggle import build_repo_bundle_b64, generate_kaggle_notebook',
      'b64 = build_repo_bundle_b64(Path.cwd())',
      'nb = generate_kaggle_notebook(b64, tier=sys.argv[1], run_theta=(sys.argv[2] == "1"))',
      'print(json.dumps({"bundleBytes": len(b64), "notebook": nb}))',
    ].join('\n');

    try {
      const { stdout } = await execFileAsync(
        'python3',
        ['-c', pyCode, tier, runTheta ? '1' : '0'],
        { cwd: REPO_ROOT, timeout: 15000, maxBuffer: 8 * 1024 * 1024 }
      );
      const parsed = JSON.parse(stdout) as { bundleBytes: number; notebook: Record<string, unknown> };
      const kernelMetadata: Record<string, unknown> = {
        id: `${username || 'your-kaggle-username'}/${slug || 'platonic-crispr-gate3-gate4'}`,
        title: `Platonic CRISPR ${tier.toUpperCase()} Experiment`,
        code_file: `${slug || 'platonic-crispr-gate3-gate4'}.ipynb`,
        language: 'python',
        kernel_type: 'notebook',
        is_private: true,
        enable_gpu: enableGpu,
        enable_tpu: false,
        enable_internet: enableInternet,
        dataset_sources: datasetSources,
        competition_sources: competitionSources,
        kernel_sources: kernelSources,
        model_sources: modelSources,
      };
      if (machineShape) {
        kernelMetadata.machine_shape = machineShape;
      }
      res.json({
        tier,
        runTheta,
        bundleBytes: parsed.bundleBytes,
        kernelMetadata,
        notebook: parsed.notebook,
      });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to build Kaggle bundle' });
    }
  });

  function getKaggleAuthHeaders(): { headers: Record<string, string>; username: string } | null {
    const username = (process.env.KAGGLE_USERNAME || '').trim();
    const token = (
      process.env.KAGGLE_API_TOKEN ||
      process.env.KAGGLE_API_KEY ||
      process.env.KAGGLE_KEY ||
      ''
    ).trim();
    if (!token) return null;
    if (token.startsWith('KGAT_')) {
      return {
        username,
        headers: {
          Authorization: `Bearer ${token}`,
          'Content-Type': 'application/json',
        },
      };
    }
    if (!username) return null;
    const basic = Buffer.from(`${username}:${token}`).toString('base64');
    return {
      username,
      headers: {
        Authorization: `Basic ${basic}`,
        'Content-Type': 'application/json',
      },
    };
  }

  app.get('/api/kaggle/search', async (req, res) => {
    const auth = getKaggleAuthHeaders();
    if (!auth) {
      res.status(400).json({ error: 'Kaggle credentials are not configured in server secrets.' });
      return;
    }
    const kind = String(req.query.kind || '');
    const q = String(req.query.q || '').trim();
    const owner = String(req.query.owner || '').replace(/[^a-zA-Z0-9_-]/g, '');
    const slug = String(req.query.slug || '').replace(/[^a-zA-Z0-9_.-]/g, '');
    const mine = String(req.query.mine || '') === '1';
    const pageSize = Math.min(Math.max(Number.parseInt(String(req.query.pageSize || '20'), 10) || 20, 1), 50);

    let url = '';
    if (kind === 'competitions') {
      const qs = new URLSearchParams({ pageSize: String(pageSize) });
      if (q) qs.set('search', q);
      if (mine) qs.set('group', 'entered');
      url = `https://www.kaggle.com/api/v1/competitions/list?${qs.toString()}`;
    } else if (kind === 'models') {
      const qs = new URLSearchParams({ pageSize: String(pageSize) });
      if (q) qs.set('search', q);
      if (owner) qs.set('owner', owner);
      url = `https://www.kaggle.com/api/v1/models/list?${qs.toString()}`;
    } else if (kind === 'model_get') {
      if (!owner || !slug) {
        res.status(400).json({ error: 'model_get requires owner and slug.' });
        return;
      }
      url = `https://www.kaggle.com/api/v1/models/${encodeURIComponent(owner)}/${encodeURIComponent(slug)}/get`;
    } else if (kind === 'datasets') {
      const qs = new URLSearchParams({ pageSize: String(pageSize) });
      if (q) qs.set('search', q);
      url = `https://www.kaggle.com/api/v1/datasets/list?${qs.toString()}`;
    } else if (kind === 'kernels') {
      const qs = new URLSearchParams({ pageSize: String(pageSize) });
      if (q) qs.set('search', q);
      if (mine) qs.set('mine', 'true');
      url = `https://www.kaggle.com/api/v1/kernels/list?${qs.toString()}`;
    } else if (kind === 'kernel_pull') {
      const u = owner || auth.username;
      if (!u || !slug) {
        res.status(400).json({ error: 'kernel_pull requires owner and slug.' });
        return;
      }
      url = `https://www.kaggle.com/api/v1/kernels/pull?userName=${encodeURIComponent(u)}&kernelSlug=${encodeURIComponent(slug)}`;
    } else {
      res.status(400).json({ error: 'Unsupported search kind.' });
      return;
    }

    try {
      const kaggleResp = await fetch(url, { headers: auth.headers });
      const text = await kaggleResp.text();
      let data: unknown = text;
      try {
        data = JSON.parse(text);
      } catch {
        // Keep raw text fallback
      }
      res.status(kaggleResp.status).json({ ok: kaggleResp.ok, kind, url, data });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to query Kaggle API' });
    }
  });

  app.post('/api/kaggle/push', async (req, res) => {
    const auth = getKaggleAuthHeaders();
    if (!auth) {
      res.status(400).json({ error: 'Kaggle credentials are not configured in server secrets.' });
      return;
    }

    const tier = String(req.body?.tier || 'tier0');
    const runTheta = Boolean(req.body?.runTheta);
    const username = String(req.body?.username || auth.username || '').replace(/[^a-zA-Z0-9_-]/g, '');
    const slug = String(req.body?.slug || `platonic-crispr-${tier}`).replace(/[^a-zA-Z0-9_-]/g, '');
    const enableGpu =
      req.body?.enableGpu !== undefined
        ? Boolean(req.body.enableGpu)
        : tier !== 'offline_assets_prep' && tier !== 'falcon_mamba_assets_prep' && tier !== 'gsm8k_assets_prep';
    const enableInternet =
      req.body?.enableInternet !== undefined
        ? Boolean(req.body.enableInternet)
        : tier !== 'multitoken_7b_gga' &&
          tier !== 'kill_gate_7b_gga' &&
          tier !== 'aligned_kill_gate_7b_gga' &&
          tier !== 'fulldepth_sparse_7b_gga' &&
          tier !== 'sparse6_3seed_7b_gga' &&
          tier !== 'mamba_cross_arch_7b_gga' &&
          tier !== 'mamba_3seed_lockin_7b_gga' &&
          tier !== 'mamba_stage1a_diag_7b_gga' &&
          tier !== 'controls_ceilings_audit_7b_gga' &&
          tier !== 'mistral_mechanistic_closure_7b_gga';
    const machineShapeRaw = typeof req.body?.machineShape === 'string' ? req.body.machineShape.trim() : '';
    const machineShape = /^[a-zA-Z0-9_-]+$/.test(machineShapeRaw) ? machineShapeRaw : '';

    const kernelSources = sanitizeSlugList(req.body?.kernelSources, /^[a-zA-Z0-9_-]+\/[a-zA-Z0-9_-]+$/);
    const datasetSources = sanitizeSlugList(req.body?.datasetSources, /^[a-zA-Z0-9_-]+\/[a-zA-Z0-9_-]+$/);
    const competitionSources = sanitizeSlugList(req.body?.competitionSources, /^[a-zA-Z0-9_-]+$/);
    const modelSources = sanitizeSlugList(
      req.body?.modelSources,
      /^[a-zA-Z0-9_-]+\/[a-zA-Z0-9_.-]+\/[a-zA-Z0-9_.-]+\/[a-zA-Z0-9_.-]+(\/[0-9]+)?$/
    );

    if (!ALLOWED_TIERS.has(tier) || !username || !slug) {
      res.status(400).json({ error: 'Invalid tier, username, or slug.' });
      return;
    }

    const pyCode = [
      'import json, sys',
      'from pathlib import Path',
      'from scripts.submit_kaggle import build_repo_bundle_b64, generate_kaggle_notebook',
      'b64 = build_repo_bundle_b64(Path.cwd())',
      'nb = generate_kaggle_notebook(b64, tier=sys.argv[1], run_theta=(sys.argv[2] == "1"))',
      'print(json.dumps({"bundleBytes": len(b64), "notebook": nb}))',
    ].join('\n');

    try {
      const { stdout } = await execFileAsync(
        'python3',
        ['-c', pyCode, tier, runTheta ? '1' : '0'],
        { cwd: REPO_ROOT, timeout: 15000, maxBuffer: 8 * 1024 * 1024 }
      );
      const parsed = JSON.parse(stdout) as { bundleBytes: number; notebook: Record<string, unknown> };

      const titleFromSlug = slug
        .split(/[-_]+/)
        .filter(Boolean)
        .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
        .join(' ');

      const pushPayload: Record<string, unknown> = {
        slug: `${username}/${slug}`,
        newTitle: titleFromSlug || `Platonic CRISPR ${tier.toUpperCase()} Experiment`,
        text: JSON.stringify(parsed.notebook),
        language: 'python',
        kernelType: 'notebook',
        isPrivate: true,
        enableGpu,
        enableTpu: false,
        enableInternet,
        datasetDataSources: datasetSources,
        competitionDataSources: competitionSources,
        kernelDataSources: kernelSources,
        modelDataSources: modelSources,
        categoryIds: [],
      };
      if (machineShape) {
        pushPayload.machineShape = machineShape;
      }

      const kaggleResp = await fetch('https://www.kaggle.com/api/v1/kernels/push', {
        method: 'POST',
        headers: auth.headers,
        body: JSON.stringify(pushPayload),
      });

      const respText = await kaggleResp.text();
      let respJson: unknown = respText;
      try {
        respJson = JSON.parse(respText);
      } catch {
        // Keep raw text if non-JSON error
      }

      if (!kaggleResp.ok) {
        res.status(kaggleResp.status).json({
          ok: false,
          statusCode: kaggleResp.status,
          error: typeof respJson === 'string' ? respJson : (respJson as { message?: string })?.message || 'Kaggle push failed',
          details: respJson,
        });
        return;
      }

      const rawRef =
        typeof respJson === 'object' && respJson !== null && typeof (respJson as { ref?: unknown }).ref === 'string'
          ? (respJson as { ref: string }).ref
          : '';
      const actualSlug = rawRef ? rawRef.split('/').filter(Boolean).pop() || slug : slug;

      res.json({
        ok: true,
        ref: `${username}/${actualSlug}`,
        actualSlug,
        tier,
        runTheta,
        enableGpu,
        enableInternet,
        machineShape: machineShape || null,
        competitionDataSources: competitionSources,
        modelDataSources: modelSources,
        kernelDataSources: kernelSources,
        bundleBytes: parsed.bundleBytes,
        kaggleResponse: respJson,
      });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to push kernel to Kaggle' });
    }
  });

  app.get('/api/kaggle/status', async (req, res) => {
    const auth = getKaggleAuthHeaders();
    if (!auth) {
      res.status(400).json({ error: 'Kaggle credentials are not configured in server secrets.' });
      return;
    }
    const username = String(req.query.username || auth.username || '').replace(/[^a-zA-Z0-9_-]/g, '');
    const slug = String(req.query.slug || '').replace(/[^a-zA-Z0-9_-]/g, '');
    if (!username || !slug) {
      res.status(400).json({ error: 'Missing username or slug.' });
      return;
    }
    try {
      const url = `https://www.kaggle.com/api/v1/kernels/status?userName=${encodeURIComponent(username)}&kernelSlug=${encodeURIComponent(slug)}`;
      const kaggleResp = await fetch(url, { headers: auth.headers });
      const text = await kaggleResp.text();
      let data: unknown = text;
      try {
        data = JSON.parse(text);
      } catch {
        // raw fallback
      }
      res.status(kaggleResp.status).json({ ok: kaggleResp.ok, ref: `${username}/${slug}`, status: data });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to query Kaggle status' });
    }
  });

  app.get('/api/kaggle/output', async (req, res) => {
    const auth = getKaggleAuthHeaders();
    if (!auth) {
      res.status(400).json({ error: 'Kaggle credentials are not configured in server secrets.' });
      return;
    }
    const username = String(req.query.username || auth.username || '').replace(/[^a-zA-Z0-9_-]/g, '');
    const slug = String(req.query.slug || '').replace(/[^a-zA-Z0-9_-]/g, '');
    if (!username || !slug) {
      res.status(400).json({ error: 'Missing username or slug.' });
      return;
    }
    try {
      const url = `https://www.kaggle.com/api/v1/kernels/output?userName=${encodeURIComponent(username)}&kernelSlug=${encodeURIComponent(slug)}`;
      const kaggleResp = await fetch(url, { headers: auth.headers });
      const text = await kaggleResp.text();
      let data: unknown = text;
      try {
        data = JSON.parse(text);
      } catch {
        // raw fallback
      }
      res.status(kaggleResp.status).json({ ok: kaggleResp.ok, ref: `${username}/${slug}`, output: data });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to query Kaggle output' });
    }
  });

  app.post('/api/kaggle/pull-results', async (req, res) => {
    const auth = getKaggleAuthHeaders();
    if (!auth) {
      res.status(400).json({ error: 'Kaggle credentials are not configured in server secrets.' });
      return;
    }
    const username = String(req.body?.username || auth.username || '').replace(/[^a-zA-Z0-9_-]/g, '');
    const slug = String(req.body?.slug || '').replace(/[^a-zA-Z0-9_-]/g, '');
    if (!username || !slug) {
      res.status(400).json({ error: 'Missing username or slug.' });
      return;
    }
    try {
      const url = `https://www.kaggle.com/api/v1/kernels/output?userName=${encodeURIComponent(username)}&kernelSlug=${encodeURIComponent(slug)}`;
      const kaggleResp = await fetch(url, { headers: auth.headers });
      if (!kaggleResp.ok) {
        const text = await kaggleResp.text();
        res.status(kaggleResp.status).json({ ok: false, error: text });
        return;
      }
      const data = (await kaggleResp.json()) as {
        files?: Array<{ fileName?: string; url?: string }>;
        log?: string;
      };
      const outDir = path.join(REPO_ROOT, 'results', 'kaggle', slug);
      await fs.mkdir(outDir, { recursive: true });
      const downloaded: Array<{ fileName: string; path: string; sizeBytes: number }> = [];

      for (const f of data.files || []) {
        if (!f.fileName || !f.url) continue;
        const safeName = path.basename(f.fileName);
        if (!safeName.endsWith('.json') && !safeName.endsWith('.png') && !safeName.endsWith('.log')) continue;
        const fileResp = await fetch(f.url);
        if (!fileResp.ok) continue;
        const buf = Buffer.from(await fileResp.arrayBuffer());
        const dest = path.join(outDir, safeName);
        await fs.writeFile(dest, buf);
        downloaded.push({ fileName: safeName, path: `results/kaggle/${slug}/${safeName}`, sizeBytes: buf.length });
      }

      if (typeof data.log === 'string' && data.log.length > 0) {
        const logPath = path.join(outDir, 'kernel.log');
        await fs.writeFile(logPath, data.log, 'utf-8');
        downloaded.push({ fileName: 'kernel.log', path: `results/kaggle/${slug}/kernel.log`, sizeBytes: Buffer.byteLength(data.log) });
      }

      res.json({ ok: true, ref: `${username}/${slug}`, downloaded });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to pull Kaggle results' });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(REPO_ROOT, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Platonic CRISPR workbench listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
