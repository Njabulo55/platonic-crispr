#!/usr/bin/env python3
"""
Reusable Offline Kaggle RTX PRO 6000 (GGA) Experiment Launcher & Result Puller
==============================================================================
Packages the current repository into a self-contained offline notebook targeting
`machineShape = "NvidiaRtxPro6000"` (`generalist-gaming-agent`), runs unit tests
before execution, asserts GPU provisioning, pushes via Kaggle REST API, and supports
status polling and artifact pulling into `results/kaggle/<slug>/`.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.submit_kaggle import build_repo_bundle_b64


DEFAULT_MODEL_SOURCES = [
    "alexchilton/llama-3-1-8b-base/Transformers/default/1",
    "alexchilton/mistral-7b-v0-3-base/Transformers/default/1",
]
DEFAULT_KERNEL_SOURCES = [
    "njabulobright/platonic-crispr-offline-assets",
]


def load_kaggle_auth() -> Tuple[str, Dict[str, str]]:
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.is_file():
        raise FileNotFoundError(f"Missing {kaggle_json}")
    creds = json.loads(kaggle_json.read_text(encoding="utf-8"))
    username = str(creds["username"]).strip()
    key = str(creds["key"]).strip()
    b64 = base64.b64encode(f"{username}:{key}".encode("ascii")).decode("ascii")
    return username, {"Authorization": f"Basic {b64}", "Content-Type": "application/json"}


def _kaggle_request(url: str, headers: Dict[str, str], payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {"raw": raw}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Kaggle HTTP {e.code} on {url}: {body[:800]}") from e


def build_offline_gga_notebook(
    bundle_b64: str,
    title: str,
    module_name: str,
    extra_cli_args: List[str],
    include_mamba: bool = False,
    include_gsm8k: bool = False,
) -> Dict[str, Any]:
    extra_args_repr = json.dumps(extra_cli_args)
    cells = [
        {
            "cell_type": "markdown",
            "id": "cell-header",
            "metadata": {},
            "source": [f"# {title}\n", f"Module: `{module_name}` | Offline RTX PRO 6000 (GGA)\n"],
        },
        {
            "cell_type": "code",
            "id": "cell-extract",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import base64, io, os, pathlib, sys, tarfile\n",
                "os.environ['HF_HUB_OFFLINE'] = '1'\n",
                "os.environ['TRANSFORMERS_OFFLINE'] = '1'\n",
                "os.environ['TOKENIZERS_PARALLELISM'] = 'false'\n",
                "root = pathlib.Path('/kaggle/working/platonic-crispr')\n",
                "root.mkdir(parents=True, exist_ok=True)\n",
                f"BUNDLE_B64 = '{bundle_b64}'\n",
                "with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE_B64)), mode='r:gz') as tar:\n",
                "    if sys.version_info >= (3, 12):\n",
                "        tar.extractall(root, filter='data')\n",
                "    else:\n",
                "        tar.extractall(root)\n",
                "print('Extracted repo to', root, '| Python:', sys.version)\n",
            ],
        },
        {
            "cell_type": "code",
            "id": "cell-setup",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import json, pathlib, subprocess, sys, torch\n",
                "subprocess.run(['nvidia-smi'], check=False)\n",
                "assert torch.cuda.is_available(), 'CUDA GPU not provisioned!'\n",
                "gpu_name = torch.cuda.get_device_name(0)\n",
                "vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)\n",
                "print(f'Provisioned GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)', flush=True)\n",
                "subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=False)\n",
                "inp = pathlib.Path('/kaggle/input')\n",
                "anchors_hits = sorted(inp.rglob('anchors_5000_500_content_prefix.json'))\n",
                "wikitext_hits = sorted(inp.rglob('wikitext2_test.txt'))\n",
                "bench_hits = sorted(inp.rglob('arc_challenge_test.json'))\n",
                "wheel_hits = sorted(inp.rglob('peft-*.whl'))\n",
                "assert anchors_hits and wikitext_hits and bench_hits, 'Missing offline assets under /kaggle/input'\n",
                "try:\n",
                "    import peft\n",
                "    print('peft preinstalled:', peft.__version__)\n",
                "except ImportError:\n",
                "    assert wheel_hits, 'peft missing and no offline wheel found'\n",
                "    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', str(wheel_hits[0].parent), '--no-deps', 'peft'], check=True)\n",
                "cfg_dirs = [p.parent for p in sorted(inp.rglob('config.json')) if any((p.parent / fn).exists() for fn in ('tokenizer.json', 'tokenizer.model', 'vocab.json'))]\n",
                "print('Discovered model dirs:', [str(d) for d in cfg_dirs])\n",
                "resolved = {\n",
                "    'benchmarks_dir': str(bench_hits[0].parent),\n",
                "    'anchors_json': str(anchors_hits[0]),\n",
                "    'wikitext_file': str(wikitext_hits[0]),\n",
                "}\n",
                "for d in cfg_dirs:\n",
                "    low = str(d).lower()\n",
                "    if 'llama' in low:\n",
                "        resolved['model_a'] = str(d)\n",
                "    elif 'mistral' in low:\n",
                "        resolved['model_b'] = str(d)\n",
                "    elif 'mamba' in low:\n",
                "        resolved['model_mamba'] = str(d)\n",
                "gsm_hits = sorted(inp.rglob('gsm8k_test.json'))\n",
                "if gsm_hits:\n",
                "    resolved['gsm8k_dir'] = str(gsm_hits[0].parent)\n",
                "assert 'model_a' in resolved and 'model_b' in resolved, f'Missing base models in {cfg_dirs}'\n",
                "pathlib.Path('/kaggle/working/resolved_offline_paths.json').write_text(json.dumps(resolved, indent=2), encoding='utf-8')\n",
                "print('Resolved paths:', json.dumps(resolved, indent=2))\n",
            ],
        },
        {
            "cell_type": "code",
            "id": "cell-run",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import json, os, pathlib, subprocess, sys\n",
                "os.chdir('/kaggle/working/platonic-crispr')\n",
                "env = dict(os.environ)\n",
                "env['PYTHONUNBUFFERED'] = '1'\n",
                "env['HF_HUB_OFFLINE'] = '1'\n",
                "env['TRANSFORMERS_OFFLINE'] = '1'\n",
                "env['TOKENIZERS_PARALLELISM'] = 'false'\n",
                "with open('/kaggle/working/unittest.log', 'w', encoding='utf-8') as f:\n",
                "    p = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n",
                "    print(p.stdout[-4000:])\n",
                "    f.write(p.stdout)\n",
                "    assert p.returncode == 0, f'Unit tests failed rc={p.returncode}'\n",
                "paths = json.loads(pathlib.Path('/kaggle/working/resolved_offline_paths.json').read_text(encoding='utf-8'))\n",
                f"cmd = [sys.executable, '-m', '{module_name}', '--model_a', paths['model_a'], '--model_b', paths['model_b'], '--benchmarks_dir', paths['benchmarks_dir'], '--anchors_json', paths['anchors_json'], '--wikitext_file', paths['wikitext_file'], '--local_files_only']\n",
                f"if {repr(include_mamba)} and 'model_mamba' in paths:\n",
                "    cmd += ['--model_mamba', paths['model_mamba']]\n",
                f"if {repr(include_gsm8k)} and 'gsm8k_dir' in paths:\n",
                "    cmd += ['--gsm8k_dir', paths['gsm8k_dir']]\n",
                f"cmd += {extra_args_repr}\n",
                "print('Executing:', ' '.join(cmd), flush=True)\n",
                "with open('/kaggle/working/run_output.log', 'w', encoding='utf-8') as logf:\n",
                "    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n",
                "    assert proc.stdout is not None\n",
                "    for line in proc.stdout:\n",
                "        sys.stdout.write(line)\n",
                "        sys.stdout.flush()\n",
                "        logf.write(line)\n",
                "        logf.flush()\n",
                "    rc = proc.wait()\n",
                "assert rc == 0, f'Experiment failed with rc={rc}'\n",
            ],
        },
        {
            "cell_type": "code",
            "id": "cell-export",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import glob, json, pathlib, shutil\n",
                "out_root = pathlib.Path('/kaggle/working')\n",
                "for p in sorted(glob.glob('/kaggle/working/platonic-crispr/results/**/*.json', recursive=True)):\n",
                "    src = pathlib.Path(p)\n",
                "    if 'kaggle' in src.parts:\n",
                "        continue\n",
                "    dst = out_root / src.name\n",
                "    shutil.copy2(src, dst)\n",
                "    print('=== EXPORTED', dst.name, f'({dst.stat().st_size} bytes) ===')\n",
            ],
        },
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def cmd_push(args: argparse.Namespace) -> None:
    username, headers = load_kaggle_auth()
    bundle_b64 = build_repo_bundle_b64(REPO_ROOT)
    extra_args = args.extra_args[1:] if (args.extra_args and args.extra_args[0] == "--") else list(args.extra_args)
    nb = build_offline_gga_notebook(
        bundle_b64=bundle_b64,
        title=args.title,
        module_name=args.module,
        extra_cli_args=extra_args,
        include_mamba=args.include_mamba,
        include_gsm8k=args.include_gsm8k,
    )
    kernel_sources = list(DEFAULT_KERNEL_SOURCES)
    if args.include_mamba:
        kernel_sources.append("njabulobright/platonic-crispr-falcon-mamba-assets")
    if args.include_gsm8k:
        kernel_sources.append("njabulobright/platonic-crispr-gsm8k-assets")

    payload = {
        "slug": f"{username}/{args.slug}",
        "newTitle": args.title,
        "text": json.dumps(nb),
        "language": "python",
        "kernelType": "notebook",
        "isPrivate": True,
        "enableGpu": True,
        "enableTpu": False,
        "enableInternet": False,
        "datasetDataSources": [],
        "competitionDataSources": ["generalist-gaming-agent"],
        "kernelDataSources": kernel_sources,
        "modelDataSources": list(DEFAULT_MODEL_SOURCES),
        "categoryIds": [],
        "machineShape": "NvidiaRtxPro6000",
    }
    resp = _kaggle_request("https://www.kaggle.com/api/v1/kernels/push", headers, payload=payload)
    print(json.dumps({"ok": True, "slug": f"{username}/{args.slug}", "bundle_bytes": len(bundle_b64), "response": resp}, indent=2))


def cmd_status(args: argparse.Namespace) -> None:
    username, headers = load_kaggle_auth()
    url = f"https://www.kaggle.com/api/v1/kernels/status?userName={urllib.parse.quote(username)}&kernelSlug={urllib.parse.quote(args.slug)}"
    resp = _kaggle_request(url, headers)
    print(json.dumps(resp, indent=2))


def cmd_pull(args: argparse.Namespace) -> None:
    username, headers = load_kaggle_auth()
    url = f"https://www.kaggle.com/api/v1/kernels/output?userName={urllib.parse.quote(username)}&kernelSlug={urllib.parse.quote(args.slug)}"
    data = _kaggle_request(url, headers)
    out_dir = REPO_ROOT / "results" / "kaggle" / args.slug
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded = []
    for f in data.get("files", []) or []:
        fname = f.get("fileName")
        furl = f.get("url")
        if not fname or not furl:
            continue
        safe = Path(fname).name
        if not (safe.endswith(".json") or safe.endswith(".log") or safe.endswith(".png")):
            continue
        with urllib.request.urlopen(furl, timeout=120) as r:
            raw = r.read()
        dest = out_dir / safe
        dest.write_bytes(raw)
        downloaded.append({"fileName": safe, "bytes": len(raw)})
    log_txt = data.get("log")
    if isinstance(log_txt, str) and log_txt:
        (out_dir / "kernel.log").write_text(log_txt, encoding="utf-8")
        downloaded.append({"fileName": "kernel.log", "bytes": len(log_txt.encode("utf-8"))})
    print(json.dumps({"ok": True, "out_dir": str(out_dir), "downloaded": downloaded}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="Push/poll/pull offline RTX PRO 6000 Kaggle experiments")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("push")
    pp.add_argument("--slug", required=True)
    pp.add_argument("--title", required=True)
    pp.add_argument("--module", required=True)
    pp.add_argument("--include_mamba", action="store_true")
    pp.add_argument("--include_gsm8k", action="store_true")
    pp.add_argument("--extra_args", nargs=argparse.REMAINDER, default=[])
    pp.set_defaults(func=cmd_push)

    ps = sub.add_parser("status")
    ps.add_argument("--slug", required=True)
    ps.set_defaults(func=cmd_status)

    pl = sub.add_parser("pull")
    pl.add_argument("--slug", required=True)
    pl.set_defaults(func=cmd_pull)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
