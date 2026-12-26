"""Run scoring and evaluation as one T4 job, with this repository's code embedded.

    python scripts/gpu_job.py --user YOUR_KAGGLE_NAME [--limit 20]    # push a private Kaggle job
    python scripts/gpu_job.py --notebook colab_run.ipynb              # write a notebook to open in Colab
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = """
import os, subprocess, sys
from pathlib import Path

for name, text in FILES.items():
    Path(name).parent.mkdir(parents=True, exist_ok=True)
    Path(name).write_text(text, encoding="utf-8")
env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "HF_HOME": "/tmp/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
       "PYTORCH_ALLOC_CONF": "expandable_segments:True", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "bitsandbytes", "transformers", "accelerate"], check=True)
subprocess.run([sys.executable, "-m", "conformal_route.score", "--out", "results", *SCORE_ARGS, *sys.argv[1:]], check=True, env=env)
subprocess.run([sys.executable, "-m", "conformal_route.benchmark", "--results", "results"], check=True, env=env)
"""


def main():
    ap = argparse.ArgumentParser()
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--user")
    where.add_argument("--notebook", type=Path)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    files = {f"conformal_route/{p.name}": p.read_text(encoding="utf-8") for p in sorted((ROOT / "conformal_route").glob("*.py"))}
    score_args = ["--limit", str(args.limit), "--latency-n", "10"] if args.limit else []
    code = f"FILES = {files!r}\nSCORE_ARGS = {score_args!r}\n{RUN}"
    if args.notebook:
        cell = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": []}
        args.notebook.write_text(json.dumps({
            "nbformat": 4, "nbformat_minor": 0,
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"}, "kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "cells": [{**cell, "source": "%%writefile run.py\n" + code}, 
                      {**cell, "source": "!python run.py --limit 20 --latency-n 10"}, {**cell, "source": "!python run.py"}],
        }))
        return
    slug = "conformal-route-smoke" if args.limit else "conformal-route-benchmark"
    with tempfile.TemporaryDirectory() as d:
        Path(d, "run.py").write_text(code, encoding="utf-8")
        Path(d, "kernel-metadata.json").write_text(json.dumps({
            "id": f"{args.user}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
        }))
        push = subprocess.run(["kaggle", "kernels", "push", "-p", d, "--accelerator", "NvidiaTeslaT4"], check=True, stdout=subprocess.PIPE, text=True)
    print(push.stdout)
    if "Kernel push error" in push.stdout:  # the Kaggle tool exits with 0 even when the push is refused
        raise SystemExit(1)


if __name__ == "__main__":
    main()
