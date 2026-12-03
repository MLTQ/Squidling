#!/usr/bin/env python3
"""Stage the Squidling RSI v3 overlay for Hugging Face, verify checksums, and (with --publish) upload.

Stages an overlay-only release (no 20 GB base model duplication):
  squidling_rsi_v3_best.safetensors   RSI v3 FP32 overlay (format: squidling-es-v1)
  rsi_v3_report.json                  Full baseline/per-gen/final audit report
  rsi_v3_log.jsonl                    Per-generation JSONL log
  train.log                           Training console transcript
  README.md                           Model card (hf/RSIv3_README.md)
  LICENSE, NOTICE                     Apache-2.0 license and attributions
  SHA256SUMS                          SHA-256 checksums of all files

Usage:
    python3 tools/publish_rsiv3_hf.py                    # stage + verify only
    python3 tools/publish_rsiv3_hf.py --publish          # stage + verify + upload to Hub
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = 'Multiqueue/Squidling-RSIv3'
BIG = 64 << 20


def die(msg: str) -> None:
    print(f'error: {msg}', file=sys.stderr)
    raise SystemExit(1)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(16 << 20):
            h.update(chunk)
    return h.hexdigest()


def place(src: Path, dst: Path) -> None:
    st = src.stat()
    if dst.is_file():
        d = dst.stat()
        if d.st_size == st.st_size and int(d.st_mtime) == int(st.st_mtime):
            return
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if st.st_size >= BIG:
        r = subprocess.run(['cp', '--reflink=auto', '--preserve=timestamps', str(src), str(dst)])
        if r.returncode != 0:
            dst.unlink(missing_ok=True)
            os.link(src, dst)
    else:
        shutil.copy2(src, dst)


def plan(run_dir: Path, weights_file: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    candidates = {
        weights_file.name: weights_file,
        'rsi_v3_report.json': run_dir / 'rsi_v3_report.json',
        'rsi_v3_log.jsonl': run_dir / 'rsi_v3_log.jsonl',
        'train.log': run_dir / 'train.log',
        'README.md': PROJECT / 'hf' / 'RSIv3_README.md',
        'LICENSE': PROJECT / 'LICENSE',
        'NOTICE': PROJECT / 'NOTICE',
    }
    missing = [f'{dst} ({src})' for dst, src in candidates.items() if not src.is_file()]
    if missing:
        die('missing release files:\n  ' + '\n  '.join(missing))
    files.update(candidates)
    return files


def staged_files(stage: Path) -> list[str]:
    return sorted(
        f.relative_to(stage).as_posix()
        for f in stage.rglob('*')
        if f.is_file() and f.relative_to(stage).parts[0] != '.cache'
    )


def do_stage(run_dir: Path, weights_file: Path, stage: Path) -> dict[str, str]:
    files = plan(run_dir, weights_file)
    stage.mkdir(parents=True, exist_ok=True)
    print(f'staging {len(files)} files into {stage}', flush=True)
    for rel, src in files.items():
        place(src, stage / rel)

    keep = set(files) | {'SHA256SUMS'}
    for rel in staged_files(stage):
        if rel not in keep:
            print(f'  removing stale {rel}')
            (stage / rel).unlink()

    print('hashing staged files and verifying against sources', flush=True)
    sums: dict[str, str] = {}
    for rel in sorted(files):
        s = sha256(stage / rel)
        src = files[rel]
        if (stage / rel).stat().st_size != src.stat().st_size or (
            src.stat().st_size < BIG and sha256(src) != s
        ):
            die(f'staged {rel} differs from {src}')
        sums[rel] = s

    (stage / 'SHA256SUMS').write_text(''.join(f'{sums[r]}  {r}\n' for r in sorted(sums)))
    sums['SHA256SUMS'] = sha256(stage / 'SHA256SUMS')

    total = 0
    for rel in staged_files(stage):
        size = (stage / rel).stat().st_size
        total += size
        print(f'  {size:>16,}  {rel}')
    print(f'staged {len(sums)} files, {total / 2**20:.2f} MiB in {stage}')
    return sums


def publish(stage: Path, repo_id: str, private: bool, sums: dict[str, str], message: str) -> None:
    from huggingface_hub import CommitOperationDelete, HfApi

    token = os.environ.get('HF_TOKEN') or None
    api = HfApi(token=token)
    who = api.whoami()
    owner = repo_id.split('/')[0]
    user = who['name']
    orgs = {o['name'] for o in who.get('orgs', [])}
    if user != owner and owner not in orgs:
        die(f'authenticated as {user!r}, which does not own {owner!r}')

    api.create_repo(repo_id, repo_type='model', private=private, exist_ok=True)
    print(f'uploading {stage} -> https://huggingface.co/{repo_id}', flush=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type='model',
        folder_path=str(stage),
        commit_message=message,
        ignore_patterns=['.cache/**'],
    )

    staged = set(staged_files(stage))
    stale = sorted(set(api.list_repo_files(repo_id, repo_type='model')) - staged - {'.gitattributes'})
    if stale:
        api.create_commit(
            repo_id,
            repo_type='model',
            operations=[CommitOperationDelete(path_in_repo=p) for p in stale],
            commit_message=f'Remove {len(stale)} stale files',
        )
        print(f'removed {len(stale)} stale Hub files: {", ".join(stale)}', flush=True)

    print('verifying remote files', flush=True)
    info = api.model_info(repo_id, revision='main', files_metadata=True)
    remote = {s.rfilename: s for s in info.siblings or []}
    errors: list[str] = []
    report: dict[str, dict] = {}
    for rel in sorted(staged):
        size = (stage / rel).stat().st_size
        s = remote.get(rel)
        if s is None:
            errors.append(f'{rel}: missing on Hub')
            continue
        if s.size != size:
            errors.append(f'{rel}: size {s.size} on Hub, {size} staged')
        if s.lfs is not None and s.lfs.sha256 != sums[rel]:
            errors.append(f'{rel}: LFS sha256 {s.lfs.sha256} on Hub, {sums[rel]} staged')
        report[rel] = {'sha256': sums[rel], 'size': size}
    extra = sorted(set(remote) - staged - {'.gitattributes'})
    errors += [f'{p}: on Hub but not staged' for p in extra]
    if errors:
        die('remote verification failed:\n  ' + '\n  '.join(errors))

    out = PROJECT / 'reports' / 'hf-rsiv3-publish.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'repo': repo_id, 'revision': info.sha, 'files': report}, indent=2) + '\n')
    print(f'verified {len(report)} files; wrote {out}')
    print(f'done: https://huggingface.co/{repo_id} @ {info.sha}')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-dir', type=Path, default=PROJECT / 'es_runs' / 'rsi_v3')
    ap.add_argument('--weights', type=Path, default=None, help='override safetensors path')
    ap.add_argument('--stage', type=Path, default=PROJECT / 'work' / 'hf-rsiv3-release')
    ap.add_argument('--repo', default=DEFAULT_REPO)
    ap.add_argument('--private', action='store_true')
    ap.add_argument('--publish', action='store_true')
    ap.add_argument('--message', default='Publish Squidling RSI v3 overlay release')
    a = ap.parse_args()

    weights = a.weights or (a.run_dir / 'squidling_rsi_v3_best.safetensors')
    sums = do_stage(a.run_dir.resolve(), weights.resolve(), a.stage)
    if a.publish:
        publish(a.stage, a.repo, a.private, sums, a.message)
    else:
        print('stage only; rerun with --publish to upload')
    return 0


if __name__ == '__main__':
    sys.exit(main())
