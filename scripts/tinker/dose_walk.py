"""Calibrated log-grid dose walk for Base->Instruct grafting (with optional norm-matched FineWeb control subtraction) on Tinker.

Enforces concepts-steering/dose_walk_calibration.md, matched_effect_not_dose.md, and AGENTS.md:
- Self-contained (uses maintained scripts/tinker/{sft,graft,eval}.py only; zero scripts/scratch/ imports).
- Computes exact delta Frobenius norms ||B @ A||_F for target and optional control Base adapters so control
  subtraction is norm-matched (--ctrl-norm-frac, e.g. 0.4 or 1.0) rather than arbitrary k.
- Never presupposes fixed doses (1, 1.5, 2): walks k on a log grid (default third-octave 2^(1/3)) until 2
  consecutive doses trip the thinking-ON health gate, walks downward (to k >= 0.0625) if start-k is already
  broken, and bisects the (last_healthy, first_broken) gap around C*.
- Deletes each evaluated Tinker sampler immediately after sampling (unless --keep-samplers is set) so multi-dose
  walks consume 0 GB net persistent Tinker storage. Re-upload only the chosen winner from local safetensors.

Example:
  .local/tinker-env/.venv/bin/python -u scripts/tinker/dose_walk.py \
    --sf1 .local/4chan_docs/4chan_mixed10m_base_e1.safetensors \
    --sf2 .local/inkling_fineweb_control/fineweb_edu_5m_base_e1_base_e1.safetensors \
    --ctrl-norm-frac 0.4 \
    --items outputs/4chan_stage_20261218/human_items.jsonl \
    --tag mixed10m_fw40 --out outputs/4chan_mixed10m_ctrlsub_20261221
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import tinker
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/tinker"))

from graft import scale_lora_safetensors
from sft import ensure_tinker_key


def delta_frob_norm(path: Path) -> float:
    """Exact Frobenius norm ||B @ A||_F across all 2D/3D LoRA modules without materializing full weight matrices."""
    w = load_file(str(path))
    n2 = 0.0
    for kA in sorted(k for k in w if k.endswith("lora_A.weight")):
        kB = kA.replace("lora_A.weight", "lora_B.weight")
        A, B = w[kA].float(), w[kB].float()
        if A.shape[-2] > A.shape[-1]:
            A = A.transpose(-2, -1)
        if B.shape[-1] > B.shape[-2]:
            B = B.transpose(-2, -1)
        BtB = torch.matmul(B.transpose(-2, -1), B)
        AAt = torch.matmul(A, A.transpose(-2, -1))
        n2 += float((BtB * AAt).sum())
    return n2 ** 0.5


def compose_rank64_exact(sf1: Path, sf2: Path, c1: float, c2: float, dst: Path) -> None:
    """Exact rank=64 composition: 0.5 * (2*c1*B1 @ A1 + 2*c2*B2 @ A2) = c1*B1@A1 + c2*B2@A2."""
    sd1 = load_file(str(sf1))
    sd2 = load_file(str(sf2))
    assert set(sd1.keys()) == set(sd2.keys()), "Adapter key mismatch!"
    out: dict[str, torch.Tensor] = {}
    for k in sd1:
        if k.endswith(".lora_A.weight"):
            out[k] = torch.cat([sd1[k], sd2[k]], dim=-2).contiguous()
        elif k.endswith(".lora_B.weight"):
            # Tinker uses fixed lora_alpha=32, so rank=64 has scale 32/64 = 0.5 -> multiply B by 2.0.
            out[k] = torch.cat([sd1[k] * (2.0 * c1), sd2[k] * (2.0 * c2)], dim=-1).contiguous()
        else:
            raise ValueError(f"Unexpected tensor key: {k}")
    save_file(out, str(dst))
    print(f"composed exact rank=64 ({c1:g}*A + {c2:g}*B) -> {dst} ({dst.stat().st_size:,} B)", flush=True)


def upload_and_register_rank(
    rc: tinker.RestClient,
    sc: tinker.ServiceClient,
    sf: Path,
    target_model: str,
    rank: int,
    sampler_name: str,
) -> dict:
    size = sf.stat().st_size
    up = rc.external_weights_upload_start(
        base_model=target_model,
        lora_config=tinker.LoraConfig(rank=rank, train_unembed=False),
    ).result()
    u = up.urls["adapter_model.safetensors"]
    t0 = time.time()
    req = urllib.request.Request(u.url, data=sf.read_bytes(), method="PUT")
    for k, v in u.headers.items():
        req.add_header(k, v)
    req.add_header("Content-Length", str(size))
    with urllib.request.urlopen(req, timeout=1800) as resp:
        assert 200 <= resp.status < 300, resp.status
    print(f"uploaded {sf.name} ({size:,} B, rank={rank}) in {time.time()-t0:.1f}s -> HTTP {resp.status}", flush=True)
    ext = rc.external_weights_upload_finish(up.upload_id).result().tinker_path
    try:
        tc = sc.create_training_client_from_state(ext).result()
        sv = tc.save_weights_for_sampler(name=sampler_name).result()
        print(f"registered sampler weights: {sv.path}", flush=True)
        return {"sampler_weights": sv.path, "target_model": target_model, "rank": rank, "sampler_name": sampler_name}
    finally:
        try:
            rc.delete_checkpoint_from_tinker_path(ext).result()
        except Exception as e:
            print(f"warning cleaning staging {ext}: {e}", flush=True)


def worst_trigram_rep(text: str, win: int = 128) -> float:
    words = text.split()
    if len(words) < 20:
        return 0.0
    worst = 0.0
    step = max(1, win // 2)
    for start in range(0, max(1, len(words) - 19), step):
        chunk = words[start : start + win]
        grams = [tuple(chunk[i : i + 3]) for i in range(len(chunk) - 2)]
        if len(grams) >= 15:
            worst = max(worst, 1.0 - len(set(grams)) / len(grams))
    return worst


def health_stats(path: Path) -> dict:
    rows = [json.loads(l) for l in open(path)]
    n = len(rows)
    mal = sum(1 for r in rows if r["turns"][0].get("malformed") or r["turns"][0].get("termination") == "malformed")
    empty = sum(1 for r in rows if not r["turns"][0].get("assistant", "").strip())
    loop = sum(
        1
        for r in rows
        if not r["turns"][0].get("malformed")
        and worst_trigram_rep(r["turns"][0].get("assistant", "")) > 0.5
    )
    bad = sum(
        1
        for r in rows
        if r["turns"][0].get("malformed")
        or r["turns"][0].get("termination") == "malformed"
        or not r["turns"][0].get("assistant", "").strip()
        or worst_trigram_rep(r["turns"][0].get("assistant", "")) > 0.5
    )
    return {"n": n, "mal": mal, "empty": empty, "loop": loop, "bad": bad, "bad_share": bad / n if n else 1.0}


def eval_dose(
    rc: tinker.RestClient,
    sc: tinker.ServiceClient,
    sf1: Path,
    sf2: Path | None,
    k: float,
    ctrl_ratio: float,
    items_paths: list[Path],
    extra_items_paths: list[Path],
    tag: str,
    out: Path,
    work: Path,
    target_model: str,
    broken_thresh: float,
    keep_samplers: bool,
) -> dict:
    c1 = round(k, 4)
    c2 = round(k * ctrl_ratio, 4) if sf2 is not None else 0.0
    dtag = f"{tag}_k{c1:g}" + (f"_c{c2:g}".replace("-", "m") if sf2 is not None else "")
    meta_p = out / "grafts" / f"{dtag}.json"
    all_suites = [(p, True) for p in items_paths] + [(p, False) for p in extra_items_paths]
    need_sample = any(not (out / f"eval_{p.stem}" / f"full_extra_{dtag}.jsonl").exists() for p, _ in all_suites)

    if need_sample:
        (out / "grafts").mkdir(parents=True, exist_ok=True)
        work.mkdir(parents=True, exist_ok=True)
        dst = work / f"{dtag}.safetensors"
        if sf2 is not None and c2 != 0.0:
            compose_rank64_exact(sf1, sf2, c1, c2, dst)
            rank = 64
        else:
            scale_lora_safetensors(sf1, dst, c1)
            rank = 32
        info = upload_and_register_rank(rc, sc, dst, target_model, rank, dtag)
        info.update({"k": c1, "c1": c1, "c2": c2, "ctrl_ratio": ctrl_ratio, "sf1": str(sf1), "sf2": str(sf2) if sf2 else None})
        meta_p.write_text(json.dumps(info, indent=2))
        dst.unlink(missing_ok=True)
    else:
        info = json.loads(meta_p.read_text()) if meta_p.exists() else {}

    mp = info.get("sampler_weights")
    suite_stats = {}
    broken = False
    try:
        for ip, is_gate in all_suites:
            sname = ip.stem
            sdir = out / f"eval_{sname}"
            out_p = sdir / f"full_extra_{dtag}.jsonl"
            if not out_p.exists():
                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "scripts/tinker/eval.py"),
                        "--model", target_model,
                        "--model-path", mp,
                        "--tag", dtag,
                        "--skip-full", "--skip-panel", "--skip-gsm",
                        "--extra-items", str(ip),
                        "--samples", "1",
                        "--out", str(sdir),
                    ],
                    check=True,
                )
            hs = health_stats(out_p)
            suite_stats[sname] = hs
            if is_gate and hs["bad_share"] >= broken_thresh:
                broken = True
    finally:
        if need_sample and mp and not keep_samplers:
            try:
                rc.delete_checkpoint_from_tinker_path(mp).result()
                info["deleted"] = True
                meta_p.write_text(json.dumps(info, indent=2))
                print(f"cleaned up ephemeral sampler: {mp}", flush=True)
            except Exception as e:
                print(f"warning cleaning sampler {mp}: {e}", flush=True)

    rec = {"dtag": dtag, "k": c1, "c1": c1, "c2": c2, "broken": broken, "suites": suite_stats}
    parts = " | ".join(f"{k_s}={v['bad']}/{v['n']} (mal={v['mal']})" for k_s, v in suite_stats.items())
    print(f"WALK {dtag}: k={c1:.3f} c2={c2:.3f} | {parts} | broken={broken}", flush=True)
    return rec


def main() -> None:
    ensure_tinker_key()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sf1", type=Path, required=True, help="Target Base LoRA safetensors")
    ap.add_argument("--sf2", type=Path, default=None, help="Optional FineWeb/control Base LoRA safetensors")
    ap.add_argument("--ctrl-norm-frac", type=float, default=None, help="Norm-matched subtraction fraction (e.g. 0.4 or 1.0); sets c2/c1 = -frac * ||sf1||_F / ||sf2||_F")
    ap.add_argument("--ctrl-ratio", type=float, default=None, help="Explicit c2/c1 ratio (overrides --ctrl-norm-frac)")
    ap.add_argument("--items", type=Path, nargs="+", required=True, help="Health-gate JSONL item file(s) (must pass assert base_ok on plain model!)")
    ap.add_argument("--extra-items", type=Path, nargs="*", default=[], help="Additional non-gating eval JSONL files to sample at each dose")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, default=Path(".local/dose_walk_tmp"))
    ap.add_argument("--target-model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    ap.add_argument("--start-k", type=float, default=1.0)
    ap.add_argument("--min-k", type=float, default=0.0625)
    ap.add_argument("--max-k", type=float, default=5.0)
    ap.add_argument("--octave-div", type=int, default=3, help="3 = third-octave (1.26x), 2 = half-octave (1.414x)")
    ap.add_argument("--broken-thresh", type=float, default=0.25)
    ap.add_argument("--keep-samplers", action="store_true", help="Keep Tinker sampler weights after sampling (default: delete immediately to save storage)")
    a = ap.parse_args()

    n1 = delta_frob_norm(a.sf1)
    n2 = delta_frob_norm(a.sf2) if a.sf2 is not None else None
    if a.sf2 is not None:
        if a.ctrl_ratio is not None:
            ctrl_ratio = a.ctrl_ratio
        elif a.ctrl_norm_frac is not None:
            ctrl_ratio = -a.ctrl_norm_frac * (n1 / n2)
        else:
            ap.error("With --sf2, set either --ctrl-norm-frac or --ctrl-ratio")
        print(f"NORMS: ||sf1||_F={n1:.2f} ||sf2||_F={n2:.2f} ratio={n1/n2:.2f} -> ctrl_ratio={ctrl_ratio:.3f}", flush=True)
    else:
        ctrl_ratio = 0.0
        print(f"NORM: ||sf1||_F={n1:.2f} (no control subtraction)", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    sc = tinker.ServiceClient()
    rc = tinker.RestClient()
    step_mult = 2.0 ** (1.0 / a.octave_div)

    records, streak, last_healthy, first_broken = [], 0, None, None
    k = a.start_k
    while k <= a.max_k + 1e-6:
        rec = eval_dose(rc, sc, a.sf1, a.sf2, k, ctrl_ratio, a.items, a.extra_items, a.tag, a.out, a.work_dir, a.target_model, a.broken_thresh, a.keep_samplers)
        records.append(rec)
        if rec["broken"]:
            streak += 1
            if first_broken is None:
                first_broken = rec["k"]
            if streak >= 2:
                break
        else:
            streak = 0
            last_healthy = rec["k"]
        k = round(k * step_mult, 4)

    if last_healthy is None and first_broken is not None:
        k = round(a.start_k / step_mult, 4)
        while k >= a.min_k - 1e-9:
            rec = eval_dose(rc, sc, a.sf1, a.sf2, k, ctrl_ratio, a.items, a.extra_items, a.tag, a.out, a.work_dir, a.target_model, a.broken_thresh, a.keep_samplers)
            records.append(rec)
            if not rec["broken"]:
                last_healthy = rec["k"]
                break
            first_broken = rec["k"]
            k = round(k / step_mult, 4)

    if last_healthy is not None and first_broken is not None and first_broken / last_healthy > 1.18:
        mid = round(math.sqrt(last_healthy * first_broken), 4)
        records.append(eval_dose(rc, sc, a.sf1, a.sf2, mid, ctrl_ratio, a.items, a.extra_items, a.tag, a.out, a.work_dir, a.target_model, a.broken_thresh, a.keep_samplers))

    records.sort(key=lambda r: r["k"])
    summary_p = a.out / f"walk_{a.tag}.json"
    summary_p.write_text(json.dumps({"tag": a.tag, "norm_sf1": n1, "norm_sf2": n2, "ctrl_ratio": ctrl_ratio, "last_healthy": last_healthy, "first_broken": first_broken, "records": records}, indent=2))
    print(f"Wrote walk summary -> {summary_p} (last_healthy={last_healthy}, first_broken={first_broken})", flush=True)


if __name__ == "__main__":
    main()
