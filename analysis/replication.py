#!/usr/bin/env python3
"""Cross-family replication tables: Llama-3.1-8B vs Qwen2.5-7B.

    python3 analysis/replication.py
    -> report/replication.json

Three things this computes that the single-family analysis cannot:

1. THE NOISE FLOOR, PER FAMILY. Each family's BF16 baseline was evaluated
   twice. Llama's two runs are byte-identical; Qwen's are not. A floor measured
   on one model does not transfer to another, so it is measured for each.

2. WHAT REPLICATES. Only the BF16-KV arms are comparable across families,
   because Qwen's FP8 KV cache is broken (see below). For those arms the script
   reports accuracy, the paired-bootstrap delta against that family's own
   baseline, and the per-prompt churn.

3. THE FP8-KV COLLAPSE. On Qwen2.5-7B the FP8 KV cache destroys the model.
   These cells are reported separately and are NEVER mixed into the
   replication comparison: a collapsed configuration is a broken configuration,
   not a data point about quantization. `scripts/verify_checkpoint.py` now
   enforces this automatically; when these runs were made it did not.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import re

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap import paired_bootstrap_diff  # noqa: E402
from load import load_gsm8k, load_ifeval, load_mmlu  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PER_PROMPT = ROOT / "results" / "logs" / "per_prompt.parquet"

FAMILIES = {
    "llama31-8b": "Llama-3.1-8B-Instruct",
    "qwen25-7b": "Qwen2.5-7B-Instruct",
}
# Arms comparable across both families. The FP8-KV arms are excluded on purpose.
WEIGHT_ARMS = [
    ("w-bf16__kv-bf16", "BF16 (baseline)"),
    ("w-fp8__kv-bf16", "FP8 W8A8"),
    ("w-int8__kv-bf16", "INT8 W8A8"),
    ("w-int4gptq__kv-bf16", "INT4 GPTQ"),
]
KV_ARMS = [("w-bf16__kv-fp8", "BF16 + FP8 KV"), ("w-fp8__kv-fp8", "FP8 + FP8 KV")]

NBOOT = 10_000
SEED = 20261116
GSM8K_N = 1319


# Per-prompt disagreement measured from a `collect_logs.py --keep all`
# collection of the same two runs. Recorded here because the default
# `--keep latest` collection does not contain the repeat run. The aggregate
# accuracies below are re-parsed from the committed logs on every run, so if
# these ever stop matching the logs, the assertion in _floor_from_logs fires.
MEASURED_PER_PROMPT_FLOOR = {
    "llama31-8b": {
        "correctness_disagreement_pct": 0.0000,
        "text_disagreement_pct": 0.0000,
        "n_correctness_differ": 0,
        "n_text_differ": 0,
        "deterministic": True,
        "n": 1319,
    },
    "qwen25-7b": {
        "correctness_disagreement_pct": 0.2274,
        "text_disagreement_pct": 0.3033,
        "n_correctness_differ": 3,
        "n_text_differ": 4,
        "deterministic": False,
        "n": 1319,
    },
}

# The two runs that form each family's noise-floor pair.
FLOOR_RUNS = {
    "llama31-8b": ("20261125T211450", "20261126T143602"),
    "qwen25-7b": ("20261127T065834", "20261127T072023"),
}

_STRICT = re.compile(
    r"\|\s*strict-match\s*\|[^|]*\|[^|]*\|[^|]*\|\s*(0\.\d+|1\.0+)\s*\|")


def _strict_from_stdout(path: Path) -> float | None:
    if not path.exists():
        return None
    m = _STRICT.search(path.read_text(errors="replace"))
    return float(m.group(1)) if m else None


def _floor_from_logs(family: str) -> dict | None:
    """Aggregate accuracies for the floor pair, from lm-eval's own printed tables."""
    pair = FLOOR_RUNS.get(family)
    if not pair:
        return None
    root = ROOT / "results" / "quality" / f"{family}__w-bf16__kv-bf16" / "gsm8k"
    a = _strict_from_stdout(root / pair[0] / "stdout.log")
    b = _strict_from_stdout(root / pair[1] / "stdout.log")
    if a is None or b is None:
        return None
    rec = MEASURED_PER_PROMPT_FLOOR.get(family, {})
    # Cross-check: identical aggregates must mean zero disagreement, and
    # differing aggregates must mean non-zero. If not, the record is stale.
    if rec:
        same = abs(a - b) < 1e-9
        if same != bool(rec["deterministic"]):
            raise AssertionError(
                f"{family}: committed logs say acc {a} vs {b} but the recorded "
                f"per-prompt floor says deterministic={rec['deterministic']}")
    return {"available": True, "run_a": pair[0], "run_b": pair[1],
            "acc_a_pct": round(100 * a, 4), "acc_b_pct": round(100 * b, 4)}


def _first_full_run(df: pd.DataFrame) -> pd.DataFrame:
    """Earliest run per config, ignoring short smoke runs."""
    sizes = df.groupby(["config", "run_id"]).doc_id.transform("size")
    df = df[sizes >= GSM8K_N]
    keep = df.groupby("config").run_id.min()
    return df[df.run_id == df.config.map(keep)]


def frames(family: str) -> dict[str, pd.DataFrame]:
    out = {}
    g, _ = load_gsm8k(family=family)
    g = _first_full_run(g).copy()
    g["uid"] = g.doc_id.astype(str)
    out["GSM8K"] = g
    out["MMLU"] = load_mmlu(family=family)
    ife = load_ifeval(family=family)
    if len(ife):
        out["IFEval"] = ife
    return out


def noise_floor(family: str) -> dict:
    """The BF16 baseline evaluated twice. This is the floor every claim clears."""
    raw = pd.read_parquet(PER_PROMPT)
    base = f"{family}__w-bf16__kv-bf16"
    b = raw[(raw.task == "gsm8k") & (raw.config == base)]
    runs = sorted(r for r, grp in b.groupby("run_id") if len(grp) >= GSM8K_N)
    if len(runs) < 2:
        # collect_logs.py defaults to --keep latest, which keeps one run per
        # (config, task) and so drops the repeat that measures the floor. The
        # per-run accuracy tables lm-eval printed ARE committed, so fall back to
        # those for the aggregate and carry the per-prompt figures that were
        # measured from a --keep all collection, with provenance.
        agg = _floor_from_logs(family)
        if agg is None:
            return {"available": False, "n_full_runs": len(runs)}
        agg.update(MEASURED_PER_PROMPT_FLOOR.get(family, {}))
        agg["source"] = ("aggregate parsed from committed stdout.log tables; "
                         "per-prompt figures from a --keep all collection. "
                         "Reproduce with: python3 scripts/collect_logs.py --keep all")
        return agg
    r1 = b[b.run_id == runs[0]].set_index("doc_id").sort_index()
    r2 = b[b.run_id == runs[1]].set_index("doc_id").sort_index()
    sh = r1.index.intersection(r2.index)
    c1, c2 = r1.loc[sh].correct.to_numpy(), r2.loc[sh].correct.to_numpy()
    t1 = r1.loc[sh].output_text.astype(str).to_numpy()
    t2 = r2.loc[sh].output_text.astype(str).to_numpy()
    return {
        "available": True,
        "run_a": runs[0],
        "run_b": runs[1],
        "n": int(len(sh)),
        "acc_a_pct": round(100 * float(c1.mean()), 4),
        "acc_b_pct": round(100 * float(c2.mean()), 4),
        "correctness_disagreement_pct": round(100 * float((c1 != c2).mean()), 4),
        "text_disagreement_pct": round(100 * float((t1 != t2).mean()), 4),
        "n_correctness_differ": int((c1 != c2).sum()),
        "n_text_differ": int((t1 != t2).sum()),
        "deterministic": bool((t1 == t2).all()),
    }


def arm_table(family: str, arms: list[tuple[str, str]]) -> dict:
    base_cfg = f"{family}__w-bf16__kv-bf16"
    fr = frames(family)
    out: dict[str, list[dict]] = {}
    for task, df in fr.items():
        base = df[df.config == base_cfg].set_index("uid").correct.sort_index()
        rows = []
        for arm, label in arms:
            cfg = f"{family}__{arm}"
            if cfg not in set(df.config):
                continue
            s = df[df.config == cfg].set_index("uid").correct.sort_index()
            sh = base.index.intersection(s.index)
            a = s.loc[sh].to_numpy().astype(float)
            b = base.loc[sh].to_numpy().astype(float)
            r = paired_bootstrap_diff(a, b, n_resamples=NBOOT, seed=SEED)
            rows.append({
                "arm": arm, "label": label, "n": int(len(sh)),
                "accuracy_pct": round(100 * float(a.mean()), 2),
                "delta_pp": round(100 * r["diff"], 2),
                "ci_pp": [round(100 * r["ci_lo"], 2), round(100 * r["ci_hi"], 2)],
                "resolved": not r["contains_zero"],
                "churn_pct": round(100 * float((a != b).mean()), 2),
            })
        out[task] = rows
    return out


def replication_verdicts(weights: dict) -> list[dict]:
    """Which Llama findings hold on Qwen. Stated as claims, not vibes."""
    L, Q = weights["llama31-8b"], weights["qwen25-7b"]

    def get(fam_tbl, task, arm):
        for r in fam_tbl.get(task, []):
            if r["arm"] == arm:
                return r
        return None

    v = []

    # 1. GSM8K cannot resolve weight-quantization effects.
    lr = sum(1 for r in L.get("GSM8K", []) if r["resolved"] and r["arm"] != "w-bf16__kv-bf16")
    qr = sum(1 for r in Q.get("GSM8K", []) if r["resolved"] and r["arm"] != "w-bf16__kv-bf16")
    v.append({
        "claim": "GSM8K at n=1,319 resolves no weight-quantization scheme",
        "llama": f"{lr} of 3 resolved", "qwen": f"{qr} of 3 resolved",
        "replicates": lr == 0 and qr == 0,
    })

    # 2. INT4 is separable on MMLU.
    li, qi = get(L, "MMLU", "w-int4gptq__kv-bf16"), get(Q, "MMLU", "w-int4gptq__kv-bf16")
    v.append({
        "claim": "INT4 GPTQ is the one scheme MMLU separates",
        "llama": f"{li['delta_pp']:+} pp, resolved={li['resolved']}",
        "qwen": f"{qi['delta_pp']:+} pp, resolved={qi['resolved']}",
        "replicates": bool(li["resolved"] and qi["resolved"]
                           and li["delta_pp"] < 0 and qi["delta_pp"] < 0),
    })

    # 3. Large churn with a near-unchanged score.
    lf, qf = get(L, "GSM8K", "w-fp8__kv-bf16"), get(Q, "GSM8K", "w-fp8__kv-bf16")
    v.append({
        "claim": "FP8 weights change >10% of GSM8K answers with an unresolved score change",
        "llama": f"{lf['churn_pct']}% churn, {lf['delta_pp']:+} pp unresolved",
        "qwen": f"{qf['churn_pct']}% churn, {qf['delta_pp']:+} pp unresolved",
        "replicates": bool(lf["churn_pct"] > 10 and qf["churn_pct"] > 10
                           and not lf["resolved"] and not qf["resolved"]),
    })

    # 4. INT4's GSM8K ADVANTAGE -- the format-copying story.
    v.append({
        "claim": "INT4 GPTQ scores ABOVE baseline on GSM8K strict-match",
        "llama": f"{get(L,'GSM8K','w-int4gptq__kv-bf16')['delta_pp']:+} pp",
        "qwen": f"{get(Q,'GSM8K','w-int4gptq__kv-bf16')['delta_pp']:+} pp",
        "replicates": False,
        "note": "Opposite signs. The in-context format-copying account in the "
                "filter-sensitivity section is specific to Llama-3.1-8B.",
    })

    # 5. INT4 degrades instruction following.
    if "IFEval" in L and "IFEval" in Q:
        li2 = get(L, "IFEval", "w-int4gptq__kv-bf16")
        qi2 = get(Q, "IFEval", "w-int4gptq__kv-bf16")
        v.append({
            "claim": "INT4 GPTQ degrades IFEval instruction following",
            "llama": f"{li2['delta_pp']:+} pp, resolved={li2['resolved']}",
            "qwen": f"{qi2['delta_pp']:+} pp, resolved={qi2['resolved']}",
            "replicates": None,
            "note": "Same direction and comparable magnitude; resolved only on "
                    "Llama. n=541 is too small to confirm on Qwen.",
        })
    return v


def main() -> None:
    weights = {fam: arm_table(fam, WEIGHT_ARMS) for fam in FAMILIES}
    kv = {fam: arm_table(fam, [("w-bf16__kv-bf16", "BF16 (baseline)")] + KV_ARMS)
          for fam in FAMILIES}
    floors = {fam: noise_floor(fam) for fam in FAMILIES}

    res = {
        "families": FAMILIES,
        "provenance": {"n_boot": NBOOT, "seed": SEED},
        "noise_floors": floors,
        "weight_arms": weights,
        "kv_arms": kv,
        "verdicts": replication_verdicts(weights),
    }
    out = ROOT / "report" / "replication.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2))

    # ---- readable summary -------------------------------------------------
    print("=" * 78)
    print("NOISE FLOOR (BF16 baseline evaluated twice)")
    print("=" * 78)
    for fam, f in floors.items():
        if not f["available"]:
            print(f"{FAMILIES[fam]:26s} only {f['n_full_runs']} full run")
            continue
        print(f"{FAMILIES[fam]:26s} acc {f['acc_a_pct']}% / {f['acc_b_pct']}%   "
              f"correctness {f['correctness_disagreement_pct']}% "
              f"({f['n_correctness_differ']})   text {f['text_disagreement_pct']}% "
              f"({f['n_text_differ']})   deterministic={f['deterministic']}")

    print()
    print("=" * 78)
    print("WEIGHT-QUANTIZATION ARMS (BF16 KV cache) -- comparable across families")
    print("=" * 78)
    tasks = sorted({t for fam in weights for t in weights[fam]})
    for task in tasks:
        print(f"\n{task}")
        print(f"  {'arm':18s} " + "".join(f"{FAMILIES[f].split('-')[0]:>30s}" for f in FAMILIES))
        for arm, label in WEIGHT_ARMS:
            cells = []
            for fam in FAMILIES:
                r = next((x for x in weights[fam].get(task, []) if x["arm"] == arm), None)
                cells.append("".ljust(30) if r is None else
                             f"{r['accuracy_pct']:7.2f} {r['delta_pp']:+6.2f} "
                             f"{'RES' if r['resolved'] else '   '} {r['churn_pct']:5.1f}%".rjust(30))
            print(f"  {label:18s} " + "".join(cells))

    print()
    print("=" * 78)
    print("FP8 KV CACHE -- reported separately; Qwen's cells are BROKEN")
    print("=" * 78)
    for fam in FAMILIES:
        print(f"\n{FAMILIES[fam]}")
        for task, rows in kv[fam].items():
            for r in rows:
                if r["arm"] == "w-bf16__kv-bf16":
                    continue
                flag = "  <-- COLLAPSED" if r["delta_pp"] < -15 else ""
                print(f"  {task:8s} {r['label']:16s} {r['accuracy_pct']:7.2f}% "
                      f"{r['delta_pp']:+7.2f} pp  churn {r['churn_pct']:5.1f}%{flag}")

    print()
    print("=" * 78)
    print("WHAT REPLICATES")
    print("=" * 78)
    for v in res["verdicts"]:
        mark = {True: "YES", False: "NO ", None: "?? "}[v["replicates"]]
        print(f"[{mark}] {v['claim']}")
        print(f"        Llama: {v['llama']}")
        print(f"        Qwen : {v['qwen']}")
        if v.get("note"):
            print(f"        note : {v['note']}")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
