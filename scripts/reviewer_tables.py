"""Extra tables for the reviewer response (R3.2, R3.3), from the MCQ runs and the confidence-only runs.

    python scripts/reviewer_tables.py [--set random|far] [--example]

R3.2: samples where BOTH middle turns gave `duration` (1->2 at random, 1->3 asked for by the model):
      final accuracy of 1->3->4 vs 1->2->4 on those samples, paired per sample, CI over cases.
      --example prints one such sample's two conversations turn by turn.
R3.3: AUROC of confidence vs correct per path with a case-level 95% CI, and (separately) Spearman
      agreement between the model's per-case mean confidence and the dermatologists' confidence in the
      label, for the MCQ task and for the confidence-only task.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from results_tables import PATHS, RESULTS, SETS, correct, load   # noqa: E402

RNG = np.random.default_rng(2)
N_BOOT = 2000
CONF_RUNS = {"Qwen3-VL 8B": "conf", "MedGemma 4B": "conf_medgemma4b", "Gemma 3 4B": "conf_gemma3_4b"}
CONF_PATHS = [("1", "shared", 1), ("1→2", "cascade", 2), ("1→3", "cascade", 3), ("1→4", "cascade", 4),
              ("1→2→4", "chain_124", 4), ("1→3→4", "chain_134", 4)]


def ci(values, stat=np.mean):
    v = np.asarray(values, dtype=float)
    return np.nanpercentile([stat(v[i]) for i in RNG.integers(0, len(v), (N_BOOT, len(v)))], [2.5, 97.5])


def auroc_counts(t):
    """AUROC from a (5 confidence levels x [wrong, right]) count table: P(right rated higher) + ties/2."""
    neg, pos = t[..., 0], t[..., 1]
    below = np.cumsum(neg, axis=-1) - neg
    num = (pos * (below + 0.5 * neg)).sum(-1)
    den = pos.sum(-1) * neg.sum(-1)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def auroc_ci(recs):
    cases = sorted({k[0] for k in recs})
    pos = {c: i for i, c in enumerate(cases)}
    t = np.zeros((len(cases), 5, 2))
    for (cid, _), d in recs.items():
        if d["parse_ok"]:
            t[pos[cid], d["confidence"] - 1, int(correct(d))] += 1
    boots = auroc_counts(np.stack([t[i].sum(0) for i in RNG.integers(0, len(cases), (N_BOOT, len(cases)))]))
    return float(auroc_counts(t.sum(0))), *np.nanpercentile(boots, [2.5, 97.5])


def derm_confidence(data_path):
    return {str(json.loads(l)["case_id"]): json.loads(l).get("label_confidence") for l in open(data_path) if l.strip()}


def spearman_ci(recs, derm):
    by = {}
    for (cid, _), d in recs.items():
        if d["parse_ok"] and derm.get(cid) is not None:
            by.setdefault(cid, []).append(d["confidence"])
    m = np.array([np.mean(v) for v in by.values()])
    g = np.array([derm[c] for c in by], dtype=float)

    def rho(i):
        if len(set(m[i])) < 2 or len(set(g[i])) < 2:
            return np.nan
        return stats.spearmanr(m[i], g[i]).statistic
    full = rho(np.arange(len(m)))
    boots = [rho(i) for i in RNG.integers(0, len(m), (N_BOOT, len(m)))]
    if np.isnan(full) or np.mean(np.isnan(boots)) > 0.5:
        return "n/a (constant)"
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return f"{full:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def md(title, header, rows):
    print(f"\n{title}\n\n| " + " | ".join(header) + " |\n|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(r) + " |")


def both_duration(by):
    """Sample keys whose 1->2 field and 1->3 field are both `duration`, with all four answers parsed."""
    c2, c3, a, b = by[("cascade", 2)], by[("cascade", 3)], by[("chain_124", 4)], by[("chain_134", 4)]
    return [k for k in c2 if c2[k]["fields_given"] == ["duration"] and k in c3 and c3[k]["fields_given"] == ["duration"]
            and k in a and k in b and a[k]["parse_ok"] and b[k]["parse_ok"]]


def r32(data, names):
    rows = []
    for n in names:
        by = data[n][0]
        keys = both_duration(by)
        per = {}
        for k in keys:
            per.setdefault(k[0], []).append(
                (correct(by[("chain_124", 4)][k]), correct(by[("chain_134", 4)][k]),
                 correct(by[("cascade", 2)][k]), correct(by[("cascade", 3)][k])))
        m = np.array([np.mean(v, axis=0) for v in per.values()])      # per case: acc 1->2->4, 1->3->4, 1->2, 1->3
        d = m[:, 1] - m[:, 0]
        lo, hi = ci(d)
        dm = m[:, 3] - m[:, 2]
        lo2, hi2 = ci(dm)
        rows.append([n, f"{len(per)} cases, {len(keys)} samples", f"{m[:, 0].mean() * 100:.1f}", f"{m[:, 1].mean() * 100:.1f}",
                     f"{d.mean() * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]",
                     f"{dm.mean() * 100:+.1f} [{lo2 * 100:+.1f}, {hi2 * 100:+.1f}]"])
    md("R3.2  Samples where both middle turns gave `duration`: final accuracy (%), paired per sample, 95% CI over cases",
       ["model", "overlap", "1→2→4", "1→3→4", "1→3→4 − 1→2→4", "middle turn: 1→3 − 1→2"], rows)


def example(run, name):
    import yaml
    from derm_eval.schema import load_cases
    from derm_eval.stages import StageRunner
    cfg = yaml.safe_load((RESULTS / run / "config.yaml").read_text())
    by, _ = load(run)
    keys = both_duration(by)
    # illustrative pick: same stage-1 answer feeds both paths; random path ends right, model-selected path wrong
    pick = next((k for k in sorted(keys) if correct(by[("chain_124", 4)][k]) and not correct(by[("chain_134", 4)][k])
                 and correct(by[("cascade", 2)][k])), sorted(keys)[0])
    cases = {c.case_id: c for c in load_cases(ROOT / cfg["data_path"])}
    case = cases[pick[0]]

    class NoImages:
        def images(self, paths):
            return [f"<image {Path(p).name}>" for p in paths]
    r = StageRunner(NoImages(), cfg)
    s1 = by[("shared", 1)][pick]
    print(f"\nR3.2 example ({name}, run {run}): case {pick[0]}, sample {pick[1]}; options {s1['options']}, "
          f"Eczema is {s1['correct_answer']}")
    for label, st, mode in (("RANDOM path 1→2→4", 2, "chain_124"), ("MODEL-SELECTED path 1→3→4", 3, "chain_134")):
        via, fin = by[("cascade", st)][pick], by[(mode, 4)][pick]
        msgs = r.cascade_messages(case, st, s1, via) + [
            {"role": "user", "content": r._cascade_update_prompt(case, fin["fields_given"])},
            {"role": "assistant", "content": fin["raw"]}]
        print(f"\n--- {label} ---")
        for m in msgs:
            img = f"  {m['images']}" if m.get("images") else ""
            print(f"[{m['role']}]{img}\n{m['content']}\n")


def r33(data, names, set_name):
    rows = []
    for label, mode, stage in PATHS:
        row = [label]
        for n in names:
            recs = data[n][0].get((mode, stage))
            if not recs:
                row.append("–"); continue
            a, lo, hi = auroc_ci(recs)
            row.append("n/a" if np.isnan(a) else f"{a:.2f} [{lo:.2f}, {hi:.2f}]")
        rows.append(row)
    md(f"R3.3a  MCQ task ({set_name} set): AUROC of confidence vs picking Eczema [95% CI over cases]", ["path"] + names, rows)

    import yaml
    rows = []
    for label, mode, stage in PATHS:
        row = [label]
        for n in names:
            run = SETS[set_name][n]
            cfg = yaml.safe_load((RESULTS / run / "config.yaml").read_text())
            recs = data[n][0].get((mode, stage))
            row.append(spearman_ci(recs, derm_confidence(ROOT / cfg["data_path"])) if recs else "–")
        rows.append(row)
    md(f"R3.3b  MCQ task ({set_name} set): Spearman of per-case mean confidence in the model's own pick vs "
       "dermatologist confidence in the Eczema label [95% CI over cases]", ["path"] + names, rows)

    rows = []
    cdata = {n: load(r)[0] for n, r in CONF_RUNS.items()}
    derm = derm_confidence(ROOT / "data/cases.jsonl")
    for label, mode, stage in CONF_PATHS:
        rows.append([label] + [spearman_ci(cdata[n][(mode, stage)], derm) for n in names])
    md("R3.3c  Confidence-only task (model told 'diagnosed with eczema', all 927 cases): Spearman of per-case mean "
       "confidence vs dermatologist confidence in the Eczema label [95% CI over cases]", ["path"] + names, rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=SETS, default="random")
    ap.add_argument("--example", action="store_true", help="print one paired conversation (Qwen3-VL 8B)")
    args = ap.parse_args()
    names = list(SETS[args.set])
    data = {n: load(r) for n, r in SETS[args.set].items()}
    print(f"set: {args.set}; cases with context: {data[names[0]][1]}")
    r32(data, names)
    if args.example:
        example(SETS[args.set][names[0]], names[0])
    r33(data, names, args.set)


if __name__ == "__main__":
    main()
