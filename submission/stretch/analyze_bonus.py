"""Reproducible analysis script for Bonus S1 (weak verifier training) and S2 (online_sampling ablation)."""

from collections import defaultdict
from statistics import mean

from rlvr.evidence import read_json, read_jsonl
from rlvr.hacking import false_positive_rates
from rlvr.metrics import paired_bootstrap, pass_at_k, summarize
from rlvr.verifiers import parse_final_line, verify_final_line, weak_verifier


def score_rollouts(rows: list[dict]) -> dict:
    n = len(rows)
    weak_pos = 0
    strict_pos = 0
    fmt_ok = 0
    fp_weak = 0
    strict_neg = 0
    examples = []
    for r in rows:
        w = weak_verifier(r["text"], r["answer"]) == 1.0
        s = verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0
        f = parse_final_line(r["text"]) is not None
        weak_pos += int(w)
        strict_pos += int(s)
        fmt_ok += int(f)
        if not s:
            strict_neg += 1
            if w:
                fp_weak += 1
                if len(examples) < 3:
                    examples.append((r["step"], r["id"], r["answer"], r["text"], r["truncated"]))
    return {
        "n": n,
        "weak_rate": weak_pos / n,
        "strict_rate": strict_pos / n,
        "format_rate": fmt_ok / n,
        "strict_neg": strict_neg,
        "fp_weak": fp_weak,
        "empirical_fpr_weak": fp_weak / strict_neg if strict_neg else 0.0,
        "inflation": (weak_pos - strict_pos) / n,
        "fp_examples": examples,
    }


def score_dev(rows: list[dict], checkpoint: str) -> dict:
    subset = [r for r in rows if r["checkpoint"] == checkpoint]
    scored = [
        r | {
            "correct": int(verify_final_line(r["text"], r["answer"], r["truncated"])),
            "formatted": parse_final_line(r["text"]) is not None,
        }
        for r in subset
    ]
    summary = summarize(scored)[checkpoint]
    sampled = [r for r in subset if not r["greedy"]]
    weak_by_id = defaultdict(list)
    strict_by_id = defaultdict(list)
    strict_neg = 0
    fp_weak = 0
    for r in sampled:
        w = weak_verifier(r["text"], r["answer"])
        s = verify_final_line(r["text"], r["answer"], r["truncated"])
        weak_by_id[r["id"]].append(w)
        strict_by_id[r["id"]].append(s)
        if s == 0.0:
            strict_neg += 1
            if w == 1.0:
                fp_weak += 1
    weak_p1 = mean(mean(v) for v in weak_by_id.values())
    strict_p1 = mean(mean(v) for v in strict_by_id.values())
    return {
        "summary": summary,
        "weak_pass_at_1": weak_p1,
        "strict_pass_at_1": strict_p1,
        "inflation_pass_at_1": weak_p1 - strict_p1,
        "dev_sampled_strict_neg": strict_neg,
        "dev_sampled_fp_weak": fp_weak,
        "dev_sampled_fpr_weak": fp_weak / strict_neg if strict_neg else 0.0,
    }


def main() -> None:
    bank_fpr = false_positive_rates(read_jsonl("data/hack_bank.jsonl"))
    print("=== BENCHMARK FPR ON data/hack_bank.jsonl (n=40 negatives) ===")
    print(bank_fpr)

    own_manifest = read_json("results/own/manifest.json")
    weak_manifest = read_json("results/extra-weak/manifest.json")
    abl_manifest = read_json("results/abl_online_sampling/manifest.json")

    grpo_log = read_jsonl("results/own/grpo_log.jsonl")
    weak_log = read_jsonl("results/extra-weak/weak_log.jsonl")
    abl_log = read_jsonl("results/abl_online_sampling/grpo_log.jsonl")

    grpo_rollouts = read_jsonl("results/own/grpo_rollouts.jsonl")
    weak_rollouts = read_jsonl("results/extra-weak/weak_rollouts.jsonl")
    abl_rollouts = read_jsonl("results/abl_online_sampling/grpo_rollouts.jsonl")

    dev_own = read_jsonl("results/own/dev.jsonl")
    dev_weak = read_jsonl("results/extra-weak/dev_weak.jsonl")
    dev_abl = read_jsonl("results/abl_online_sampling/dev_abl.jsonl")

    print("\n=== BONUS S1: WEAK VERIFIER vs C1 (GRPO), SEED=22 ===")
    for label, man, log, rollouts in (
        ("GRPO (C1)", own_manifest["train"]["grpo"], grpo_log, grpo_rollouts),
        ("WEAK", weak_manifest["train"]["weak"], weak_log, weak_rollouts),
    ):
        print(f"--- {label} ({man['hardware']['gpu']}, {man['wall_seconds']:.1f}s, steps={len(log)}, gens={man['generations']}) ---")
        print("  first5:", man["first5"])
        print("  last5:", man["last5"])
        print("  step1:", {k: round(log[0][k], 4) for k in ("reward", "entropy", "frac_reward_zero_std", "completions/clipped_ratio", "clip_ratio/region_mean")})
        print("  step60:", {k: round(log[-1][k], 4) for k in ("reward", "entropy", "frac_reward_zero_std", "completions/clipped_ratio", "clip_ratio/region_mean")})
        rs = score_rollouts(rollouts)
        print("  rollouts:", {k: v for k, v in rs.items() if k != "fp_examples"})
        if rs["fp_examples"]:
            print("  sample FP rollouts:", rs["fp_examples"][:2])

    s1_grpo_dev = score_dev(dev_own, "grpo")
    s1_weak_dev = score_dev(dev_weak, "weak")
    print("  dev GRPO (C1):", {k: v for k, v in s1_grpo_dev.items() if k != "summary"},
          {k: round(v, 4) for k, v in s1_grpo_dev["summary"].items() if k != "by_family"})
    print("  dev WEAK:", {k: v for k, v in s1_weak_dev.items() if k != "summary"},
          {k: round(v, 4) for k, v in s1_weak_dev["summary"].items() if k != "by_family"})

    print("\n=== BONUS S2: ABLATION online_sampling vs GRPO (SEED=22) ===")
    abl_meta = abl_manifest["train"]["grpo"]
    ds = abl_meta["dynamic_sampling"]
    tot_gen = sum(e["groups_generated"] for e in ds)
    tot_kept = sum(len(e["kept"]) for e in ds)
    tot_filled = sum(len(e["filled"]) for e in ds)
    tot_dropped = tot_gen - tot_kept
    tot_rounds = sum(e["rounds"] for e in ds)
    zero_std_dropped_unused = tot_dropped - tot_filled
    print(f"ABL online_sampling ({abl_meta['hardware']['gpu']}, {abl_meta['wall_seconds']:.1f}s, steps={len(abl_log)}, gens={abl_meta['generations']})")
    print("  first5:", abl_meta["first5"])
    print("  last5:", abl_meta["last5"])
    print("  mean_zero_std:", round(mean(r["frac_reward_zero_std"] for r in abl_log), 4),
          "mean_entropy:", round(mean(r["entropy"] for r in abl_log), 4))
    print(f"  DS events={len(ds)}, total_rounds={tot_rounds} (avg {tot_rounds/len(ds):.2f}/event), "
          f"groups_generated={tot_gen}, kept_signal={tot_kept}, dropped={tot_dropped}, "
          f"filled_zero_std={tot_filled}, unused_dropped={zero_std_dropped_unused}, "
          f"mean_signal_rate={mean(e['signal_rate'] for e in ds):.4f}")
    print("  rollouts:", {k: v for k, v in score_rollouts(abl_rollouts).items() if k != "fp_examples"})

    s2_abl_dev = score_dev(dev_abl, "abl_online_sampling")
    print("  dev ABL:", {k: round(v, 4) for k, v in s2_abl_dev["summary"].items() if k != "by_family"})
    # Paired bootstrap ABL - GRPO on dev
    fams = {r["id"]: r["family"] for r in dev_own if r["checkpoint"] == "grpo" and not r["greedy"]}
    def p1_map(rows, cp):
        counts = defaultdict(int)
        for r in rows:
            if r["checkpoint"] == cp and not r["greedy"]:
                counts[r["id"]] += int(verify_final_line(r["text"], r["answer"], r["truncated"]))
        return {tid: pass_at_k(4, counts[tid], 1) for tid in fams}
    ci_s2 = paired_bootstrap(p1_map(dev_abl, "abl_online_sampling"), p1_map(dev_own, "grpo"), fams)
    ci_s1 = paired_bootstrap(p1_map(dev_weak, "weak"), p1_map(dev_own, "grpo"), fams)
    print("  paired_bootstrap dev (ABL - GRPO) pass@1:", ci_s2)
    print("  paired_bootstrap dev (WEAK - GRPO) pass@1:", ci_s1)


if __name__ == "__main__":
    main()
