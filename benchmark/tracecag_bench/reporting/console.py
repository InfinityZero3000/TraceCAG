from __future__ import annotations


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def print_summary(report: dict) -> None:
    print(f"Protocol: {report.get('protocol')}  Dataset: {report['dataset']['name']}")
    summaries = report.get("summaries") or {}
    for mode, summary in summaries.items():
        routing = summary["latency"].get("routing_overhead_mean_ms")
        routing_part = f" C_route={routing:.1f}ms" if routing is not None else ""
        ret = summary["retrieval"]
        print(
            f"{mode}: EM={summary['exact_match']:.1%} F1={summary['token_f1']:.1%} "
            f"RougeL={summary.get('rouge_l', 0.0):.1%} "
            f"R@5={pct(ret.get('recall_at_5'))} "
            f"Hit={summary['cache']['cache_hit_rate']:.1%} "
            f"Lat={summary['latency']['mean_ms']:.0f}ms{routing_part}"
        )
        print(
            f"    retrieval: R@1={pct(ret.get('recall_at_1'))} R@3={pct(ret.get('recall_at_3'))} "
            f"R@10={pct(ret.get('recall_at_10'))} P@5={pct(ret.get('precision_at_5'))} "
            f"MRR@5={pct(ret.get('mrr_at_5'))} nDCG@5={pct(ret.get('ndcg_at_5'))} "
            f"MAP@5={pct(ret.get('map_at_5'))}"
        )
        print(
            f"    multihop : hit@5={pct(ret.get('hit_at_5'))} "
            f"allSupport@5={pct(ret.get('all_support_at_5'))} "
            f"allSupport@10={pct(ret.get('all_support_at_10'))} "
            f"ansInCtx@5={pct(ret.get('answer_in_context_at_5'))} "
            f"window={ret.get('retrieved_count', 0.0):.1f}"
        )
        print(
            f"    answers  : extractive EM={pct(summary.get('exact_match_extractive'))} "
            f"F1={pct(summary.get('token_f1_extractive'))} (n={summary.get('n_extractive', 0)}) | "
            f"boolean EM={pct(summary.get('exact_match_boolean'))} (n={summary.get('n_boolean', 0)})"
        )
    if report.get("summary"):
        summary = report["summary"]
        print(
            f"Safety={summary['safe_reuse_precision']:.1%} "
            f"AdmRecall={summary['admissible_recall']:.1%} "
            f"Unsafe={summary['unsafe_acceptance_rate']:.1%} "
            f"RouteAcc={summary['route_accuracy']:.1%}"
        )
    if report.get("three_axis"):
        from .three_axis import render_markdown

        print("\nCost, speed, accuracy (reporting/three_axis.py):")
        print(render_markdown(report["three_axis"]))
    validation = report.get("run_validation") or {}
    print(f"Validation: {'PASS' if validation.get('passed') else 'FAIL'}")
