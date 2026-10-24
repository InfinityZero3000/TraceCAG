import argparse
import json
import os
import sys
import time

sys.path.insert(0, "/app")
from metrics_text import exact_match, token_f1  # noqa: E402

from hipporag import HippoRAG  # noqa: E402
from hipporag.utils.config_utils import BaseConfig  # noqa: E402


def load_dataset(path: str, n: int | None) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows[:n] if n else rows


def recall_at_k(retrieved_docs: list[str], supporting_titles: list[str]) -> float:
    """Fraction of gold passages actually retrieved.

    Matching must be against each document's own title, not the joined body
    text: docs are indexed as "Title: body", and on HotpotQA bridge questions
    one passage's body names the other passage's title by construction — that
    IS the bridge. Scanning the joined text therefore credits a gold passage
    that was never retrieved. Measured on this 64-question set, 46.9% of gold
    titles appear in some other pool document's body, so the loose rule
    inflated recall on 76.6% of questions and was not comparable to the
    TRACE-CAG harness, which keys on selected-document identity.
    """
    if not supporting_titles:
        return 0.0
    retrieved_titles = {
        doc.split(":", 1)[0].strip().lower() for doc in retrieved_docs if doc
    }
    hits = sum(1 for title in supporting_titles if title.strip().lower() in retrieved_titles)
    return hits / len(supporting_titles)


def run(
    dataset_path: str,
    out_path: str,
    n: int | None,
    model: str,
    save_root: str,
    start: int = 0,
) -> None:
    rows = load_dataset(dataset_path, None)
    rows = rows[start : start + n if n else None]
    groq_keys = [k.strip() for k in os.environ.get("GROQ_API_KEYS", "").split(",") if k.strip()]
    if not groq_keys:
        raise RuntimeError("GROQ_API_KEYS (comma-separated) must be set for key rotation")

    results = []
    sums = {"em": 0.0, "f1": 0.0, "recall5": 0.0, "index_s": 0.0, "qa_s": 0.0}

    for i, row in enumerate(rows):
        # Round-robin a fresh Groq key per question so one question's OpenIE
        # burst (10 docs -> ~20 LLM calls) doesn't alone blow past a single
        # key's RPM/TPM and get its chunks dropped (observed on n=2 smoke test
        # with a single key: several "RateLimitError" chunk drops).
        os.environ["OPENAI_API_KEY"] = groq_keys[i % len(groq_keys)]
        question = row["text"]
        gold_answer = row["output"]["answer"]
        supporting_titles = row["metadata"].get("supporting_titles", [])
        docs = [f"{d['title']}: {d['text']}" for d in row["metadata"]["context_docs"]]

        save_dir = os.path.join(save_root, f"q_{i:03d}")
        config = BaseConfig(
            llm_name=model,
            llm_base_url="https://api.groq.com/openai/v1",
            embedding_model_name="facebook/contriever",
            save_dir=save_dir,
            retrieval_top_k=5,
            linking_top_k=5,
            qa_top_k=5,
            max_retry_attempts=8,
            max_new_tokens=256,
        )

        t0 = time.time()
        try:
            hr = HippoRAG(global_config=config)
            # Groq qwen3.6 defaults to <think> reasoning; "/no_think" (old qwen3-32b
            # trick) no longer suppresses it. reasoning_effort="none" is the current
            # Groq-side control (verified via direct curl against this exact model).
            hr.llm_model.llm_config.generate_params["reasoning_effort"] = "none"
            hr.index(docs=docs)
            t_index = time.time() - t0

            # Per-phase token budget. Indexing fires ~20 short OpenIE calls per
            # question, so a large cap there reserves TPM it never uses and
            # triggers Groq rate limiting (measured: 692 RateLimitErrors and
            # 32/64 rows failed at a global 2048 cap). QA is one call against a
            # CoT prompt ("Thought: ... Answer: ...") and genuinely needs room —
            # at 256 it was truncated mid-thought and never reached "Answer:".
            # Must set max_completion_tokens, NOT max_tokens: infer() does
            # `params['max_tokens'] = params.pop('max_completion_tokens')` for any
            # non-GPT model (openai_gpt.py:184), so a max_tokens injected here is
            # silently overwritten by the config's value and the patch no-ops.
            hr.llm_model.llm_config.generate_params["max_completion_tokens"] = 1024
            t0 = time.time()
            solutions, _responses, _metadata = hr.rag_qa(queries=[question])
            t_qa = time.time() - t0

            solution = solutions[0]
            answer = solution.answer or ""
            retrieved_docs = solution.docs or []
            error = None
        except Exception as exc:  # noqa: BLE001
            t_index = time.time() - t0
            t_qa = 0.0
            answer = ""
            retrieved_docs = []
            error = f"{type(exc).__name__}: {exc}"

        em = exact_match(answer, (gold_answer,))
        f1 = token_f1(answer, (gold_answer,))
        r5 = recall_at_k(retrieved_docs, supporting_titles)

        sums["em"] += em
        sums["f1"] += f1
        sums["recall5"] += r5
        sums["index_s"] += t_index
        sums["qa_s"] += t_qa

        record = {
            # Absolute dataset index, not batch-relative: multi-day runs slice
            # rows[start:start+n], so a bare enumerate() index makes every batch
            # restart at 0 and silently mis-joins against the dataset later.
            "idx": start + i,
            "question": question,
            "gold": gold_answer,
            "answer": answer,
            "em": em,
            "f1": round(f1, 4),
            "recall5": round(r5, 4),
            "index_latency_s": round(t_index, 2),
            "qa_latency_s": round(t_qa, 2),
            "error": error,
        }
        results.append(record)
        print(
            f"[{i + 1}/{len(rows)}] EM={em} F1={f1:.2f} R@5={r5:.2f} "
            f"idx={t_index:.1f}s qa={t_qa:.1f}s err={error} ans={answer!r}",
            flush=True,
        )

        with open(out_path, "w") as f:
            n_done = i + 1
            summary = {k: (v / n_done if k != "index_s" and k != "qa_s" else v) for k, v in sums.items()}
            summary["n_done"] = n_done
            summary["n_total"] = len(rows)
            json.dump({"summary": summary, "results": results}, f, indent=2)

    print("=== FINAL SUMMARY ===", flush=True)
    n_total = len(rows) or 1
    final_summary = {
        "n": len(rows),
        "em": sums["em"] / n_total,
        "f1": sums["f1"] / n_total,
        "recall5": sums["recall5"] / n_total,
        "mean_index_latency_s": sums["index_s"] / n_total,
        "mean_qa_latency_s": sums["qa_s"] / n_total,
    }
    print(json.dumps(final_summary, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--start", type=int, default=0, help="resume index for multi-day runs")
    ap.add_argument("--model", default="qwen/qwen3.6-27b")
    ap.add_argument("--save-root", default="/data/hippo_saves")
    args = ap.parse_args()
    run(args.dataset, args.out, args.n, args.model, args.save_root, start=args.start)
