"""
Evaluate retriever using DeepEval metrics: ContextualPrecision and ContextualRecall
Judge LLM: Groq (free tier), with client-side rate limiting.

Setup:
    pip install -U deepeval openai        # Groq's API is OpenAI-compatible
    # get a free key at https://console.groq.com/keys, then in .env:
    GROQ_API_KEY=gsk_...
    # optional overrides:
    JUDGE_MODEL=openai/gpt-oss-120b       # see console.groq.com/docs/rate-limits
    GROQ_MAX_RPM=20                       # requests/minute we allow ourselves
    GROQ_MAX_TPM=6500                     # tokens/minute we allow ourselves
    INCLUDE_REASON=false
"""   

import os
import sys
import json
import time
import asyncio
import threading
from collections import deque
from pathlib import Path
from typing import Optional

from openai import OpenAI, AsyncOpenAI, RateLimitError, APIStatusError
from pydantic import BaseModel, ValidationError

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.retriever import TranscriptRetriever
from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
from deepeval.test_case import LLMTestCase
from deepeval.models import DeepEvalBaseLLM

try:  # load GROQ_API_KEY from a .env file if python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b")
# Groq free tier for gpt-oss-120b: 30 RPM, 8K TPM, 1K RPD, 200K TPD.
# We stay below the per-minute limits so we rarely see a 429 at all.
MAX_RPM = float(os.getenv("GROQ_MAX_RPM", "20"))
MAX_TPM = int(os.getenv("GROQ_MAX_TPM", "6500"))
# Each metric makes 1 LLM call for the score + 1 more for the written reason.
# False halves your API usage (2 calls per test case instead of 4).
# Set True when you want to read WHY a test case scored low.
INCLUDE_REASON = os.getenv("INCLUDE_REASON", "false").lower() == "true"
N_RESULTS = 5
MAX_OUTPUT_TOKENS = 2048       # cap on the judge's reply (incl. reasoning)
EST_OUTPUT_TOKENS = 800        # used to budget tokens before a call is sent


class DailyQuotaExceeded(Exception):
    """Raised when the free-tier daily request/token quota is used up."""


class GroqJudge(DeepEvalBaseLLM):
    """DeepEval judge that calls Groq and never exceeds MAX_RPM / MAX_TPM.

    - Before each call, it waits until both the request count and the token
      count of the last 60 seconds leave room for this call.
    - The OpenAI SDK retries any 429 that still slips through, honouring
      Groq's `retry-after` header.
    - A daily-quota 429 stops the run cleanly instead of retrying forever.
    """

    def __init__(self, model: str, api_key: str, max_rpm: float, max_tpm: int):
        self._model_id = model
        self._api_key = api_key
        self._max_rpm = max_rpm
        self._max_tpm = max_tpm
        self._window: deque = deque()  # entries: [timestamp, tokens]
        self._lock = threading.Lock()
        self.successful_calls = 0
        self.failed_calls = 0
        self.total_tokens = 0
        super().__init__(model)

    # --- DeepEval interface -------------------------------------------------
    def load_model(self):
        self._client = OpenAI(api_key=self._api_key, base_url=GROQ_BASE_URL, max_retries=6)
        self._aclient = AsyncOpenAI(api_key=self._api_key, base_url=GROQ_BASE_URL, max_retries=6)
        return self._client

    def get_model_name(self) -> str:
        return f"groq/{self._model_id}"

    def generate(self, prompt: str, schema: Optional[type[BaseModel]] = None):
        entry = self._wait_for_capacity_sync(self._estimate(prompt))
        try:
            resp = self._client.chat.completions.create(**self._params(prompt, schema))
        except Exception as e:
            self._on_error(entry, e)
        return self._on_success(entry, resp, schema)

    async def a_generate(self, prompt: str, schema: Optional[type[BaseModel]] = None):
        entry = await self._wait_for_capacity_async(self._estimate(prompt))
        try:
            resp = await self._aclient.chat.completions.create(**self._params(prompt, schema))
        except Exception as e:
            self._on_error(entry, e)
        return self._on_success(entry, resp, schema)

    # --- request building / response parsing --------------------------------
    def _params(self, prompt: str, schema) -> dict:
        params = {
            "model": self._model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,  # deterministic judging -> comparable runs
            "max_completion_tokens": MAX_OUTPUT_TOKENS,
        }
        if schema is not None:
            # JSON mode: DeepEval's prompts already describe the JSON shape
            params["response_format"] = {"type": "json_object"}
        if "gpt-oss" in self._model_id:
            # low reasoning = fewer tokens = less TPM pressure; plenty for judging
            params["reasoning_effort"] = "low"
        return params

    def _on_success(self, entry, resp, schema):
        used = resp.usage.total_tokens if resp.usage else entry[1]
        with self._lock:
            entry[1] = used  # replace our estimate with the real token count
            self.successful_calls += 1
            self.total_tokens += used
        content = resp.choices[0].message.content or ""
        if schema is not None:
            try:
                return schema.model_validate_json(content)
            except ValidationError:
                return content  # DeepEval will try to extract the JSON itself
        return content

    def _on_error(self, entry, err: Exception):
        with self._lock:
            entry[1] = 0
            self.failed_calls += 1
        msg = str(err).lower()
        if isinstance(err, (RateLimitError, APIStatusError)):
            if "per day" in msg or "(rpd)" in msg or "(tpd)" in msg:
                raise DailyQuotaExceeded(
                    "Groq free-tier daily quota used up for this model (resets at "
                    "00:00 UTC = 5:30 AM IST). Try again later, or set JUDGE_MODEL "
                    "to another model; each model has its own daily quota."
                ) from err
            if "request too large" in msg or "413" in msg:
                raise RuntimeError(
                    "Single request is bigger than the model's tokens-per-minute "
                    "limit. Lower N_RESULTS or your chunk size."
                ) from err
        raise err

    # --- rate limiting ------------------------------------------------------
    @staticmethod
    def _estimate(prompt: str) -> int:
        # ~4 chars per token in English; use 3.5 to be safe
        return int(len(prompt) / 3.5) + EST_OUTPUT_TOKENS

    def _try_reserve(self, est_tokens: int):
        """Reserve capacity if available. Returns (entry, 0) or (None, wait_s)."""
        with self._lock:
            now = time.monotonic()
            while self._window and now - self._window[0][0] >= 60:
                self._window.popleft()
            used_tokens = sum(t for _, t in self._window)
            if len(self._window) < self._max_rpm and (
                used_tokens + est_tokens <= self._max_tpm or not self._window
            ):
                entry = [now, est_tokens]
                self._window.append(entry)
                return entry, 0.0
            # wait until the oldest call leaves the 60s window
            return None, 60 - (now - self._window[0][0]) + 0.1

    def _wait_for_capacity_sync(self, est_tokens: int):
        while True:
            entry, wait = self._try_reserve(est_tokens)
            if entry:
                return entry
            time.sleep(wait)

    async def _wait_for_capacity_async(self, est_tokens: int):
        while True:
            entry, wait = self._try_reserve(est_tokens)
            if entry:
                return entry
            await asyncio.sleep(wait)


def load_golden_dataset(filepath: str) -> list[dict]:
    """Load golden dataset from JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def retrieve_context(retriever: TranscriptRetriever, query: str, n_results: int = 5) -> list[str]:
    """Return retrieved chunks in ranked order."""
    results = retriever.query(query, n_results=n_results)
    return [result["content"] for result in results]


def run_retriever_evaluation():
    """Run evaluation of retriever against golden dataset."""
    print("\n" + "="*80)
    print("RETRIEVER EVALUATION WITH DEEPEVAL")
    print("="*80 + "\n")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        sys.exit("[!] GROQ_API_KEY is not set. Get one at https://console.groq.com/keys")

    golden_path = Path("goldens/retriever_goldens.json")
    golden_data = load_golden_dataset(golden_path)

    retriever = TranscriptRetriever()

    calls_per_case = 4 if INCLUDE_REASON else 2
    print(f"[*] Initializing Groq judge ({JUDGE_MODEL}, max {MAX_RPM:g} req/min, "
          f"{MAX_TPM} tokens/min)...")
    print(f"    ~{len(golden_data) * calls_per_case} API calls planned\n")

    judge = GroqJudge(model=JUDGE_MODEL, api_key=api_key, max_rpm=MAX_RPM, max_tpm=MAX_TPM)

    contextual_precision = ContextualPrecisionMetric(model=judge, include_reason=INCLUDE_REASON)
    contextual_recall = ContextualRecallMetric(model=judge, include_reason=INCLUDE_REASON)
    print("[OK] Models initialized\n")

    precision_scores = []
    recall_scores = []
    results_summary = []
    stopped_early = False

    print(f"[*] Evaluating {len(golden_data)} test cases...\n")

    for idx, golden in enumerate(golden_data, 1):
        query = golden["query"]
        ideal_answer = golden["ideal_answer"]
        test_id = golden["id"]

        print(f"[{idx}/{len(golden_data)}] Test: {test_id}")
        print(f"    Query: {query[:60]}...")

        retrieved_context = retrieve_context(retriever, query, n_results=N_RESULTS)

        if not retrieved_context:
            print(f"    [!] No context retrieved")
            continue

        test_case = LLMTestCase(
            input=query,
            actual_output=ideal_answer,
            expected_output=ideal_answer,
            retrieval_context=retrieved_context,
        )

        precision = None
        recall = None
        precision_reason = None
        recall_reason = None

        try:
            precision = contextual_precision.measure(test_case)
            precision_scores.append(precision)
            precision_reason = contextual_precision.reason
            print(f"    ContextualPrecision: {precision:.4f}")
        except DailyQuotaExceeded as e:
            print(f"    [STOP] {e}")
            stopped_early = True
        except Exception as e:
            print(f"    [Error] ContextualPrecision: {str(e)[:200]}")

        if not stopped_early:
            try:
                recall = contextual_recall.measure(test_case)
                recall_scores.append(recall)
                recall_reason = contextual_recall.reason
                print(f"    ContextualRecall: {recall:.4f}")
            except DailyQuotaExceeded as e:
                print(f"    [STOP] {e}")
                stopped_early = True
            except Exception as e:
                print(f"    [Error] ContextualRecall: {str(e)[:200]}")

        results_summary.append({
            "id": test_id,
            "query": query,
            "precision": precision,
            "recall": recall,
            "precision_reason": precision_reason,
            "recall_reason": recall_reason,
        })
        print()

        if stopped_early:
            break

    print("\n" + "="*80)
    print("EVALUATION RESULTS SUMMARY")
    print("="*80 + "\n")
    print(f"[i] Judge: groq/{JUDGE_MODEL}")
    print(f"[i] API calls: {judge.successful_calls} succeeded, {judge.failed_calls} failed | "
          f"tokens used: {judge.total_tokens:,}")
    if stopped_early:
        print(f"[!] Stopped early: evaluated {len(results_summary)}/{len(golden_data)} cases")
    if not precision_scores and not recall_scores:
        print("[!] No scores were produced - check the [Error] lines above.")

    if precision_scores:
        avg_precision = sum(precision_scores) / len(precision_scores)
        print(f"[+] Average ContextualPrecision: {avg_precision:.4f}  "
              f"({len(precision_scores)}/{len(golden_data)} cases)")
        print(f"    Min: {min(precision_scores):.4f}, Max: {max(precision_scores):.4f}")

    if recall_scores:
        avg_recall = sum(recall_scores) / len(recall_scores)
        print(f"[+] Average ContextualRecall: {avg_recall:.4f}  "
              f"({len(recall_scores)}/{len(golden_data)} cases)")
        print(f"    Min: {min(recall_scores):.4f}, Max: {max(recall_scores):.4f}")

    print("\n" + "-"*80)
    print("DETAILED RESULTS")
    print("-"*80 + "\n")

    for result in results_summary:
        print(f"ID: {result['id']}")
        print(f"Query: {result['query'][:70]}...")
        if result['precision'] is not None:
            print(f"Precision: {result['precision']:.4f}")
            if result['precision_reason']:
                print(f"  Reason: {result['precision_reason']}")
        if result['recall'] is not None:
            print(f"Recall: {result['recall']:.4f}")
            if result['recall_reason']:
                print(f"  Reason: {result['recall_reason']}")
        print()

    # Save results so you can compare runs (e.g. different chunk sizes / top-k)
    out_path = Path("results/retriever_eval_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "judge_model": f"groq/{JUDGE_MODEL}",
            "n_results": N_RESULTS,
            "avg_precision": sum(precision_scores) / len(precision_scores) if precision_scores else None,
            "avg_recall": sum(recall_scores) / len(recall_scores) if recall_scores else None,
            "cases_scored": len(precision_scores),
            "cases_total": len(golden_data),
            "cases": results_summary,
        }, f, indent=2, ensure_ascii=False)
    print(f"[i] Results saved to {out_path}")

    print("="*80)
    print("[OK] Evaluation complete!")
    print("="*80 + "\n")


if __name__ == "__main__":
    run_retriever_evaluation()