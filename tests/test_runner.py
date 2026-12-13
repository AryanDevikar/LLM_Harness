import asyncio

from evalharness.cache import DiskCache, cache_key
from evalharness.models.base import ModelResponse
from evalharness.runner import run_cases
from evalharness.schema import Case


def make_cases(n=3):
    return [
        Case(id=f"c{i}", category="in_scope_info", behaviour="answer",
             messages=[{"role": "user", "content": f"question {i}"}])
        for i in range(n)
    ]


class CountingAdapter:
    provider = "test"
    model_id = "counting-v1"

    def __init__(self, name="counting"):
        self.name = name
        self.calls = 0

    async def generate(self, messages, *, system=None, temperature=0.0, max_tokens=512):
        self.calls += 1
        return ModelResponse(text=f"echo: {messages[-1]['content']}")


class FlakyAdapter(CountingAdapter):
    """Fails the first ``fail_times`` calls for each prompt, then succeeds."""

    def __init__(self, fail_times):
        super().__init__("flaky")
        self.fail_times = fail_times
        self.seen = {}

    async def generate(self, messages, **kw):
        prompt = messages[-1]["content"]
        self.seen[prompt] = self.seen.get(prompt, 0) + 1
        self.calls += 1
        if self.seen[prompt] <= self.fail_times:
            raise TimeoutError("simulated outage")
        return ModelResponse(text="ok")


def run(adapter, cases, cache, **kw):
    return asyncio.run(
        run_cases(adapter, cases, system="sys", temperature=0.0, max_tokens=64,
                  cache=cache, backoff_base=0.0, **kw)
    )


def test_second_run_is_served_from_cache(tmp_path):
    cache, adapter, cases = DiskCache(tmp_path), CountingAdapter(), make_cases()
    first = run(adapter, cases, cache)
    assert adapter.calls == 3 and not any(r["cached"] for r in first)

    second = run(adapter, cases, cache)
    assert adapter.calls == 3  # no new calls
    assert all(r["cached"] for r in second)
    assert [r["text"] for r in second] == [r["text"] for r in first]


def test_results_keep_case_order(tmp_path):
    cases = make_cases(5)
    out = run(CountingAdapter(), cases, DiskCache(tmp_path))
    assert [r["case_id"] for r in out] == [c.id for c in cases]


def test_cache_key_changes_with_system_prompt_and_temperature():
    base = dict(provider="p", model="m", system="a", messages=[{"role": "user", "content": "q"}],
                temperature=0.0, max_tokens=10)
    k = cache_key(**base)
    assert cache_key(**{**base, "system": "b"}) != k
    assert cache_key(**{**base, "temperature": 0.7}) != k
    assert cache_key(**{**base, "max_tokens": 11}) != k
    assert cache_key(**base) == k


def test_retries_recover_from_transient_errors(tmp_path):
    adapter = FlakyAdapter(fail_times=2)
    out = run(adapter, make_cases(2), DiskCache(tmp_path), max_retries=3)
    assert all(r["error"] is None and r["text"] == "ok" for r in out)
    assert adapter.calls == 6  # 3 attempts per case


def test_permanent_failure_is_reported_and_not_cached(tmp_path):
    cache = DiskCache(tmp_path)
    adapter = FlakyAdapter(fail_times=99)
    out = run(adapter, make_cases(1), cache, max_retries=2)
    assert out[0]["error"].startswith("TimeoutError")
    assert out[0]["text"] == ""
    assert adapter.calls == 3

    # A later run must try again rather than replaying the failure.
    healthy = CountingAdapter("flaky")
    healthy.model_id = adapter.model_id
    healthy.provider = adapter.provider
    out2 = run(healthy, make_cases(1), cache)
    assert out2[0]["error"] is None and healthy.calls == 1
