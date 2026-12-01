"""The deploy gate of `gpubox deploy --from-run` (ML review finding 2, made generic: M1c ruling R7). Pure; the seed is
fixed, so every render agrees."""

import json
import math
import random

MIN_UNITS, MIN_DELTA, RESAMPLES, SEED, MAX_UNITS = 50, 0.0, 1000, 0, 10_000
EVAL_FILE, EVAL_CAP = "eval.json", 4 << 20
OVERRIDE = "deploy anyway"  # the words gpubox approve takes for a plan whose gate failed (R9)
VERDICTS = ("passed", "failed", "insufficient-evidence", "incomplete", "invalid", "missing")


def lower_bound(diffs: list[float], *, resamples: int = RESAMPLES, seed: int = SEED) -> float:
    """The 2.5th percentile of the resampled mean difference (a percentile bootstrap over units)."""
    rng, n = random.Random(seed), len(diffs)  # noqa: S311 - a deterministic bootstrap, not security
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)]


def _invalid(why: str) -> dict:
    return {"verdict": "invalid", "why": why}


def verdict(body: bytes | None, test_sha256: str) -> dict:
    if body is None:
        return {"verdict": "missing", "why": f"the run wrote no {EVAL_FILE}"}
    if len(body) > EVAL_CAP:
        return _invalid(f"{EVAL_FILE} is over {EVAL_CAP} bytes")
    try:
        d = json.loads(body, parse_int=float)  # a huge int becomes inf, rejected below
    except (ValueError, RecursionError):
        return _invalid(f"{EVAL_FILE} isn't JSON")
    if not isinstance(d, dict) or d.get("v") != 1 or not isinstance(d.get("metric"), str):
        return _invalid(f"{EVAL_FILE} isn't a v 1 eval with a metric name")
    us, hib = d.get("units"), d.get("higher_is_better")
    if not isinstance(us, list) or not isinstance(hib, bool) or len(us) > MAX_UNITS:
        return _invalid(f"units must be a list of at most {MAX_UNITS}, higher_is_better a boolean")
    ok = all(
        isinstance(u, dict)
        and isinstance(u.get("id"), str)
        and all(
            isinstance(u.get(k), int | float) and not isinstance(u.get(k), bool) and math.isfinite(u[k])
            for k in ("base", "tuned")
        )
        for u in us
    )
    if not ok or len({u["id"] for u in us}) != len(us):
        return _invalid("every unit needs a unique id and finite base and tuned scores")
    if not test_sha256 or d.get("test_sha256") != test_sha256:
        return _invalid("it scored another file than the run's planned test file")
    sign, n = (1 if hib else -1), len(us)
    diffs = [sign * (u["tuned"] - u["base"]) for u in us]
    lower = lower_bound(diffs) if n else None
    out = {
        "metric": d["metric"][:64],
        "higher_is_better": hib,
        "n": n,
        "min_units": MIN_UNITS,
        "min_delta": MIN_DELTA,
        "base": sum(u["base"] for u in us) / n if n else None,
        "tuned": sum(u["tuned"] for u in us) / n if n else None,
        "delta": sum(diffs) / n if n else None,
        "lower": lower,
    }
    if not all(math.isfinite(out[k] or 0) for k in ("base", "tuned", "delta", "lower")):
        return _invalid("the scores overflow when averaged")
    if d.get("complete") is not True:
        return {
            **out,
            "verdict": "incomplete",
            "why": "the eval is marked incomplete (the run was stopped, or base and tuned scored different units)",
        }
    if n < MIN_UNITS:
        return {**out, "verdict": "insufficient-evidence", "why": f"{n} units < {MIN_UNITS}"}
    if lower is None or not lower > MIN_DELTA:  # lower is set once n >= MIN_UNITS
        return {**out, "verdict": "failed", "why": f"the 95% lower bound {out['lower']:+.4f} <= {MIN_DELTA:+.2f}"}
    return {**out, "verdict": "passed", "why": f"the 95% lower bound {out['lower']:+.4f} > {MIN_DELTA:+.2f}"}


def passed(g: dict | None) -> bool:
    return g is None or g.get("verdict") == "passed"


def line(g: dict) -> str:
    """One line of the verdict; a deploy --from-run's names the job whose output and eval it is (train.run_output)."""
    head = f"{g['verdict']} for {g['job']}" if g.get("job") else g["verdict"]
    if not g.get("n"):  # no units parsed (invalid, missing, or empty)
        return f"{head}: {g['why']}"
    return (
        f"{head}: {g['metric']} base {g['base']:.4g} -> tuned {g['tuned']:.4g} "
        f"(n={g['n']} units, gain {g['delta']:+.4g}; {g['why']})"
    )
