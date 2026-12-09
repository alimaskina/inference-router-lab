"""Four-config inference routing lab. Run with Python 3.10+."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import statistics
import time
from urllib.request import Request, urlopen

CONFIGS = {
    "base": {"prefix_cache": False, "ngram": False},
    "cache": {"prefix_cache": True, "ngram": False},
    "spec": {"prefix_cache": False, "ngram": True},
    "both": {"prefix_cache": True, "ngram": True},
}

# (shared-prefix fraction, full-rewrite fraction, concurrency)
SPLITS = {
    "dev": [(0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
            (.25, .75, 4), (.75, .25, 4), (.5, .5, 2), (.75, .75, 2)],
    "test": [(.1, .2, 2), (.9, .15, 2), (.15, .9, 2), (.9, .9, 2),
             (.35, .7, 4), (.7, .35, 4), (.55, .6, 4), (.65, .65, 1)],
}


def profiles(split):
    for index, (shared, rewrite, concurrency) in enumerate(SPLITS[split]):
        yield {
            "id": f"{split}-{index + 1:02}",
            "shared_prefix_fraction": shared,
            "full_rewrite_fraction": rewrite,
            "concurrency": concurrency,
            "context_lines": 128,
        }


def workload(profile, count):
    """Return (prompt, expected source or line, max output tokens) requests."""
    shared_count = round(count * profile["shared_prefix_fraction"])
    rewrite_flags = [i < round(count * profile["full_rewrite_fraction"]) for i in range(count)]
    shared_flags = [i < shared_count for i in range(count)]
    rng = random.Random(profile["id"])
    rng.shuffle(rewrite_flags)
    rng.shuffle(shared_flags)
    for index, (shared, full) in enumerate(zip(shared_flags, rewrite_flags)):
        tag = "common" if shared else str(index)
        # Unique per profile and per non-shared request, at the beginning.
        reference = f"# Context for {profile['id']} / {tag}\n" + "\n".join(
            f"def helper_{n}(value): return value + {n}" for n in range(profile["context_lines"])
        )
        lines = [f"value_{n} = {n + index}" for n in range(24)]
        changed = lines.copy()
        changed[12] = f"value_12 = {1000 + index}"
        mode = "Return the entire updated source." if full else "Return only the updated assignment line."
        prompt = (
            f"{reference}\n\n"
            f"In the file below, set value_12 to {1000 + index}. {mode} "
            f"Output Python code only.\n\n" + "\n".join(lines) + "\n\nUpdated code:\n"
        )
        yield prompt, "\n".join(changed) if full else changed[12], 256 if full else 24


def normalized_code(value):
    value = value.strip()
    if value.startswith("```"):
        value = re.sub(r"^```[^\n]*\n|\n```$", "", value).strip()
    return [line.strip() for line in value.splitlines() if line.strip()]


def p95(values):
    values = sorted(values)
    return values[math.ceil(.95 * len(values)) - 1]


def mock_result(profile, config_id):
    """Synthetic numbers for a CPU smoke run. They are never GPU evidence."""
    config = CONFIGS[config_id]
    shared = profile["shared_prefix_fraction"]
    rewrite = profile["full_rewrite_fraction"]
    concurrency = profile["concurrency"]
    latency = 75 + 200 * rewrite + 12 * concurrency
    if config["prefix_cache"]:
        latency += 24 - 95 * shared
    if config["ngram"]:
        latency += 31 + 9 * concurrency - 125 * rewrite
    if config_id == "both":
        latency += 31 * concurrency * shared * rewrite - 15
    return {"config_id": config_id, "p95_ms": round(latency, 2), "quality": 1.0}


def measured_result(profile, config_id, base_url, model, count, repeats, timeout):
    url = base_url.rstrip("/") + "/completions"
    headers = {"Content-Type": "application/json"}
    if os.getenv("VLLM_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]

    def complete(job):
        prompt, expected, limit = job
        payload = {"model": model, "prompt": prompt, "max_tokens": limit, "temperature": 0}
        request = Request(url, data=json.dumps(payload).encode(), headers=headers)
        start = time.perf_counter()
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
        latency = (time.perf_counter() - start) * 1000
        correct = normalized_code(result["choices"][0]["text"]) == normalized_code(expected)
        return latency, correct

    latencies = []
    matches = 0
    with ThreadPoolExecutor(max_workers=profile["concurrency"]) as executor:
        # Warm the shared prefix once before each steady-state measurement.
        # Replicate-specific prefixes keep unique prompts cold in every repetition.
        for rep in range(repeats):
            replica = dict(profile, id=f"{profile['id']}-rep{rep}")
            replicate_jobs = list(workload(replica, count))
            for job in replicate_jobs:
                if job[0].startswith(f"# Context for {replica['id']} / common\n"):
                    complete((job[0], job[1], 1))
                    break
            for latency, match in executor.map(complete, replicate_jobs):
                latencies.append(latency)
                matches += match
    return {
        "config_id": config_id,
        "p95_ms": round(p95(latencies), 3),
        "quality": round(matches / len(latencies), 6),
        "requests": len(latencies),
    }


def select(rows, min_quality):
    feasible = [row for row in rows if row["quality"] >= min_quality]
    return min(feasible, key=lambda row: row["p95_ms"], default=None)


def fixed_policy(profile, configs, observations):
    return next(config_id for config_id in configs
                if config_id not in {row["config_id"] for row in observations})


def rule_policy(profile, configs, observations):
    cache = profile["shared_prefix_fraction"] >= .5
    spec = profile["full_rewrite_fraction"] >= .5
    preferred = "both" if cache and spec else "cache" if cache else "spec" if spec else "base"
    order = [preferred] + [config_id for config_id in CONFIGS if config_id != preferred]
    tried = {row["config_id"] for row in observations}
    return next(config_id for config_id in order if config_id not in tried)


def evaluate(split, book, policy, budget, min_quality):
    regrets = []
    misses = 0
    hits = 0
    skipped = 0
    details = []
    for profile in profiles(split):
        rows = book[profile["id"]]
        oracle = select(rows.values(), min_quality)
        if oracle is None:
            skipped += 1
            continue
        observations = []
        for _ in range(budget):
            # Omit split and row ID. Pass only observable features and prior trials.
            features = {key: value for key, value in profile.items() if key != "id"}
            config_id = policy(features, {key: value.copy() for key, value in CONFIGS.items()},
                               [row.copy() for row in observations])
            if not isinstance(config_id, str) or config_id not in CONFIGS:
                raise ValueError(f"Unknown config ID: {config_id!r}")
            if config_id in {row["config_id"] for row in observations}:
                raise ValueError(f"Repeated config ID: {config_id}")
            observations.append(rows[config_id])
        chosen = select(observations, min_quality)
        if chosen is None:
            misses += 1
        else:
            regret = 100 * (chosen["p95_ms"] / oracle["p95_ms"] - 1)
            regrets.append(regret)
            hits += math.isclose(regret, 0, abs_tol=1e-8)
        details.append({"profile": profile["id"], "tested": [r["config_id"] for r in observations],
                        "selected": chosen["config_id"] if chosen else None,
                        "oracle": oracle["config_id"]})
    return {"profiles": len(details), "no_feasible_config": skipped,
            "quality_failures": misses, "oracle_hits": hits,
            "median_regret_pct": round(statistics.median(regrets), 2) if regrets else None,
            "details": details}


def server_command(config_id, model, port):
    config = CONFIGS[config_id]
    command = ["vllm", "serve", model, "--host", "127.0.0.1", "--port", str(port),
               "--served-model-name", "toy-coder", "--max-model-len", "8192",
               "--enable-prefix-caching" if config["prefix_cache"] else "--no-enable-prefix-caching"]
    if config["ngram"]:
        command += ["--speculative-config", json.dumps({
            "method": "ngram", "num_speculative_tokens": 5,
            "prompt_lookup_min": 3, "prompt_lookup_max": 5,
        })]
    return shlex.join(command)


def print_json(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)
    serve = sub.add_parser("server-command")
    serve.add_argument("config", choices=CONFIGS)
    serve.add_argument("model", help="Path to one local checkpoint")
    serve.add_argument("--port", type=int, default=8000)
    measure = sub.add_parser("measure")
    measure.add_argument("config", choices=CONFIGS)
    measure.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    measure.add_argument("--model", default="toy-coder")
    measure.add_argument("--requests", type=int, default=64)
    measure.add_argument("--repeats", type=int, default=2)
    measure.add_argument("--timeout", type=float, default=120)
    measure.add_argument("--out", type=Path, default=Path("measurements"))
    run = sub.add_parser("evaluate")
    run.add_argument("--policy", choices=("fixed", "rule", "student"), default="rule")
    run.add_argument("--split", choices=SPLITS, default="test")
    run.add_argument("--budget", type=int, choices=(1, 2), default=1)
    run.add_argument("--min-quality", type=float, default=.8)
    run.add_argument("--measurements", type=Path)
    args = parser.parse_args()
    if args.step == "server-command":
        print(server_command(args.config, args.model, args.port))
        return
    if args.step == "measure":
        if args.requests < 1 or args.repeats < 1 or args.timeout <= 0:
            parser.error("requests, repeats and timeout must be positive")
        rows = {}
        for split in SPLITS:
            for profile in profiles(split):
                print(f"Measuring {args.config} / {profile['id']}", flush=True)
                rows[profile["id"]] = measured_result(profile, args.config, args.base_url, args.model,
                                                       args.requests, args.repeats, args.timeout)
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / f"{args.config}.json"
        path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        print(path)
        return

    if not 0 <= args.min_quality <= 1:
        parser.error("--min-quality must be between 0 and 1")
    if args.policy == "student":
        from router import choose_config
        policy = choose_config
    else:
        policy = {"fixed": fixed_policy, "rule": rule_policy}[args.policy]
    book = {p["id"]: {} for p in profiles(args.split)}
    if args.measurements:
        for config_id in CONFIGS:
            path = args.measurements / f"{config_id}.json"
            if not path.is_file():
                parser.error(f"Missing measurements: {path}")
            rows = json.loads(path.read_text(encoding="utf-8"))
            for profile_id in book:
                book[profile_id][config_id] = rows[profile_id]
    else:
        for profile in profiles(args.split):
            book[profile["id"]] = {config_id: mock_result(profile, config_id) for config_id in CONFIGS}
    try:
        result = evaluate(args.split, book, policy, args.budget, args.min_quality)
    except (NotImplementedError, ValueError) as error:
        parser.error(str(error))
    print_json({"source": "measurements" if args.measurements else "synthetic_mock",
                "policy": args.policy, "budget": args.budget, **result})


if __name__ == "__main__":
    main()
