"""Pinned, arm-independent train and held-out native disturbance schedules."""
import hashlib
import itertools
import json
from pathlib import Path
import random

DESIGN = Path(__file__).with_name("study_design.json")


def read_design():
    return json.loads(DESIGN.read_bytes())


def stream_seed(*indices):
    key = json.dumps(indices, separators=(",", ":"), ensure_ascii=True).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (2**31 - 1)


def scenario(design, split, index, seed):
    if seed not in design["seed_ids"]:
        raise ValueError("unregistered training seed")
    sites = design["sites"]
    pairs = list(itertools.product(sites, repeat=2))
    if split == "train":
        if not 0 <= index < design["train_episodes"]:
            raise IndexError(index)
        block, j = divmod(index, len(pairs))
        random.Random(stream_seed(split, seed, block)).shuffle(pairs)
        location, restricted = pairs[j]
        rng = random.Random(stream_seed("event", split, seed, index))
        kw = rng.choice(design["train_load_kw"])
    else:
        magnitudes = design["test_panels_kw"][split]
        if not 0 <= index < len(pairs) * len(magnitudes):
            raise IndexError(index)
        strength, j = divmod(index, len(pairs))
        location, restricted = pairs[j]
        kw = magnitudes[strength]
        rng = random.Random(stream_seed("event", design["test_panels_seed"][split], index))
    start = rng.choice((22, 23, 24))
    stop = start + rng.choice((10, 11, 12))
    limit_start = start + rng.choice((1, 2, 3))
    limit_stop = min(stop, limit_start + rng.choice((5, 7, 9)))
    result = dict(split=split, index=index, disturbance_site=location,
                event=dict(start=start, stop=stop, kw=kw), limited_site=restricted,
                limit_start=limit_start, limit_stop=limit_stop,
                episode_seed=stream_seed("policy-draw", split, seed, index))
    if split == "train":
        first_slow_after_pulse = 2 * (start // 2 + 1)
        result["earliest_focus_slot"] = first_slow_after_pulse + 2 * (stream_seed("focus", seed, index) % 2)
    return result


def apply_limit(cfg, case, slot):
    limit = 0. if case["limit_start"] <= slot < case["limit_stop"] else 4.
    cfg["storage_action_limit_kw"][case["limited_site"]] = limit
