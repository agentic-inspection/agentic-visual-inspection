"""seed별 풀 / held-out 분할. 분할 목록은 JSON으로 저장해서 고정합니다.

- 풀 (순서대로 흘림): train 정상 전부 + test 결함 중 POOL_DEFECTS장, seed로 섞음
- held-out (평가 전용): test 정상 전부 + 나머지 test 결함
held-out 이미지는 MemoryBank(forbidden_ids=...)로 메모리 적재가 막힙니다.
"""
from __future__ import annotations

import json
import os
import random
from typing import Dict, List

import wc_config as config
import wc_data as data

POOL_DEFECTS = 50
SPLIT_DIR = os.path.join(config.OUTPUT_DIR, "splits")


def make_split(seed: int) -> Dict[str, List[str]]:
    train = data.list_split("train")
    test = data.list_split("test")
    bad = [s.image_id for s in test if s.label == 1]
    rng = random.Random(seed)
    rng.shuffle(bad)
    pool = [s.image_id for s in train if s.label == 0] + bad[:POOL_DEFECTS]
    rng.shuffle(pool)
    held_out = [s.image_id for s in test if s.label == 0] + sorted(bad[POOL_DEFECTS:])
    split = {"seed": seed, "pool": pool, "held_out": held_out}
    validate(split)
    return split


def validate(split: Dict[str, List[str]]):
    pool, held = set(split["pool"]), set(split["held_out"])
    assert len(pool) == len(split["pool"]) and len(held) == len(split["held_out"]), "중복 이미지"
    overlap = pool & held
    assert not overlap, f"풀과 held-out이 겹침: {sorted(overlap)[:5]}"


def load_or_make(seed: int) -> Dict[str, List[str]]:
    """처음 만들 때 저장하고, 이후에는 저장된 목록을 그대로 사용."""
    path = os.path.join(SPLIT_DIR, f"seed{seed}.json")
    if os.path.exists(path):
        with open(path) as f:
            split = json.load(f)
        validate(split)
        return split
    split = make_split(seed)
    os.makedirs(SPLIT_DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump(split, f, indent=1)
    return split
