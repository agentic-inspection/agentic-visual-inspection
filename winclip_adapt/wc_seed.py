"""데모용 미리 채운 메모리(memory_seed/)와 데모 이미지 풀(demo_pool.json) 만들기.

- 미리 채운 메모리: train 정상 SEED_NORMALS장 + test 결함 SEED_DEFECTS장을 검수된 상태로 적재
- 데모 풀: 위에서 쓰지 않은 이미지 중 train 정상 일부 + test 정상 전부 + test 결함 나머지를 섞음
  (결함이 자주 나오도록 결함 비율 약 40%)

실행 (도커 sdm_ollama): python wc_seed.py
"""
from __future__ import annotations

import json
import os
import random
import shutil

import wc_config as config
import wc_data as data
from extract_cache import load_cache
from memory_bank import MemoryBank
from scorer import AdaptiveScorer, batch_from_cache
from wc_engine import POOL_PATH, SEED_DIR

SEED_NORMALS = 30
SEED_DEFECTS = 3
POOL_TRAIN_NORMALS = 90
RNG_SEED = 0


def main():
    rng = random.Random(RNG_SEED)
    train, test = load_cache("train"), load_cache("test")
    tr_idx = list(range(len(train["image_ids"])))
    bad_idx = [i for i in range(len(test["image_ids"])) if int(test["labels"][i]) == 1]
    good_idx = [i for i in range(len(test["image_ids"])) if int(test["labels"][i]) == 0]
    rng.shuffle(tr_idx)
    rng.shuffle(bad_idx)
    seed_n, seed_d = tr_idx[:SEED_NORMALS], bad_idx[:SEED_DEFECTS]

    if os.path.isdir(SEED_DIR):
        shutil.rmtree(SEED_DIR)
    sc = AdaptiveScorer(MemoryBank())
    sc.refresh()
    for i in seed_n:
        sc.add_reviewed(batch_from_cache(train, [i]), is_defect=False,
                        record={"source": "seed", "image_path": train["image_paths"][i]})
    for i in seed_d:
        sc.add_reviewed(batch_from_cache(test, [i]), is_defect=True,
                        record={"source": "seed", "image_path": test["image_paths"][i]})
    sc.save(SEED_DIR)

    pool = [{"image_id": train["image_ids"][i], "path": train["image_paths"][i], "label": 0}
            for i in tr_idx[SEED_NORMALS:SEED_NORMALS + POOL_TRAIN_NORMALS]]
    pool += [{"image_id": test["image_ids"][i], "path": test["image_paths"][i], "label": 0} for i in good_idx]
    pool += [{"image_id": test["image_ids"][i], "path": test["image_paths"][i], "label": 1}
             for i in bad_idx[SEED_DEFECTS:]]
    rng.shuffle(pool)
    with open(POOL_PATH, "w") as f:
        json.dump(pool, f, ensure_ascii=False, indent=1)

    st = sc.state
    n_bad = sum(p["label"] for p in pool)
    print(f"[seed] 정상 {sc.bank.count('normal')} / 결함 {sc.bank.count('defect')} 적재, "
          f"λ {st.lam:.2f}, threshold {st.threshold:.3f}, active={st.active} → {SEED_DIR}")
    print(f"[pool] {len(pool)}장 (결함 {n_bad}, {n_bad / len(pool):.0%}) → {POOL_PATH}")


if __name__ == "__main__":
    main()
