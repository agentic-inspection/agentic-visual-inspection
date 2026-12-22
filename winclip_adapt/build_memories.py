"""카테고리별 WinCLIP 메모리 만들기 (datasets.json 설정 기준). 기존 memory/ · memory_seed/ 구조와 같은 파일 형식.

memories/{dataset}/{category}/
  general/  일반 검사용: train 정상 전부 (검수 이미지 없음, 읽기 전용으로 사용)
  seed/     적응형 검사 초기 상태: train 정상 30 + test 결함 3 (wc_seed.py와 같은 규칙·난수) + demo_pool.json
  (adaptive/ 는 앱이 처음 쓸 때 seed/를 복사해서 만듦)
특징: cache/{category}_{train,test}.pt (실험과 같은 캐시, extract_cache.py로 만든 것)
확인:
  - general threshold = 실험 Q2의 결함 0장(정상 전부) threshold (analysis_defect_db/results/q2_per_image, 같은 정상 집합)
  - capsules seed = 기존 memory_seed (이미지 목록·threshold 동일)
실행 (도커 sdm_ollama): CUDA_VISIBLE_DEVICES=5 WINCLIP_DEVICE=cuda:0 python build_memories.py --category candle [--dataset visa] [--force]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(HERE, "datasets.json")))
Q2 = "/opt/agentic-visual-inspection/external/experiments/analysis_defect_db/results/q2_per_image/{}/seed0_eval.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=CFG["default_dataset"])
    ap.add_argument("--category", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ds = CFG["datasets"][a.dataset]
    cat_cfg = ds["categories"][a.category]
    os.environ["WINCLIP_CATEGORY"] = a.category        # wc_config는 import 시점에 카테고리를 읽음
    os.environ["WINCLIP_DATA_ROOT"] = ds["data_root"]
    sys.path.insert(0, HERE)
    import pandas as pd
    import torch
    import wc_config as config
    from extract_cache import load_cache
    from memory_bank import MemoryBank
    from scorer import AdaptiveScorer, batch_from_cache
    assert config.OBJECT_NAME == cat_cfg["object_name"], (config.OBJECT_NAME, cat_cfg)

    root = os.path.join(HERE, "memories", a.dataset, a.category)
    gdir, sdir = os.path.join(root, "general"), os.path.join(root, "seed")
    train, test = load_cache("train"), load_cache("test")

    # ---- general: train 정상 전부 ----
    if a.force or not os.path.exists(os.path.join(gdir, "normal_scores.json")):
        t0 = time.time()
        sc = AdaptiveScorer(MemoryBank())
        normals = [i for i in range(len(train["image_ids"])) if int(train["labels"][i]) == 0]
        with torch.no_grad():
            for i in normals:
                one = batch_from_cache(train, [i])
                iid = one.image_ids[0]
                sc.bank.add_normal(iid, {lv: v[0] for lv, v in one.feats.items()},
                                   {"source": "general_build", "image_path": train["image_paths"][i]})
                sc.text_store[iid] = {"text_map": {k: v[0].cpu() for k, v in one.text_map.items()},
                                      "global_text": float(one.global_text[0])}
            sc.rebuild_loo()
            sc.refresh()
        tmp = gdir + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        sc.save(tmp)
        shutil.rmtree(gdir, ignore_errors=True)
        os.replace(tmp, gdir)
        thr = sc.state.threshold
        msg = f"[{a.category} general] 정상 {sc.bank.count('normal')}장, λ {sc.state.lam:.4f}, threshold {thr:.5f}"
        q2 = Q2.format(a.category)
        if os.path.exists(q2):
            ref = pd.read_csv(q2).query("n_defect == 0").threshold.iloc[0]
            msg += f" (실험 Q2 결함 0장 {ref:.5f}, 차이 {abs(thr - ref):.1e})"
            assert abs(thr - ref) < 1e-3, "실험 threshold와 다름"
        print(msg, f"{time.time() - t0:.0f}s", flush=True)
        del sc
        torch.cuda.empty_cache()

    # ---- seed: wc_seed.py와 같은 규칙 ----
    s = ds["memory"]["seed"]
    if a.force or not os.path.exists(os.path.join(sdir, "demo_pool.json")):
        rng = random.Random(s["rng_seed"])
        tr_idx = list(range(len(train["image_ids"])))
        bad_idx = [i for i in range(len(test["image_ids"])) if int(test["labels"][i]) == 1]
        good_idx = [i for i in range(len(test["image_ids"])) if int(test["labels"][i]) == 0]
        rng.shuffle(tr_idx)
        rng.shuffle(bad_idx)
        seed_n, seed_d = tr_idx[:s["normals"]], bad_idx[:s["defects"]]
        sc = AdaptiveScorer(MemoryBank())
        sc.refresh()
        for i in seed_n:
            sc.add_reviewed(batch_from_cache(train, [i]), is_defect=False,
                            record={"source": "seed", "image_path": train["image_paths"][i]})
        for i in seed_d:
            sc.add_reviewed(batch_from_cache(test, [i]), is_defect=True,
                            record={"source": "seed", "image_path": test["image_paths"][i]})
        tmp = sdir + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        sc.save(tmp)
        n0 = s["normals"]
        pool = [{"image_id": train["image_ids"][i], "path": train["image_paths"][i], "label": 0}
                for i in tr_idx[n0:n0 + s["pool_train_normals"]]]
        pool += [{"image_id": test["image_ids"][i], "path": test["image_paths"][i], "label": 0} for i in good_idx]
        pool += [{"image_id": test["image_ids"][i], "path": test["image_paths"][i], "label": 1}
                 for i in bad_idx[s["defects"]:]]
        rng.shuffle(pool)
        with open(os.path.join(tmp, "demo_pool.json"), "w") as f:
            json.dump(pool, f, ensure_ascii=False, indent=1)
        shutil.rmtree(sdir, ignore_errors=True)
        os.replace(tmp, sdir)
        msg = (f"[{a.category} seed] 정상 {sc.bank.count('normal')} / 결함 {sc.bank.count('defect')}, "
               f"threshold {sc.state.threshold:.3f}, 데모 풀 {len(pool)}장")
        old = os.path.join(HERE, "memory_seed")
        if a.category == "capsules" and os.path.exists(os.path.join(old, "images.json")):
            same = json.load(open(os.path.join(old, "images.json"))) == json.load(open(os.path.join(sdir, "images.json")))
            old_thr = json.load(open(os.path.join(old, "normal_scores.json")))["threshold"]
            msg += f" | 기존 memory_seed와 이미지 목록 {'같음' if same else '다름'}, threshold {old_thr:.3f}"
            assert same and abs(old_thr - sc.state.threshold) < 1e-3
        print(msg, flush=True)


if __name__ == "__main__":
    main()
