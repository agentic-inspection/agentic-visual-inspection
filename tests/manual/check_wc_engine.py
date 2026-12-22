"""데모 엔진 검증 (임시 메모리 폴더 사용). 실행: python test_wc_engine.py"""
from __future__ import annotations

# Keep legacy flat WinCLIP imports working after moving this manual check.
from pathlib import Path
import sys
WINCLIP_DIR = Path(__file__).resolve().parents[2] / "winclip_adapt"
sys.path.insert(0, str(WINCLIP_DIR))

import os
import shutil
import tempfile
import time

from extract_cache import load_cache
from scorer import batch_from_cache
from wc_engine import Engine
from wc_review import parse

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


tmp = tempfile.mkdtemp()
mem = os.path.join(tmp, "memory")
try:
    t0 = time.time()
    eng = Engine(memory_dir=mem)
    s0 = eng.status()
    check("1 시작 = 미리 채운 메모리", s0["n_normal"] == 30 and s0["n_defect"] == 3 and s0["active"],
          f"정상 {s0['n_normal']} / 결함 {s0['n_defect']}, threshold {s0['threshold']:.3f}, 로드 {time.time() - t0:.1f}s")
    check("2 데모 풀", len(eng.pool) == 247, f"{len(eng.pool)}장")

    # 3. 앱에서 직접 뽑은 feature 점수 = 캐시 feature 점수
    cache = {"train": load_cache("train"), "test": load_cache("test")}
    diffs = []
    for p in eng.pool[:6]:
        split = p["image_id"].split("/")[0]
        i = cache[split]["image_ids"].index(p["image_id"])
        live = eng.inspect(p["path"], p["image_id"], p["label"]).score
        cached = float(eng.scorer.score(batch_from_cache(cache[split], [i]))["image_score"][0])
        diffs.append(abs(live - cached))
    check("3 실시간 feature 점수 = 캐시 점수", max(diffs) < 0.02, f"최대 차이 {max(diffs):.4f}")

    # 4. 판정 시간
    t0 = time.time()
    ins = eng.inspect(eng.pool[10]["path"], eng.pool[10]["image_id"], eng.pool[10]["label"])
    dt = time.time() - t0
    check("4 판정 1장 시간", dt < 1.0, f"{dt:.2f}s, 판정 {'결함' if ins.is_defect else '정상'} (정답 "
          f"{'결함' if ins.gt_label else '정상'}), 의심 위치 {ins.info['peak_region']}")

    # 5. 채팅 검수 반영 → 메모리 증가, threshold 갱신, 디스크 저장
    act, label = parse("아니 정상이야" if ins.gt_label == 0 else "결함 맞아", ins.is_defect)
    r = eng.apply_review(ins, label)
    s1 = eng.status()
    key = "n_normal" if ins.gt_label == 0 else "n_defect"
    check("5 검수 반영", r["ok"] and s1[key] == s0[key] + 1 and os.path.exists(os.path.join(mem, "images.json")),
          f"{r['stored']} 저장, threshold {r['before']:.3f} → {r['after']:.3f}")
    check("6 같은 판정 두 번 검수 거부", not eng.apply_review(ins, label)["ok"])
    ins2 = eng.inspect(ins.image_path, ins.image_id, ins.gt_label)
    r2 = eng.apply_review(ins2, label)
    check("7 이미 메모리에 있는 이미지 재저장 거부", not r2["ok"] and ins2.info["in_memory"], r2.get("message", ""))
    ins3 = eng.inspect(eng.pool[11]["path"], eng.pool[11]["image_id"])
    r3 = eng.apply_review(ins3, None)
    check("8 저장 안 함", r3["ok"] and r3["stored"] is None and eng.status()["n_normal"] == s1["n_normal"])

    # 9. 앱 재시작 = 디스크에서 이어서
    eng2 = Engine(memory_dir=mem)
    s2 = eng2.status()
    check("9 재시작 후 이어짐", s2["n_normal"] == s1["n_normal"] and s2["n_defect"] == s1["n_defect"]
          and abs(s2["threshold"] - s1["threshold"]) < 1e-3, f"threshold {s2['threshold']:.3f}")

    # 10. 업로드 이미지 (풀 밖 경로, image_id 자동)
    up = os.path.join(tmp, "upload_test.jpg")
    shutil.copy(eng.pool[20]["path"], up)
    ins4 = eng2.inspect(up)
    check("10 업로드 이미지 판정", ins4.image_id.startswith("upload/"), ins4.image_id)

    # 11. 초기화
    eng2.reset("empty")
    s3 = eng2.status()
    eng2.reset("seed")
    s4 = eng2.status()
    check("11 완전 초기화 / 초기 상태로", s3["n_normal"] == 0 and not s3["active"] and s4["n_normal"] == 30,
          f"empty: 정상 {s3['n_normal']}, seed: 정상 {s4['n_normal']}")
    ov = Engine.overlay(ins.image_path, ins.patch_map)
    check("12 heatmap 겹친 이미지", ov.size[0] == 640, str(ov.size))
finally:
    shutil.rmtree(tmp)

print(f"\n총 {len(RESULTS)}개 중 통과 {sum(RESULTS)}, 실패 {len(RESULTS) - sum(RESULTS)}")
raise SystemExit(0 if all(RESULTS) else 1)
