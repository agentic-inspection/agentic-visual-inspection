"""기능 2·3 엔진 검증: 결함 DB 저장 방식 1/2/3 + log.json 기록 (적응형 메모리는 임시 폴더).

실행 (도커 sdm_ollama, GPU 5~7): CUDA_VISIBLE_DEVICES=6 WINCLIP_DEVICE=cuda:0 python test_wc_store_1206.py
"""
from __future__ import annotations

# Keep legacy flat WinCLIP imports working after moving this manual check.
from pathlib import Path
import sys
WINCLIP_DIR = Path(__file__).resolve().parents[2] / "winclip_adapt"
sys.path.insert(0, str(WINCLIP_DIR))

import json
import os
import shutil
import sys
import tempfile

tmp = tempfile.mkdtemp()
os.environ["WINCLIP_ADAPTIVE_ROOT"] = os.path.join(tmp, "memories")


import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import wc_config as config  # noqa: E402
import wc_registry as reg  # noqa: E402
from scorer import AdaptiveScorer  # noqa: E402
from wc_inspector import Inspector  # noqa: E402

D = "/opt/agentic-visual-inspection/external/VisA_pytorch/1cls/capsules"
BADS = [os.path.join(D, "test/bad", f) for f in sorted(os.listdir(os.path.join(D, "test/bad")))[10:16]]
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)


def gt(path):
    return np.asarray(Image.open(path.replace("test/bad", "ground_truth/bad").replace(".JPG", ".png")).convert("L")) > 127


def windows_touch(entry, cells):
    cs = {tuple(c) for c in cells}
    return all(any(tuple(c) in cs for c in w["cells"]) for lv in entry["stored_patches"].values() for w in lv)


I = Inspector()  # 원본 사본·마스크도 WINCLIP_ADAPTIVE_ROOT(임시 폴더) 아래 카테고리 폴더로
try:
    def fresh(p):
        return I.inspect(p, "capsules", "adaptive")

    # (1) 자동
    ins = fresh(BADS[0])
    pix0 = I.status("capsules", "adaptive")["pixel_threshold"]
    r = I.save_defect(ins, 1)
    e = r["log"]
    check("1 자동 저장: 방식 번호·이름·규칙 기록", e["method"] == 1 and e["rule"]["top_k"] == config.DEFECT_TOP_K, e["method_name"])
    check("1 원본 사본 저장", os.path.exists(e["image_copy"]) and open(e["image_copy"], "rb").read() == open(BADS[0], "rb").read())
    check("1 저장 patch 위치 = 실제 저장 수 (수준별)", {lv: len(v) for lv, v in e["stored_patches"].items()} == r["windows"], str(r["windows"]))
    check("1 칸 좌표: small 4칸 · mid 9칸 · patch 1칸",
          all(len(w["cells"]) == {"small": 4, "mid": 9, "patch": 1}[lv] for lv, v in e["stored_patches"].items() for w in v))
    check("1 픽셀 기준도 함께 갱신", np.isfinite(r["pixel_after"]), f"{pix0:.3f} → {r['pixel_after']:.3f}")

    # (2) 후보 상자
    ins = fresh(BADS[1])
    box = (3, 4, 5, 6)
    r = I.save_defect(ins, 2, boxes=[box])
    e = r["log"]
    box_cells = [[a, b] for a in range(3, 6) for b in range(4, 7)]
    check("2 상자 저장: 상자 좌표 기록", e["method"] == 2 and e["boxes"] == [list(box)])
    check("2 저장 조각이 모두 상자 칸에 닿음", windows_touch(e, box_cells) and sum(r["windows"].values()) > 0, str(r["windows"]))
    check("2 수준별 최대 Top-3", all(v <= config.DEFECT_TOP_K for v in r["windows"].values()))
    ins = fresh(BADS[2])
    r = I.save_defect(ins, 2, boxes=[])
    check("2 '없음' → 결함 조각 0개, 기록은 남음", sum(r["windows"].values()) == 0 and r["log"]["boxes"] == [] and r["log"]["method"] == 2)

    # (3) 색칠 (GT 마스크를 칠한 것으로)
    ins = fresh(BADS[3])
    m = gt(BADS[3])
    r = I.save_defect(ins, 3, paint_mask=m)
    e = r["log"]
    saved = np.asarray(Image.open(e["paint_mask"])) > 127
    cov = Inspector.cell_coverage(m)
    want = [[int(a), int(b)] for a, b in zip(*np.nonzero(Inspector.paint_cells(cov)))]
    check("3 색칠: 마스크 PNG = 원본 해상도·같은 내용", saved.shape == m.shape and (saved == m).all(), f"{saved.shape}")
    check("3 결함 칸 = 칸 면적 10% 이상 칠해진 칸", e["defect_cells"] == want and len(want) > 0, f"{len(want)}칸")
    check("3 저장 조각이 모두 결함 칸에 닿음 · 수준별 최대 Top-10",
          windows_touch(e, want) and all(v <= config.PAINT_TOP_K for v in r["windows"].values()), str(r["windows"]))
    check("3 겹침 기준값 기록", e["rule"]["cell_fraction"] == config.PAINT_CELL_FRACTION and e["rule"]["top_k"] == config.PAINT_TOP_K)
    # 아주 작게 칠함 → 가장 많이 칠해진 칸 1개
    ins = fresh(BADS[4])
    m = np.zeros_like(gt(BADS[4]))
    h, w = m.shape
    m[h // 2:h // 2 + 3, w // 3:w // 3 + 3] = True
    r = I.save_defect(ins, 3, paint_mask=m)
    check("3 10% 넘는 칸이 없으면 가장 많이 칠해진 칸 1개", len(r["log"]["defect_cells"]) == 1 and sum(r["windows"].values()) > 0,
          str(r["log"]["defect_cells"]))

    # 저장된 메모리 다시 불러오기 → 기록 유지
    d = reg.memory_dir("capsules", "adaptive")
    log = json.load(open(os.path.join(d, "log.json")))
    mine = [x for x in log if x.get("method")]
    check("저장 후 log.json에 5건 (방식 1·2·2·3·3)", [x["method"] for x in mine] == [1, 2, 2, 3, 3], str([x["method"] for x in mine]))
    sc2 = AdaptiveScorer.load(d, eval_size=reg.eval_size("capsules"))
    check("다시 불러오기: 결함 수 = seed 3 + 5", sc2.bank.count("defect") == 8, str(sc2.bank.count("defect")))
    # 일반 검사에서는 저장 불가
    g = I.inspect(BADS[5], "capsules", "general")
    try:
        I.save_defect(g, 1)
        check("일반 검사 저장 거부", False)
    except AssertionError:
        check("일반 검사 저장 거부", True)
    print("\nlog.json 예시 (색칠):")
    ex = dict(mine[3])
    ex["stored_patches"] = {lv: v[:2] + (["…"] if len(v) > 2 else []) for lv, v in ex["stored_patches"].items()}
    ex["defect_cells"] = ex["defect_cells"][:4] + (["…"] if len(ex["defect_cells"]) > 4 else [])
    print(json.dumps(ex, ensure_ascii=False, indent=1)[:2500])
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{sum(RESULTS)}/{len(RESULTS)} 통과")
sys.exit(0 if all(RESULTS) else 1)
