"""4단계 scorer 검증. 실제 capsules 캐시 사용. 버리는 메모리에서만 실행합니다.

실행: python test_scorer.py
"""
from __future__ import annotations

# Keep legacy flat WinCLIP imports working after moving this manual check.
from pathlib import Path
import sys
WINCLIP_DIR = Path(__file__).resolve().parents[2] / "winclip_adapt"
sys.path.insert(0, str(WINCLIP_DIR))

import shutil
import tempfile
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import wc_config as config
import wc_data as data
from extract_cache import load_cache
from memory_bank import MemoryBank
from scorer import AdaptiveScorer, batch_from_cache

TOL = 2e-3
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


def evaluate(sc, test, gt):
    out = sc.score(batch_from_cache(test, range(len(test["image_ids"]))))
    from winclip_model import upsample
    pm = upsample(out["final_map"].float(), config.EVAL_MASK_SIZE).cpu().numpy()
    y = test["labels"].numpy()
    return roc_auc_score(y, out["image_score"].cpu().numpy()), roc_auc_score(gt.ravel(), pm.ravel())


def fill(sc, train, idx):
    for i in idx:
        sc.add_reviewed(batch_from_cache(train, [i]), is_defect=False)


def main():
    train, test = load_cache("train"), load_cache("test")
    gt = np.stack([data.load_mask(s) for s in data.list_split("test")])

    # 1. 빈 메모리 = 1단계 zero-shot
    sc = AdaptiveScorer(MemoryBank())
    sc.refresh()
    img_auc, pix_auc = evaluate(sc, test, gt)
    check("1 빈 메모리 = 1단계 zero-shot", abs(img_auc - 0.7792) < 1e-3 and abs(pix_auc - 0.7964) < 1e-3
          and sc.state.threshold == config.INIT_THRESHOLD,
          f"image {img_auc:.4f}, pixel {pix_auc:.4f}, threshold {sc.state.threshold}")

    # 2. λ
    lams, ns = [], (0, int(config.LAMBDA_K), int(3 * config.LAMBDA_K))
    for n in ns:
        b = MemoryBank()
        for i in range(n):
            b.add_normal(f"x{i}", {lv: torch.zeros(1, 4) for lv in config.LEVELS})
        lams.append(AdaptiveScorer(b).lam())
    check("2 λ = 1/(1+n/k)", np.allclose(lams, [1, 0.5, 0.25]), f"k={config.LAMBDA_K}, n={ns} → {lams}")

    # 3. N_MIN 전환
    sc = AdaptiveScorer(MemoryBank())
    fill(sc, train, range(config.N_MIN - 1))
    s9 = (sc.state.active, sc.state.threshold)
    fill(sc, train, [config.N_MIN - 1])
    check("3 정상 N_MIN 전/후 전환", s9 == (False, config.INIT_THRESHOLD) and sc.state.active,
          f"{config.N_MIN - 1}장: {s9}, {config.N_MIN}장: active={sc.state.active}, threshold {sc.state.threshold:.3f}")

    # 4. 한 번에 자기 빼고 채점 = 한 장씩 그 이미지를 뺀 메모리로 채점
    sc = AdaptiveScorer(MemoryBank())
    fill(sc, train, range(20))
    errs_score, errs_vis = [], []
    for j in (0, 7, 19):
        one = batch_from_cache(train, [j])
        owner = torch.tensor([sc.bank._index[one.image_ids[0]]])
        s_one = sc.score(one, query_owner=owner)["image_score"].item()
        errs_score.append(abs(s_one - sc.state.normal_scores[one.image_ids[0]]))
        other = MemoryBank()
        for i in range(20):
            if i != j:
                other.add_normal(train["image_ids"][i],
                                 {lv: v[0] for lv, v in batch_from_cache(train, [i]).feats.items()})
        v_other, _ = AdaptiveScorer(other).visual(one.feats)
        v_loo, _ = sc.visual(one.feats, query_owner=owner)
        errs_vis.append((v_other - v_loo).abs().max().item())
    check("4 일괄 자기 빼기 = 개별 자기 빼기", max(errs_score) < TOL and max(errs_vis) < TOL,
          f"점수 차 {max(errs_score):.5f}, S_visual 차(그 이미지를 뺀 메모리와 비교) {max(errs_vis):.5f}")

    # 5. 자기를 빼지 않으면 정상 점수가 낮아지고 threshold가 과소 추정됨
    ids = sc.bank.ids("normal")
    allb = batch_from_cache(train, range(20))
    no_loo = sc.score(allb)["image_score"].cpu().numpy()
    thr_no_loo = float(np.percentile(no_loo, config.THRESHOLD_PERCENTILE))
    loo = np.array([sc.state.normal_scores[i] for i in ids])
    check("5 자기 빼기 효과", thr_no_loo < sc.state.threshold and no_loo.mean() < loo.mean(),
          f"threshold 자기 포함 {thr_no_loo:.3f} < 자기 빼기 {sc.state.threshold:.3f}, "
          f"정상 점수 평균 {no_loo.mean():.3f} vs {loo.mean():.3f}")

    # 6. 결함 Top-K 필터
    fill(sc, train, range(20, 60))  # 정상 60장
    unseen_normal = batch_from_cache(train, [100])
    scored_n = sc.score(unseen_normal)
    cand_n = sc.defect_candidates(scored_n)
    kept_n = {lv: int(torch.isfinite(v).sum()) for lv, v in cand_n.items()}
    bad_idx = test["labels"].nonzero().flatten().tolist()
    kept_d, ok_rule = [], True
    for i in bad_idx[:20]:
        one = batch_from_cache(test, [i])
        scored = sc.score(one)
        cand = sc.defect_candidates(scored)
        kept_d.append(sum(int(torch.isfinite(v).sum()) for v in cand.values()))
        for lv, v in cand.items():
            keep = torch.isfinite(v)
            ok_rule &= bool(((1 - scored["c_n"][lv][0])[keep] > sc.state.filter_q[lv]).all())
    tot = {lv: v.numel() for lv, v in cand_n.items()}
    check("6a 필터 규칙 (남은 window는 모두 정상과 충분히 다름)", ok_rule)
    check("6b 정상 이미지를 결함으로 넣으면 대부분 걸러짐",
          sum(kept_n.values()) < 0.05 * sum(tot.values()),
          f"남은 후보 {kept_n} / 전체 {tot}; 결함 20장 평균 남은 후보 {np.mean(kept_d):.1f}개")
    n_stored = sc.add_reviewed(batch_from_cache(test, [bad_idx[0]]), is_defect=True)
    check("6c 결함 적재 시 수준별 K개 이하", all(v <= config.DEFECT_TOP_K for v in n_stored.values())
          and sc.bank.count("defect") == 1, str(n_stored))

    # 7. 저장 / 불러오기
    tmp = tempfile.mkdtemp()
    try:
        sc.save(tmp)
        re = AdaptiveScorer.load(tmp)
        a = sc.score(batch_from_cache(train, [200]))["image_score"].item()
        b = re.score(batch_from_cache(train, [200]))["image_score"].item()
        # 불러오면 자기 빼고 유사도를 처음부터 다시 계산 → 증분 값과 fp16 반올림 수준 차이
        d_thr, d_score = abs(re.state.threshold - sc.state.threshold), abs(a - b)
        check("7 저장 → 불러오기", d_thr < 1e-3 and d_score < 1e-3,
              f"threshold 차 {d_thr:.6f}, 점수 차 {d_score:.6f}")
    finally:
        shutil.rmtree(tmp)

    # 9. 증분 갱신 = 처음부터 다시 계산 (정상·결함 섞어서)
    sc = AdaptiveScorer(MemoryBank())
    bad_idx = test["labels"].nonzero().flatten().tolist()
    order = [("n", i) for i in range(15)] + [("d", bad_idx[1]), ("d", bad_idx[2])] + \
            [("n", i) for i in range(15, 25)] + [("d", bad_idx[3])] + [("n", i) for i in range(25, 30)]
    for kind, i in order:
        src = train if kind == "n" else test
        sc.add_reviewed(batch_from_cache(src, [i]), is_defect=(kind == "d"))
    inc = {lv: (sc._loo_cn[lv].clone(), sc._loo_cd[lv].clone()) for lv in config.LEVELS}
    thr_inc = sc.state.threshold
    sc.rebuild_loo()
    sc.refresh()
    err = max(max((inc[lv][0] - sc._loo_cn[lv]).abs().max().item(),
                  (inc[lv][1] - sc._loo_cd[lv]).abs().max().item()) for lv in config.LEVELS)
    check("9 증분 갱신 = 전체 재계산", err < TOL and abs(thr_inc - sc.state.threshold) < 1e-2,
          f"유사도 최대 차 {err:.5f}, threshold {thr_inc:.4f} / {sc.state.threshold:.4f}, "
          f"결함 DB {[sc.bank.size('defect', lv) for lv in config.LEVELS]}")

    # 8. 미리보기: 정상만 누적했을 때 test 전체 AUROC (실험 아님, 동작 확인용)
    sc = AdaptiveScorer(MemoryBank())
    rows = []
    t_refresh = 0.0
    for n in (0, 10, 50, 200, 542):
        while sc.bank.count("normal") < n:
            i = sc.bank.count("normal")
            t0 = time.time()
            sc.add_reviewed(batch_from_cache(train, [i]), is_defect=False)
            t_refresh = time.time() - t0
        sc.refresh() if n == 0 else None
        ia, pa = evaluate(sc, test, gt)
        rows.append(f"정상 {n}장: λ {sc.state.lam:.2f}, threshold {sc.state.threshold:.3f}, "
                    f"image {ia:.3f}, pixel {pa:.3f}")
    print("\n".join("    " + r for r in rows))
    check("8 미리보기 실행 + 542장일 때 적재 1회(갱신 포함) 시간", t_refresh < 10, f"{t_refresh:.2f}s")

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n총 {len(RESULTS)}개 중 통과 {len(RESULTS) - n_fail}, 실패 {n_fail}")
    raise SystemExit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
