"""3단계 메모리 뱅크 검증. 실제 capsules 캐시 사용.

실행: python test_memory_bank.py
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

import torch

import wc_config as config
from extract_cache import load_cache
from memory_bank import MemoryBank, image_levels

TOL = 2e-3  # fp16 검색 허용 오차
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


def expect_error(fn):
    try:
        fn()
    except ValueError as e:
        return str(e)
    return None


def brute_force(feats_list, query):
    bank = torch.cat([f.float() for f in feats_list])
    owner = torch.cat([torch.full((f.shape[0],), i) for i, f in enumerate(feats_list)])
    sim = query.float() @ bank.T
    best, arg = sim.max(dim=1)
    return best, owner[arg]


def main():
    train = load_cache("train")
    test = load_cache("test")
    tid = train["image_ids"]
    held_out = set(test["image_ids"])
    f = lambda i: image_levels(train, i)

    # 1. 추가 / 개수
    mb = MemoryBank(forbidden_ids=held_out)
    for i in range(3):
        mb.add_normal(tid[i], f(i))
    check("1a 정상 3장 개수", mb.count("normal") == 3 and mb.size("normal", "small") == 588
          and mb.size("normal", "mid") == 507 and mb.size("normal", "patch") == 675,
          f"small {mb.size('normal', 'small')}, mid {mb.size('normal', 'mid')}, patch {mb.size('normal', 'patch')}")
    bad_i = test["labels"].nonzero()[0].item()
    feats_bad = image_levels(test, bad_i)
    scores = {lv: torch.rand(v.shape[0]) for lv, v in feats_bad.items()}
    scores["small"][:190] = -float("inf")  # 후보 6개만 남김
    mb_d = MemoryBank()  # held-out 차단 없이 결함 경로만 확인
    n = mb_d.add_defect("dummy_bad", feats_bad, scores, k=3)
    top_small = torch.argsort(scores["small"], descending=True)[:3]
    same = torch.equal(mb_d._feats["defect"]["small"][0], feats_bad["small"][top_small].half())
    check("1b 결함 K=3 저장", n == {"small": 3, "mid": 3, "patch": 3} and same, f"{n}, 상위 점수 window와 일치={same}")
    scores2 = {lv: torch.full((v.shape[0],), -float("inf")) for lv, v in feats_bad.items()}
    scores2["mid"][5] = 1.0
    mb_0 = MemoryBank()
    n2 = mb_0.add_defect("dummy_bad2", feats_bad, scores2, k=3)
    check("1c 후보가 K보다 적으면 있는 만큼만", n2 == {"small": 0, "mid": 1, "patch": 0}, str(n2))
    empty_small = mb_0.nearest("defect", "small", feats_bad["small"]) is None
    mid_ok = mb_0.nearest("defect", "mid", feats_bad["mid"]) is not None
    check("1e 0개 저장된 수준 검색 → None (seed 3 중단 원인)", empty_small and mid_ok)
    err = expect_error(lambda: mb.add_normal(tid[0], f(0)))
    check("1d 같은 이미지 두 번 거부", err is not None, err or "")

    # 2. 최근접 검색
    for lv in config.LEVELS:
        sim, owner = mb.nearest("normal", lv, f(0)[lv])
        check(f"2a 자기 자신 검색 = 1.0 ({lv})", (sim - 1).abs().max() < TOL and (owner == 0).all(),
              f"min sim {sim.min():.4f}")
    mb_r = MemoryBank()
    rnd = torch.randperm(len(tid))[:20].tolist()
    for i in rnd:
        mb_r.add_normal(tid[i], f(i))
    q_i = [i for i in range(len(tid)) if i not in rnd][0]
    for lv in config.LEVELS:
        sim, owner = mb_r.nearest("normal", lv, f(q_i)[lv])
        ref_sim, ref_owner = brute_force([f(i)[lv] for i in rnd], f(q_i)[lv])
        agree = (owner.cpu() == ref_owner).float().mean().item()
        # 출처가 다르면 동점이어야 함: 고른 이미지 안에서의 최고 유사도가 정답 유사도와 오차 이내
        q = f(q_i)[lv].float()
        picked_best = torch.stack([(q[j] @ f(rnd[int(o)])[lv].float().T).max() for j, o in enumerate(owner.cpu())])
        tie_gap = (ref_sim - picked_best).abs().max().item()
        check(f"2b brute-force 일치 ({lv})", (sim.cpu() - ref_sim).abs().max() < TOL and tie_gap < TOL,
              f"max err {(sim.cpu() - ref_sim).abs().max():.5f}, 같은 출처 {agree:.3f}, 동점 차이 {tie_gap:.5f}")
    check("2c 빈 DB → None", MemoryBank().nearest("normal", "small", f(0)["small"]) is None
          and mb.nearest("defect", "small", f(0)["small"]) is None)

    # 3. 자기 이미지 빼기
    mb_ab = MemoryBank()
    mb_ab.add_normal(tid[0], f(0))
    mb_ab.add_normal(tid[1], f(1))
    mb_b = MemoryBank()
    mb_b.add_normal(tid[1], f(1))
    for lv in config.LEVELS:
        s_ex, o_ex = mb_ab.nearest("normal", lv, f(0)[lv], exclude_ids=[tid[0]])
        s_b, _ = mb_b.nearest("normal", lv, f(0)[lv])
        # A의 window가 하나도 안 잡히고(출처 전부 B), B만 있을 때와 fp16 오차 이내로 같아야 함
        check(f"3a A 빼고 검색 = B만 있을 때 ({lv})",
              (s_ex - s_b).abs().max() < TOL and (o_ex == 1).all(),
              f"diff {(s_ex - s_b).abs().max():.5f}, 출처 전부 B")
    mb_a = MemoryBank()
    mb_a.add_normal(tid[0], f(0))
    check("3b A만 있을 때 A 빼면 None", mb_a.nearest("normal", "small", f(0)["small"], exclude_ids=[tid[0]]) is None)

    # 4. 출처 기록
    _, owner = mb_r.nearest("normal", "mid", f(rnd[7])["mid"])
    ids = {mb_r.image_id_of(int(o)) for o in owner.unique()}
    check("4 출처 image_id", ids == {tid[rnd[7]]}, str(ids))

    # 5. held-out 차단
    err = expect_error(lambda: mb.add_normal(test["image_ids"][0], image_levels(test, 0)))
    check("5a held-out 적재 거부", err is not None, err or "")
    tmp = tempfile.mkdtemp()
    try:
        leak = MemoryBank()
        leak.add_normal(test["image_ids"][0], image_levels(test, 0))
        leak.save(tmp)
        err = expect_error(lambda: MemoryBank.load(tmp, forbidden_ids=held_out))
        check("5b held-out 섞인 저장본 불러오기 거부", err is not None, err or "")
    finally:
        shutil.rmtree(tmp)

    # 6. 저장 / 불러오기
    tmp = tempfile.mkdtemp()
    try:
        mb_r.add_defect("dummy_bad", feats_bad, scores, k=3)
        mb_r.save(tmp)
        re = MemoryBank.load(tmp, forbidden_ids=held_out)
        ok = re.count() == mb_r.count() and re.ids() == mb_r.ids()
        for kind in ("normal", "defect"):
            for lv in config.LEVELS:
                a = mb_r.nearest(kind, lv, f(q_i)[lv])
                b = re.nearest(kind, lv, f(q_i)[lv])
                ok &= torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
        check("6a 저장 → 불러오기 후 검색 결과 동일", ok)
        log_ok = len(re.log) == 21 and {"image_id", "stored_as", "time"} <= set(re.log[0])
        check("6b log.json 이력", log_ok, f"{len(re.log)}건, 예: {re.log[-1]}")
    finally:
        shutil.rmtree(tmp)

    # 7. 실제 규모 속도 / 메모리
    torch.cuda.reset_peak_memory_stats()
    full = MemoryBank(forbidden_ids=held_out)
    for i in range(len(tid)):
        full.add_normal(tid[i], f(i))
    q = image_levels(test, 0)
    for lv in config.LEVELS:
        full.nearest("normal", lv, q[lv])  # GPU 적재 + warm-up
    torch.cuda.synchronize()
    t0 = time.time()
    reps = 20
    for _ in range(reps):
        for lv in config.LEVELS:
            full.nearest("normal", lv, q[lv])
    torch.cuda.synchronize()
    per_img = (time.time() - t0) / reps
    peak = torch.cuda.max_memory_allocated() / 1e9
    sizes = {lv: full.size("normal", lv) for lv in config.LEVELS}
    check("7 542장 전체 검색 속도 / 메모리", per_img < 0.1 and peak < 8,
          f"{sizes}, 이미지 1장 검색 {per_img * 1000:.1f}ms, GPU peak {peak:.2f}GB")

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n총 {len(RESULTS)}개 중 통과 {len(RESULTS) - n_fail}, 실패 {n_fail}")
    raise SystemExit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
