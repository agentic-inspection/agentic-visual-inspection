"""WinCLIP 적응형 검사 설정. 사람이 정하는 숫자는 여기에만 두고 held-out 결과를 보고 바꾸지 않습니다."""
from __future__ import annotations

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---- 데이터 ----
DATA_ROOT = os.environ.get("WINCLIP_DATA_ROOT", "/opt/agentic-visual-inspection/external/VisA_pytorch/1cls")
CATEGORY = os.environ.get("WINCLIP_CATEGORY", "capsules")
# 프롬프트에 들어갈 물체 이름 (WinCLIP 논문의 VisA 이름)
OBJECT_NAMES = {
    "candle": "candle", "capsules": "capsules", "cashew": "cashew", "chewinggum": "chewing gum",
    "fryum": "fryum", "macaroni1": "macaroni", "macaroni2": "macaroni",
    "pcb1": "printed circuit board", "pcb2": "printed circuit board",
    "pcb3": "printed circuit board", "pcb4": "printed circuit board", "pipe_fryum": "pipe fryum",
}
OBJECT_NAME = OBJECT_NAMES[CATEGORY]

# ---- 모델 ----
BACKBONE = "ViT-B-16-plus-240"
PRETRAINED = "laion400m_e31"
IMAGE_SIZE = 240           # 원본 1500x1000을 240x240으로 squash (center crop 하지 않음)
WINDOW_SCALES = (2, 3)     # patch 단위 window 크기: small=2x2, mid=3x3 (stride 1)
TEMPERATURE = 0.07         # text softmax 온도
DEVICE = os.environ.get("WINCLIP_DEVICE", "cuda:0")
BATCH_SIZE = 8

# ---- 메모리 뱅크 ----
# feature 수준 이름 → window 크기 (patch는 window 없이 patch token 그대로)
LEVELS = {"small": 2, "mid": 3, "patch": None}
MEMORY_DIR = os.environ.get("WINCLIP_MEMORY_DIR", os.path.join(BASE_DIR, "memory"))
MEMORY_DEVICE = DEVICE
SEARCH_CHUNK = int(os.environ.get("WINCLIP_SEARCH_CHUNK", "4096"))  # 최근접 검색 시 query를 이 크기로 나눠 계산

# ---- 적응형 점수 / threshold ----
# 최종안 (2026-10-17, held-out 3회 비교로 결정): additive 식 + k=10 + 가산점 x8. 근거는 outputs/REPORT.md
LAMBDA_K = float(os.environ.get("WINCLIP_LAMBDA_K", "10"))  # λ = 1 / (1 + n/k), n = 정상 + 결함 적재 이미지 수
VISUAL_TEMPERATURE = 0.07    # S_visual 2-class softmax 온도 (정상 최근접 vs 결함 최근접)
# S_visual 식 (결함 DB가 있을 때)
#   "softmax" : sigmoid((c_D - c_N) / τ)                 정상 vs 결함 중 어느 쪽에 가까운가
#   "additive": ((1 - c_N) + w * max(0, c_D - c_N)) / 2  정상과의 거리 + 결함과 더 닮았을 때 가산점 (기본)
VISUAL_MODE = os.environ.get("WINCLIP_VISUAL_MODE", "additive")
DEFECT_BONUS_WEIGHT = float(os.environ.get("WINCLIP_BONUS_W", "8"))  # additive 식의 결함 가산점 배율
# 진단용: 0이면 결함 확정 이미지를 결함 DB에 넣지 않음 (기록만). 최종안에서는 항상 1
USE_DEFECT_DB = os.environ.get("WINCLIP_USE_DEFECT_DB", "1") == "1"
THRESHOLD_PERCENTILE = 95.0  # threshold = 검수된 정상 이미지 점수(자기 빼고 채점)의 p percentile
PIXEL_THRESHOLD_PERCENTILE = 95.0  # segmentation 픽셀 기준 = 정상 이미지(자기 빼고) map 최고점의 p percentile (분석 Step 8 안 B)
# 결함 DB 저장 방식 (1116 기능 2): 1 자동(히트맵 상위 DEFECT_TOP_K + 필터) / 2 후보 상자 선택 / 3 색칠
PAINT_CELL_FRACTION = 0.10   # 색칠: 칸(15×15) 면적의 이 비율 이상 칠해지면 결함 칸 (없으면 가장 많이 칠해진 칸 1개)
PAINT_TOP_K = 10             # 색칠: 결함 칸에 닿는 window 중 히트맵 상위 이 개수를 수준별로 저장 (분석의 'GT 안 Top-10')
N_MIN = 10                   # 정상 이미지가 이보다 적으면 zero-shot + 고정 초기 threshold
INIT_THRESHOLD = 0.5         # 초기 threshold: zero-shot 결함 확률 0.5 (결함 > 정상)
DEFECT_TOP_K = int(os.environ.get("WINCLIP_TOP_K", "3"))  # 결함 확정 시 수준별로 저장할 window 수
DEFECT_FILTER_PERCENTILE = float(os.environ.get("WINCLIP_FILTER_PCT", "99"))  # 결함 후보 window는 정상 window 이상도(1-최근접 정상 유사도)의
                                 # 이 percentile보다 커야 저장 (정상 DB와 비슷한 조각 제외)
# 정규화 통계: "refresh" = 갱신마다 지금 정상들로 다시 계산 (A, 기본)
#              "frozen"  = 정상이 N_MIN장이 된 시점 통계로 고정 (B, 비교용)
NORMALIZATION_MODE = os.environ.get("WINCLIP_NORM_MODE", "refresh")

# ---- 이미지 점수 방식 ----
# "map_max": anomaly map 최댓값 / "global": 이미지 전체 CLIP 점수 / "mean": 둘의 평균 (WinCLIP+)
IMAGE_SCORE_MODE = "mean"

# ---- 평가 ----
# pixel AUROC는 원본의 1/4 해상도에서 계산 (H, W). 카테고리마다 원본 크기가 달라서 첫 test 결함 이미지 기준
EVAL_MASK_SIZES = {
    "candle": (292, 321), "capsules": (250, 375), "cashew": (294, 318), "chewinggum": (280, 336),
    "fryum": (250, 375), "macaroni1": (250, 375), "macaroni2": (250, 375),
    "pcb1": (268, 351), "pcb2": (268, 351), "pcb3": (240, 390), "pcb4": (276, 340), "pipe_fryum": (288, 325),
}
EVAL_MASK_SIZE = EVAL_MASK_SIZES[CATEGORY]

# ---- 출력 ----
# capsules는 기존 위치 그대로, 나머지 카테고리는 outputs/by_category/{카테고리}
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs") if CATEGORY == "capsules" else \
    os.path.join(BASE_DIR, "outputs", "by_category", CATEGORY)
CACHE_DIR = os.path.join(BASE_DIR, "cache")
