"""환경변수와 배포 경로. import 시 모델이나 저장 디렉터리를 생성하지 않습니다."""
from __future__ import annotations

import os
import sys

_APP_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("DS_MVTEC_MODULE_DIR", "/opt/agentic-visual-inspection/external/adaptive")
os.environ.setdefault("VISA_MODULE_DIR", "/opt/agentic-visual-inspection/external")
os.environ.setdefault("VISA_PROTO_STORE", "/opt/agentic-visual-inspection/external/prototype_store.pt")
os.environ.setdefault("DATASET_SOURCE_CKPT", os.path.join(_APP_DIR, "dataset_source_cls.pt"))
os.environ.setdefault("DATASET_SOURCE_DEVICE", "cuda:0")

_ADAPTIVE_MODULE_DIR = os.environ.get("DS_MVTEC_MODULE_DIR", "/opt/agentic-visual-inspection/external/adaptive")
_VISA_MODULE_DIR = os.environ.get("VISA_MODULE_DIR", "/opt/agentic-visual-inspection/external")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEVICE = os.environ.get("DS_MVTEC_DEVICE", os.environ.get("VISA_DEVICE", "cuda"))

CATEGORYCLSPY = os.environ.get("DS_MVTEC_CLASSIFIER", os.path.join(_ADAPTIVE_MODULE_DIR, "adaptive_category_cls.py"))
CATEGORYCKPTPATH = os.environ.get("DS_MVTEC_CKPT", os.path.join(BASE_DIR, "checkpoints", "dsmvtec_cls", "dsmvtec_defect_cls.pt"))
CATEGORYMETAPATH = os.environ.get("DS_MVTEC_META", os.path.join(BASE_DIR, "checkpoints", "dsmvtec_cls", "meta.json"))

CLSINFERSCRIPT = os.environ.get("VISA_CLSINFERSCRIPT", "/opt/agentic-visual-inspection/external/vision/new_inference_.py")

# (Legacy grid seg is kept optionally; v2 is used for tools.)
SEGINFERSCRIPT = os.environ.get("VISA_SEGINFERSCRIPT", "/opt/agentic-visual-inspection/external/experiments/grid_inference_hb.py")
SEGWEIGHTPATH = os.environ.get("VISA_SEGWEIGHTPATH", "/opt/agentic-visual-inspection/external/DN/grid_resnet_capsules_g3.pth")
SEGGRIDSIZE = int(os.environ.get("VISA_SEGGRIDSIZE", "3"))
SEGPROBTHRESH = float(os.environ.get("VISA_SEGPROBTHRESH", "0.5"))

# SEG v2 (DNseginfer.py single mode. seg_infer.py 경로)
SEGINFERV2SCRIPT = os.environ.get("VISA_SEGINFERV2SCRIPT", "/opt/agentic-visual-inspection/external/DN/seg_infer.py")
SEGENCODER = os.environ.get("VISA_SEGENCODER", "resnet34")
SEGIMGSIZE = int(os.environ.get("VISA_SEGIMGSIZE", "256"))
SEGTHRESHOLD = float(os.environ.get("VISA_SEGTHRESHOLD", "0.5"))


DATASETROOT = os.environ.get("DS_MVTEC_ROOT", "/opt/agentic-visual-inspection/data/DS-MVTec")
STATDIR = os.environ.get("VISA_STATDIR", "/opt/agentic-visual-inspection/external/feature_stats")

SDMCWD = os.environ.get("VISA_SDMCWD", "/opt/agentic-visual-inspection/external")

SEGCKPTROOT = os.environ.get("VISA_SEGCKPTROOT", "/opt/agentic-visual-inspection/external/DN/checkpoints")

# ===== M3DM 2D-3D disagreement 엔진 (m3dm 환경에서 subprocess 실행) =====
M3DMSCRIPT = os.environ.get("VISA_M3DMSCRIPT", "/opt/agentic-visual-inspection/external/M3DM/disagreement.py")
M3DMPYTHON = os.environ.get("VISA_M3DMPYTHON", "/opt/agentic-visual-inspection/envs/m3dm/bin/python")
M3DMCWD = os.environ.get("VISA_M3DMCWD", "/opt/agentic-visual-inspection/external/M3DM")
M3DMCATEGORY = os.environ.get("VISA_M3DMCATEGORY", "/opt/agentic-visual-inspection/external/M3DM/category_only.py")
DATASETSOURCECKPT = os.environ.get("DATASET_SOURCE_CKPT", os.path.join(BASE_DIR, "dataset_source_cls.pt"))

# ===== Real-IAD 결함 판정: MVAD (도커 mvad env 에서 서브프로세스 실행) =====
MVADPYTHON = os.environ.get("MVAD_PYTHON", "/opt/agentic-visual-inspection/envs/mvad/bin/python")
MVADENGINE = os.environ.get("MVAD_ENGINE", os.path.join(BASE_DIR, "mvad_engine.py"))
MVADTHRESHOLDS = os.environ.get("MVAD_THRESHOLDS", "/opt/agentic-visual-inspection/external/mvad_thresholds.json")  # calibrate_mvad_thresholds.py
MVADGPU = os.environ.get("MVAD_GPU", "5")
MVADRESULTDIR = os.environ.get("MVAD_RESULT_DIR", os.path.join(BASE_DIR, "realiad_results", "mvad"))
REALIADROOT = os.environ.get("REALIAD_ROOT", "/opt/agentic-visual-inspection/data/Real-IAD")
DATASETSOURCEDEVICE = os.environ.get("DATASET_SOURCE_DEVICE", DEVICE)
DATASETSOURCEMINCONF = float(os.environ.get("DATASET_SOURCE_MIN_CONF", "0.0"))
# MVTec 3D-AD 경로(TIFF 포인트클라우드, M3DM 카테고리/교차검증 도구). 기본 비활성. 켜려면 ENABLE_MVTEC3D=1
ENABLE_MVTEC3D = os.environ.get("ENABLE_MVTEC3D", "0") == "1"

MVTEC3D_CATEGORIES = ["bagel", "cable_gland", "carrot", "cookie", "dowel",
                      "foam", "peach", "potato", "rope", "tire"]


UPLOADDIR = os.path.join(BASE_DIR, "uploads")
LOGDIR = os.path.join(BASE_DIR, "logs")

#unknown 샘플 누적용 버퍼 폴더
ADAPTIVE_BUFFER_DIR = os.path.join(BASE_DIR, "adaptive_buffer")
#category classifier 적응학습용 임시 데이터셋 폴더
ADAPTIVE_TEMP_DATASET_DIR = os.path.join(BASE_DIR, "adaptive_temp_dataset")
#적응학습 기준
MIN_ADAPTIVE_SAMPLES = 1
RECENT_LOG_PATH = os.path.join(LOGDIR, "recent_logs.jsonl")

INTRO = (
    "VISA + DS-MVTec 멀티클래스 적응학습 데모.\n\n"
    "- 이미지를 업로드한 뒤, 채팅에 '결함 있나요?', '결함 위치 보여줘'처럼 입력하세요.\n"
    # "- forcecategory를 켜면 카테고리 분류 결과 대신 강제로 지정합니다.\n"
)


# Defaults preserve the source deployment. Relative model/data files remain
# relative to the folder containing these nine modules.
CHROMA_DB_DIR = os.environ.get("CHROMA_DB_DIR", os.path.abspath("./chroma_db"))
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3")
EMBEDDING_DEVICE = os.environ.get("EMBEDDING_DEVICE", "cuda:0")
ROUTER_MODEL = os.environ.get("VISA_ROUTER_MODEL", "gemma4:26b")
ORCH_MODEL = os.environ.get("VISA_ORCH_MODEL", "gemma4:26b")
REVIEW_MODEL = os.environ.get("VISA_REVIEW_MODEL", "gemma4:26b")
INFERENCE_GPU = os.environ.get("VISA_INFERENCE_GPU", "6")
M3DM_GPU = os.environ.get("VISA_M3DM_GPU", "7")
INFERENCE_TIMEOUT = int(os.environ.get("INFERENCE_TIMEOUT", "600"))
RECENT_LOG_PATH = os.path.join(LOGDIR, "recent_logs.jsonl")
MIN_ADAPTIVE_SAMPLES = int(os.environ.get("MIN_ADAPTIVE_SAMPLES", "1"))


def ensure_directories():
    for path in (UPLOADDIR, LOGDIR, ADAPTIVE_BUFFER_DIR, ADAPTIVE_TEMP_DATASET_DIR):
        os.makedirs(path, exist_ok=True)


def configure_module_paths():
    for path in (os.environ["DS_MVTEC_MODULE_DIR"], os.environ["VISA_MODULE_DIR"]):
        if path not in sys.path:
            sys.path.append(path)
