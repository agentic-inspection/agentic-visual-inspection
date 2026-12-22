"""datasets.json 읽기: 데이터셋·카테고리·메모리 경로·카테고리 분류기 설정.

새 카테고리/데이터셋은 datasets.json에 추가하고 build_memories.py로 메모리를 만들면 앱에서 바로 쓸 수 있음.
메모리 위치: memories/{dataset}/{category}/{general|seed|adaptive}
  general  : 일반 검사 (train 정상 전부, 읽기 전용)
  seed     : 적응형 검사 초기 상태 (정상 30 + 결함 3)
  adaptive : 적응형 검사 현재 상태 (처음 쓸 때 seed를 복사, 검수할 때마다 갱신)
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.environ.get("WINCLIP_DATASETS", os.path.join(HERE, "datasets.json"))
MODES = ("general", "adaptive")


def _cfg() -> dict:
    with open(CONFIG_PATH) as f:
        return json.load(f)


def _abs(p: str) -> str:
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(HERE, p))


def default_dataset() -> str:
    return _cfg()["default_dataset"]


def dataset(name: Optional[str] = None) -> dict:
    c = _cfg()
    return c["datasets"][name or c["default_dataset"]]


def categories(ds: Optional[str] = None) -> List[str]:
    return list(dataset(ds)["categories"])


def category(cat: str, ds: Optional[str] = None) -> dict:
    return dataset(ds)["categories"][cat]


def object_name(cat: str, ds: Optional[str] = None) -> str:
    return category(cat, ds)["object_name"]


def eval_size(cat: str, ds: Optional[str] = None):
    return tuple(category(cat, ds)["eval_mask_size"])


MEMORIES_ROOT = os.path.join(HERE, "memories")
# 테스트용: 적응형 메모리(쓰기)만 다른 폴더로 (general·seed는 읽기만 하므로 원래 위치)
ADAPTIVE_ROOT = os.environ.get("WINCLIP_ADAPTIVE_ROOT", MEMORIES_ROOT)


def memory_dir(cat: str, kind: str, ds: Optional[str] = None) -> str:
    """kind: general / seed / adaptive"""
    root = ADAPTIVE_ROOT if kind == "adaptive" else MEMORIES_ROOT
    return os.path.join(root, ds or default_dataset(), cat, kind)


def classifier(ds: Optional[str] = None) -> Dict:
    c = dict(dataset(ds)["classifier"])
    c["code"], c["store"] = _abs(c["code"]), _abs(c["store"])
    return c
