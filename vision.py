"""데이터셋 어댑터와 비전 추론. 결과물은 요청 단위 ContextVar에 보관합니다."""
from __future__ import annotations

import os
import sys
import json
import re
import subprocess
import importlib
import uuid
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
from contextvars import ContextVar
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import RLock
from config import (
    BASE_DIR,
    CATEGORYCKPTPATH,
    CATEGORYMETAPATH,
    CLSINFERSCRIPT,
    DATASETROOT,
    DATASETSOURCECKPT,
    DATASETSOURCEDEVICE,
    DATASETSOURCEMINCONF,
    DEVICE,
    ENABLE_MVTEC3D,
    INFERENCE_GPU,
    INFERENCE_TIMEOUT,
    M3DMCATEGORY,
    M3DMCWD,
    M3DMPYTHON,
    M3DMSCRIPT,
    M3DM_GPU,
    MVADENGINE,
    MVADGPU,
    MVADPYTHON,
    MVADRESULTDIR,
    MVADTHRESHOLDS,
    REALIADROOT,
    SDMCWD,
    SEGCKPTROOT,
    SEGENCODER,
    SEGIMGSIZE,
    SEGINFERV2SCRIPT,
    SEGTHRESHOLD,
    STATDIR,
    configure_module_paths,
)


@dataclass
class VisionResult:
    """One request's artifacts; model resources may be shared, these values may not."""
    imagepath: Optional[str] = None
    maskpath: Optional[str] = None
    overlaypath: Optional[str] = None
    heatmappath: Optional[str] = None
    originalcopypath: Optional[str] = None
    segjson: Optional[Dict[str, Any]] = None
    is_defect: Optional[bool] = None
    score: Optional[float] = None
    threshold: Optional[float] = None
    confidence: Optional[float] = None
    error: Optional[str] = None
    defect_type: Optional[str] = None
    explain_on: bool = False
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def as_dict(self):
        return {name: getattr(self, name) for name in self.__dataclass_fields__ if name not in {"explain_on", "request_id"}}


_CONTEXT: ContextVar = ContextVar("vision_request", default=None)


def current_context() -> VisionResult:
    value = _CONTEXT.get()
    if value is None:
        raise RuntimeError("비전 추론은 request_context 또는 new_agent 실행 API 안에서 호출해야 합니다.")
    return value


@contextmanager
def request_context(imagepath=None, explain_on=False):
    value = VisionResult(imagepath=imagepath, explain_on=explain_on)
    token = _CONTEXT.set(value)
    try:
        yield value
    finally:
        _CONTEXT.reset(token)


_CLASSIFIER_LOCK = RLock()
_CLASSIFIERS_READY = False
predict_dsmvtec_defect = None
predict_category_clip = None
predict_dataset_source = None
predict_category_realiad = None
VALID_CATEGORIES = []
CATEGORY_SOURCE = {}
VALID_FORCE_CATEGORIES = ["unknown"]
SEGCKPTMAP = {}


def initialize_classifiers():
    global _CLASSIFIERS_READY, predict_dsmvtec_defect, predict_category_clip
    global predict_dataset_source, predict_category_realiad
    with _CLASSIFIER_LOCK:
        if _CLASSIFIERS_READY:
            return
        configure_module_paths()
        for module, function, destination in (
            ("adaptive_category_cls", "predict_category", "predict_dsmvtec_defect"),
            ("clip_category", "predict_category_clip", "predict_category_clip"),
            ("dataset_classifier", "predict_source", "predict_dataset_source"),
            ("realiad_category", "predict_category_realiad", "predict_category_realiad"),
        ):
            try:
                globals()[destination] = getattr(importlib.import_module(module), function)
            except Exception as exc:
                print(f"[vision] {module} 로드 실패: {exc}", file=sys.stderr)
        _CLASSIFIERS_READY = True


def refresh_catalog():
    global VALID_CATEGORIES, CATEGORY_SOURCE, VALID_FORCE_CATEGORIES, SEGCKPTMAP
    initialize_classifiers()
    VALID_CATEGORIES, CATEGORY_SOURCE = load_valid_categories()
    VALID_FORCE_CATEGORIES = VALID_CATEGORIES + ["unknown"]
    SEGCKPTMAP = build_seg_ckpt_map()
    return VALID_CATEGORIES


class DatasetAdapter:
    """새 데이터셋이 추가되면 이 인터페이스만 구현해서 DATASET_ADAPTERS에 등록하면 된다.
    도구는 build_tool_registry()가 (source, category)마다 자동으로 만든다."""
    source_key: str = "base"
    seg_kind: Optional[str] = None   # SEG 결과물 종류: "mask" | "heatmap" | None(미지원)
    supports_troubleshoot: bool = True   # 트러블슈팅(원인·조치) 근거 문서가 있는 데이터셋만 True

    def list_categories(self) -> List[str]:
        raise NotImplementedError

    def resolve_category(self, raw_category: str) -> "tuple[str, Optional[str]]":
        return raw_category, None

    def supports_cls(self, category: str) -> bool:
        return True

    def supports_seg(self, category: str) -> bool:
        return False

    def run_cls(self, category: str, imagepath: str) -> str:
        raise NotImplementedError

    def run_seg(self, category: str, imagepath: str) -> str:
        raise NotImplementedError


class VisAAdapter(DatasetAdapter):
    source_key = "visa"
    seg_kind = "mask"

    def list_categories(self) -> List[str]:
        initialize_classifiers()
        try:
            if predict_category_clip is not None:
                from clip_category import get_classifier
                return [str(c).lower() for c in get_classifier().list_categories()]
        except Exception:
            pass
        return []

    def supports_seg(self, category: str) -> bool:
        # SEG 체크포인트가 있는 카테고리만 (현재 candle/capsules/cashew/chewinggum/fryum/macaroni1)
        return os.path.exists(os.path.join(SEGCKPTROOT, category, f"best_model_{category}.pth"))

    def run_cls(self, category: str, imagepath: str) -> str:
        return run_cls_inference(category, imagepath)

    def run_seg(self, category: str, imagepath: str) -> str:
        return run_seg_inference_v2(category, imagepath)


class DSMVTecAdapter(DatasetAdapter):
    source_key = "ds-mvtec"
    COMPOSITE_BASES = ["hazelnut"]        # 신규 DS-MVTec 복합 카테고리는 여기 추가
    NORMAL_LABELS = {"good", "ok", "normal"}

    def list_categories(self) -> List[str]:
        if not os.path.exists(CATEGORYMETAPATH):
            return []
        try:
            with open(CATEGORYMETAPATH, "r", encoding="utf-8") as f:
                raw_cats = json.load(f).get("categories", [])
        except Exception:
            return []
        bases = []
        for c in raw_cats:
            c = str(c).lower()
            if c.endswith("__unknown"):
                continue
            base, _hint = self.resolve_category(c)   # "hazelnut_cut" -> "hazelnut"
            bases.append(base)
        return list(dict.fromkeys(bases))

    def resolve_category(self, raw_category: str) -> "tuple[str, Optional[str]]":
        if not raw_category:
            return raw_category, None
        cat = str(raw_category).strip().lower()
        if "__" in cat:
            base, hint = cat.split("__", 1)
            return base, (hint or None)
        return cat, None

    # DS-MVTec 은 SEG 모델이 없다(supports_seg=False, seg_kind=None).

    def run_cls(self, category: str, imagepath: str) -> str:
        return run_dsmvtec_cls(category, imagepath)   # STEP 4에서 정의


class RealIADAdapter(DatasetAdapter):
    """Real-IAD. 카테고리 판별은 CLIP 멀티뷰 prototype(realiad_prototype_store_mv30.pt, 30종, 인프로세스),
    결함 판정은 MVAD(5뷰 입력, mvad env 서브프로세스, mvad_engine.py)."""
    source_key = "realiad"
    seg_kind = "heatmap"   # 픽셀 마스크가 아니라 MVAD anomaly map
    supports_troubleshoot = False   # 지식 DB 에 Real-IAD 문서가 없다

    def list_categories(self) -> List[str]:
        initialize_classifiers()
        try:
            if predict_category_realiad is not None:
                from realiad_category import get_realiad_classifier
                return [str(c).lower() for c in get_realiad_classifier().list_categories()]
        except Exception as exc:
            print(f"[RealIADAdapter] 카테고리 목록 로드 실패: {exc}")
        return []

    def supports_cls(self, category: str) -> bool:
        # MVAD 는 모델 하나로 30종을 판정한다. 임계값이 보정된 카테고리만 판정 가능
        return category in load_mvad_thresholds()

    def supports_seg(self, category: str) -> bool:
        return self.supports_cls(category)

    def run_cls(self, category: str, imagepath: str) -> str:
        return run_realiad_cls(category, imagepath)   # 아래에서 정의

    def run_seg(self, category: str, imagepath: str) -> str:
        return run_realiad_seg(category, imagepath)


DATASET_ADAPTERS: Dict[str, DatasetAdapter] = {
    "visa": VisAAdapter(),
    "ds-mvtec": DSMVTecAdapter(),
    "realiad": RealIADAdapter(),
}


def make_tool_name(action: str, source: str, category: str) -> str:
    """도구 이름 규칙: {action}__{source}__{category}  (예: cls__realiad__zipper)
    source 의 하이픈은 뺀다(ds-mvtec -> dsmvtec). 이름이 겹치는 카테고리도 source 로 구분된다."""
    return f"{action}__{source.replace('-', '')}__{category}"


def resolve_category(raw_category: Optional[str]) -> "tuple[str, Optional[str]]":
    """등록된 어댑터를 순회하며 복합 카테고리 라벨을 (base, defect_hint)로 분리."""
    if not raw_category:
        return raw_category, None
    cat = str(raw_category).strip().lower()
    for adapter in DATASET_ADAPTERS.values():
        base, hint = adapter.resolve_category(cat)
        if hint is not None or base != cat:
            return base, hint
    return cat, None


def load_valid_categories():
    """모든 어댑터의 카테고리를 합치고, 카테고리별 출처 매핑도 함께 만든다."""
    categories: List[str] = []
    source_map: Dict[str, str] = {}
    for adapter in DATASET_ADAPTERS.values():
        for c in adapter.list_categories():
            source_map.setdefault(c, adapter.source_key)
            categories.append(c)
    return list(dict.fromkeys(categories)), source_map


def build_seg_ckpt_map():
    segmap = {}
    for cat in VALID_CATEGORIES:   # load_valid_categories() 재호출 대신 이미 언패킹된 변수 사용
        segmap[cat] = os.path.join(SEGCKPTROOT, cat, f"best_model_{cat}.pth")
    return segmap


def extract_image_path(usertext: str) -> Optional[str]:
    if not usertext:
        return None

    # Try: "... /abs/path/to/image.jpg"
    m = re.search(r"(/[^ \n\t\r]+?\.(?:png|jpg|jpeg|bmp|tif|tiff))", usertext, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip().strip("'\"")

    # Try: "path: /abs/..."
    m2 = re.search(r"path\s*:\s*([^\n\r]+)", usertext, flags=re.IGNORECASE)
    if m2:
        return m2.group(1).strip().strip("'\"")

    return None


def run_inference_raw(
    scriptpath: str,
    category: str,
    imagepath: str,
    extraargs: Optional[List[str]] = None,
) -> Union[dict, str]:
    """
    - python <script> --category <cat> --device <DEVICE> --image_path <img> --json_out ...
    - stdout에서 RESULT_JSON:: 라인을 찾아 JSON 파싱
    """
    scriptpath = os.path.abspath(scriptpath)
    imagepath = os.path.abspath(imagepath)

    if not os.path.exists(scriptpath):
        return f"ERROR: script not found: {scriptpath}"
    if not os.path.exists(imagepath):
        return f"ERROR: image not found: {imagepath}"

    # The above code appears to be a comment in a Python script. Comments in Python start with a hash
    # symbol (#) and are used to provide explanations or notes within the code. In this case, the
    # comment is indicating that the following lines of code are meant to be executed as a command.
    cmd = [
        sys.executable,
        scriptpath,
        "--category", category,
        "--device", DEVICE,
        "--image_path", imagepath,
        "--json_out",
    ]
    if extraargs:
        cmd += extraargs

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = INFERENCE_GPU

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=SDMCWD,
            env=env, timeout=INFERENCE_TIMEOUT
        )
        stdout = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()

        if proc.returncode != 0:
            return (
                f"ERROR: {os.path.basename(scriptpath)} returned {proc.returncode}\n"
                f"CMD: {' '.join(cmd)}\n"
                f"{stderr or stdout}"
            )

        resultline = None
        for line in stdout.splitlines():
            s = line.strip()
            if s.startswith("RESULTJSON"):
                resultline = s.split("RESULTJSON", 1)[1].lstrip(":").strip()
                break
            if s.startswith("RESULT_JSON::"):
                resultline = s.split("RESULT_JSON::", 1)[1].strip()
                break

        if not resultline:
            return f"ERROR: RESULTJSON not found.\nCMD: {' '.join(cmd)}\nSTDOUT:\n{stdout}"

        return json.loads(resultline)


    except Exception as e:
        import traceback
        return f"EXCEPTION: {e}\n{traceback.format_exc()}"


def predict_mvtec3d_category(imagepath: Optional[str], pointcloud: Optional[str]) -> Dict[str, Any]:
    """Resolve an MVTec3D product category with the dedicated lightweight model."""
    if not os.path.isfile(M3DMCATEGORY):
        raise FileNotFoundError(f"MVTec3D category script not found: {M3DMCATEGORY}")
    cmd = [M3DMPYTHON, M3DMCATEGORY]
    if imagepath:
        cmd += ["--image", os.path.abspath(imagepath)]
    elif pointcloud:
        cmd += ["--pointcloud", os.path.abspath(pointcloud)]
    else:
        raise ValueError("imagepath or pointcloud is required")
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=M3DMCWD, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"category_only exited {proc.returncode}")
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    if result.get("status") != "ok":
        raise RuntimeError(result.get("error", "MVTec3D category inference failed"))
    category = result.get("category") or result.get("predicted_category")
    confidence = result.get("confidence", result.get("score"))
    if not category:
        raise RuntimeError(f"category missing in MVTec3D result: {result}")
    return {"category": str(category).lower(), "raw_category": str(category).lower(),
            "confidence": float(confidence) if confidence is not None else None,
            "is_unseen": False, "source": "mvtec3d"}


def predict_category(imagepath: str, dataset_source: Optional[str] = None,
                     imagepaths: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
    """Run only the classifier selected by the dataset-source router when possible.
    imagepaths: 같은 제품의 여러 뷰. Real-IAD 분류기만 여러 장을 함께 쓴다(뷰별 점수 평균)."""
    initialize_classifiers()
    candidates = []
    if dataset_source in (None, "visa") and predict_category_clip is not None:
        try:
            visa = predict_category_clip(imagepath)
            if visa:
                visa = dict(visa); visa["source"] = "visa"; candidates.append(visa)
        except Exception as exc:
            print(f"[predict_category] VISA classifier failed: {exc}")
    if dataset_source in (None, "realiad") and predict_category_realiad is not None:
        try:
            ria = predict_category_realiad(imagepaths or imagepath)
            if ria:
                ria = dict(ria); ria.pop("per_category", None)
                ria["source"] = "realiad"; candidates.append(ria)
        except Exception as exc:
            print(f"[predict_category] Real-IAD classifier failed: {exc}")
    ds_result = None
    try:
        if dataset_source not in (None, "ds-mvtec"):
            raise RuntimeError("skip")
        category, confidence, raw_category, is_unseen, threshold = predict_dsmvtec_defect(
            image_path=imagepath, device=DEVICE, ckpt_path=CATEGORYCKPTPATH, meta_path=CATEGORYMETAPATH)
        ds_result = {"category": category, "raw_category": raw_category,
            "confidence": confidence, "is_unseen": is_unseen,
            "ood_threshold": threshold, "source": "ds-mvtec"}
        candidates.append(ds_result)
    except Exception as exc:
        if str(exc) != "skip":
            print(f"[predict_category] DS-MVTec classifier failed: {exc}")
    # An object-specific unknown head is supervised evidence, not an MSP guess.
    # Never let a generic VISA prototype override it.
    if ds_result and str(ds_result.get("raw_category", "")).endswith("__unknown"):
        return ds_result
    if not candidates:
        return {"category": "unknown", "confidence": 0.0, "is_unseen": True, "source": "none"}
    known = [x for x in candidates if x.get("category") != "unknown" and not x.get("is_unseen", False)]
    return max(known or candidates, key=lambda x: float(x.get("confidence", 0.0)))


def run_cls_inference(category: str, imagepath: str) -> str:
    current_context().maskpath = None
    import torch

    data = run_inference_raw(
        CLSINFERSCRIPT,
        category,
        imagepath,
        extraargs=["--dataset_path", DATASETROOT, "--stat_path", STATDIR],
    )
    if isinstance(data, str):
        return data

    score = float(data.get("score", 0.0))
    thr = float(data.get("threshold", 0.0))
    current_context().score = score
    current_context().threshold = thr

    pred_raw = data.get("pred", False)
    if isinstance(pred_raw, str):
        pred_is_defect = pred_raw.strip() in ["불량", "defect", "DEFECT", "1", "True", "true"]
    else:
        pred_is_defect = bool(pred_raw)

    pred_label = "불량" if pred_is_defect else "정상"

    # pctl 읽기(아래 stat 파일명은 다음 섹션도 확인)
    statfile = os.path.join(STATDIR, f"{category}_stat.pt")
    try:
        stats = torch.load(statfile, map_location="cpu")
        meta = stats.get("meta", {})
        pctl = float(meta.get("pctl", 95.0))
    except Exception:
        pctl = 95.0

    diff = score - thr
    ratio = (score / thr - 1.0) * 100.0 if thr != 0 else 0.0

    if pred_is_defect:
        reason = (
            f"Mahalanobis 점수 {score:.4f}가 임계값({pctl}%) {thr:.4f}보다 "
            f"{diff:.4f}만큼 높습니다. 정상 범위를 약 {ratio:.2f}% 초과하여 불량으로 판정되었습니다."
        )
    else:
        reason = (
            f"Mahalanobis 점수 {score:.4f}가 임계값({pctl}%) {thr:.4f} 이하로 "
            f"정상 분포 범위 내에 있으므로 정상으로 판정되었습니다."
        )
    """ run_dsmvtec_cls 신규 함수와 반환값을 맞춰주기 위해서 msg에서 extra로 변경
    msg = (
        f"카테고리: {category}\n"
        f"파일명: {os.path.basename(imagepath)}\n"
        f"판정: {pred_label}\n"
        f"점수: {score:.4f}\n"
        f"임계값({pctl}%): {thr:.4f}\n"
        f"근거 설명: {reason}\n"
    )

    return msg
    """
    extra = [
        f"점수: {score:.4f}",
        f"임계값({pctl}%): {thr:.4f}",
        f"근거 설명: {reason}",
    ]
    return format_cls_report(category, os.path.basename(imagepath), pred_is_defect, extra)


def format_cls_report(category: str, filename: str, is_defect: bool, extra_lines: List[str]) -> str:
    """VisA/DS-MVTec 공통 CLS 리포트 포맷. route_after_orchestrator가 이 포맷에
    의존하지 않도록(STEP 6) 바꿨지만, 사람이 읽는 리포트 포맷 통일을 위해 유지."""
    current_context().is_defect = bool(is_defect)
    verdict_label = "불량" if is_defect else "정상"
    lines = [
        f"카테고리: {category}",
        f"파일명: {filename}",
        f"판정: {verdict_label}",
    ]
    lines.extend(extra_lines)
    return "\n".join(lines) + "\n"


_MVAD_THR_CACHE: Dict[str, Any] = {"mtime": None, "data": {}}


_REALIAD_INDEX: Dict[str, Dict[str, str]] = {}


_REALIAD_VIEW_RE = re.compile(r"^(?P<pre>.+)_C(?P<v>[1-5])_(?P<post>[^_]+)\.(?:jpg|jpeg|png)$", re.IGNORECASE)


def load_mvad_thresholds() -> Dict[str, Any]:
    """카테고리별 MVAD 임계값(calibrate_mvad_thresholds.py 결과). 파일이 바뀌면 다시 읽는다."""
    try:
        mtime = os.path.getmtime(MVADTHRESHOLDS)
    except OSError:
        return {}
    if _MVAD_THR_CACHE["mtime"] != mtime:
        with open(MVADTHRESHOLDS, "r", encoding="utf-8") as f:
            _MVAD_THR_CACHE["data"] = json.load(f)
        _MVAD_THR_CACHE["mtime"] = mtime
    return _MVAD_THR_CACHE["data"]


def split_image_paths(imagepath: Optional[str]) -> List[str]:
    """도구 인자 imagepath 는 여러 장이면 콤마로 이어 붙여 온다."""
    return [p.strip() for p in str(imagepath or "").split(",") if p.strip()]


def _realiad_index(category: str) -> Dict[str, str]:
    """카테고리의 train/test 목록으로 {파일명: 절대경로} 색인을 만든다 (첫 호출 때 한 번)."""
    if category not in _REALIAD_INDEX:
        idx: Dict[str, str] = {}
        json_path = os.path.join(REALIADROOT, "realiad_jsons", f"{category}.json")
        if os.path.isfile(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                d = json.load(f)
            for split in ("train", "test"):
                for e in d.get(split, []):
                    idx[os.path.basename(e["image_path"])] = os.path.join(
                        REALIADROOT, "realiad_512", category, e["image_path"])
        _REALIAD_INDEX[category] = idx
    return _REALIAD_INDEX[category]


def resolve_realiad_views(category: str, imagepath: str) -> "tuple[Optional[List[str]], str]":
    """MVAD 입력용 5뷰 경로(C1~C5 순서)를 만든다. 반환: (경로 5개 | None, 뷰를 구한 방법 또는 실패 사유)"""
    paths = split_image_paths(imagepath)
    if len(paths) > 5:
        return None, f"이미지가 {len(paths)}장입니다. 한 제품의 5뷰(C1~C5) 5장만 올려 주세요."
    if len(paths) == 5:
        by_view = {}
        for p in paths:
            m = _REALIAD_VIEW_RE.match(os.path.basename(p))
            if m:
                by_view[int(m["v"])] = p
        if len(by_view) == 5:
            return [by_view[k] for k in range(1, 6)], "업로드한 5장 (파일명의 C1~C5 순서)"
        return paths, "업로드한 5장 (업로드 순서)"

    # 1~4장: 첫 이미지 파일명으로 원본 데이터셋에서 같은 제품의 C1~C5 를 찾는다
    m = _REALIAD_VIEW_RE.match(os.path.basename(paths[0])) if paths else None
    if not m:
        return None, ("MVAD 판정에는 한 제품을 5개 각도(C1~C5)에서 찍은 이미지 5장이 필요합니다. "
                      "파일명이 Real-IAD 형식이 아니라 나머지 뷰를 찾을 수 없으니 5장을 함께 올려 주세요.")
    idx = _realiad_index(category)
    found = [idx.get(f"{m['pre']}_C{k}_{m['post']}.jpg") for k in range(1, 6)]
    if all(found):
        return found, "파일명으로 Real-IAD 원본에서 C1~C5 자동 탐색"
    return None, (f"파일명({os.path.basename(paths[0])})으로 Real-IAD 원본에서 같은 제품의 5뷰를 찾지 못했습니다. "
                  f"한 제품의 5뷰(C1~C5) 이미지를 함께 올려 주세요.")


def _mvad_score(category: str, imagepath: str, save_visuals: bool):
    """MVAD 공통 호출부. 성공하면 dict, 실패하면 'ERROR: ...' 문자열."""
    thr_info = load_mvad_thresholds().get(category)
    if not thr_info:
        return f"ERROR: '{category}' MVAD 임계값이 없습니다. calibrate_mvad_thresholds.py 를 먼저 실행하세요."
    views, how = resolve_realiad_views(category, imagepath)
    if views is None:
        return f"ERROR: {how}"
    missing = [p for p in views if not os.path.exists(p)]
    if missing:
        return f"ERROR: image not found: {missing[0]}"

    cmd = [MVADPYTHON, MVADENGINE, "--images", *views, "--device", "cuda:0"]
    if save_visuals:
        vis_dir = os.path.join(MVADRESULTDIR, current_context().request_id)
        os.makedirs(vis_dir, exist_ok=True)
        cmd += ["--vis_dir", vis_dir]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = MVADGPU
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=BASE_DIR, env=env, timeout=600)
    except Exception as e:
        return f"ERROR: MVAD 실행 실패: {e}"
    line = next((l for l in reversed(proc.stdout.splitlines()) if l.startswith("RESULT_JSON::")), None)
    if line is None:
        return f"ERROR: MVAD 실행 실패 (code={proc.returncode})\n{(proc.stderr or proc.stdout)[-800:]}"
    r = json.loads(line[len("RESULT_JSON::"):])
    if r.get("status") != "ok":
        return f"ERROR: MVAD 판정 실패: {r.get('error')}"
    thr = float(thr_info["threshold"])
    r.update(threshold=thr, percentile=float(thr_info.get("percentile", 95.0)),
             is_defect=r["sample_score"] > thr, views=views, view_source=how)
    current_context().score = float(r["sample_score"])
    current_context().threshold = thr
    return r


def run_realiad_cls(category: str, imagepath: str) -> str:
    """[1단계] Real-IAD 결함 판정(CLS). MVAD 제품 점수(5뷰 최대)와 임계값으로 정상/불량만 낸다.
    히트맵은 만들지 않는다 ("결함 판정해줘" -> "결함 영역 보여줘" 2단계 흐름)."""
    r = _mvad_score(category, imagepath, save_visuals=False)
    if isinstance(r, str):
        return r

    score, thr, pctl, is_defect = r["sample_score"], r["threshold"], r["percentile"], r["is_defect"]
    worst = f"C{r['max_view'] + 1}"
    ratio = (score / thr - 1.0) * 100.0 if thr else 0.0
    if is_defect:
        reason = (f"MVAD 제품 이상점수 {score:.4f}(가장 높은 뷰 {worst})가 임계값(test-OK p{pctl:g}) {thr:.4f}보다 "
                  f"{score - thr:.4f} 높습니다. 정상 범위를 약 {ratio:.2f}% 초과하여 불량으로 판정했습니다.")
    else:
        reason = (f"MVAD 제품 이상점수 {score:.4f}(가장 높은 뷰 {worst})가 임계값(test-OK p{pctl:g}) {thr:.4f} 이하라 "
                  f"정상 범위 내입니다.")
    views_txt = " | ".join(f"C{i + 1} {s:.4f}" for i, s in enumerate(r["view_scores"]))
    return format_cls_report(category, f"{os.path.basename(r['views'][0])} 외 4뷰", is_defect, [
        f"이상점수(5뷰 중 최대): {score:.4f} (가장 높은 뷰: {worst})",
        f"임계값(test-OK p{pctl:g}): {thr:.4f}",
        f"뷰별 이상점수: {views_txt}",
        f"뷰 구성: {r['view_source']}",
        f"근거 설명: {reason}",
    ])


def run_realiad_seg(category: str, imagepath: str) -> str:
    """[2단계] Real-IAD 결함 영역 표시. MVAD anomaly map 5뷰를 가로로 이어 붙인 한 장을 화면에 띄운다.
    픽셀 마스크가 아니라 '이상 정도'를 나타내는 연속 히트맵이다."""

    r = _mvad_score(category, imagepath, save_visuals=True)
    if isinstance(r, str):
        return r

    score, thr, is_defect = r["sample_score"], r["threshold"], r["is_defect"]
    current_context().is_defect = bool(is_defect)
    # ★ LASTMASKPATH 는 반드시 None ★ (stapp 의 SEG 분기는 LASTMASKPATH 를 "Segmentation Mask" 로 띄운다.
    #   MVAD 는 마스크가 없으므로 overlay 를 넣으면 같은 이미지가 틀린 이름표로 두 장 나온다)
    current_context().overlaypath = r.get("overlay_path")
    current_context().heatmappath = r.get("heatmap_path")
    current_context().maskpath = None
    current_context().segjson = {
        "category": category, "source": "realiad", "model": "MVAD",
        "input_imagepaths": r["views"], "view_source": r["view_source"],
        "sample_score": score, "view_scores": r["view_scores"], "threshold": thr, "is_defect": is_defect,
        "overlayimprovedpath": current_context().overlaypath, "heatmappath": current_context().heatmappath,
        "map_min": r.get("map_min"), "map_max": r.get("map_max"),
    }
    return (
        f"카테고리: {category}\n"
        f"파일명: {os.path.basename(r['views'][0])} 외 4뷰\n"
        f"결함 영역 표시: 5뷰 anomaly map 생성 완료 (왼쪽부터 C1~C5, {os.path.basename(current_context().overlaypath or '-')})\n"
        f"이상 정도 범위: {r.get('map_min', 0):.4f} ~ {r.get('map_max', 0):.4f}\n"
        f"가장 이상한 뷰: C{r['max_view'] + 1}\n"
        f"참고 판정: {'불량' if is_defect else '정상'} (이상점수 {score:.4f}, 임계값 {thr:.4f})\n"
        f"뷰 구성: {r['view_source']}\n"
        f"주의: 픽셀 단위 마스크가 아니라, 붉을수록 정상 패턴에서 멀다는 뜻의 연속 히트맵입니다. "
        f"정확한 결함 경계선이 아닙니다.\n"
    )


def run_dsmvtec_cls(category: str, imagepath: str) -> str:
    """DS-MVTec 어댑터 전용 CLS 판정. predict_dsmvtec_defect가 이미
    분류+판정을 겸하므로 별도 이상탐지 파이프라인을 다시 실행하지 않는다."""
    initialize_classifiers()
    if not os.path.exists(imagepath):
        return f"ERROR: image not found: {imagepath}"

    try:
        _pred_category, confidence, raw_category, is_unseen, threshold = predict_dsmvtec_defect(
            image_path=imagepath, device=DEVICE,
            ckpt_path=CATEGORYCKPTPATH, meta_path=CATEGORYMETAPATH,
        )
    except Exception as e:
        return f"ERROR: DS-MVTec 분류기 호출 실패: {e}"

    base_category, defect_hint = resolve_category(raw_category or _pred_category)
    current_context().confidence = float(confidence)

    if is_unseen or base_category == "unknown":
        current_context().is_defect = None
        return (
            f"카테고리: {category}\n"
            f"파일명: {os.path.basename(imagepath)}\n"
            f"판정: 미확정(unknown)\n"
            f"근거 설명: 학습된 결함 유형으로 확신 있게 분류되지 않았습니다 "
            f"(predicted={raw_category}, confidence={confidence:.4f}, threshold={threshold})."
        )

    is_defect = bool(defect_hint) and defect_hint not in DSMVTecAdapter.NORMAL_LABELS

    if is_defect and base_category == category:
        current_context().defect_type = defect_hint
    extra = [
        f"결함 유형: {defect_hint or '해당 없음'}",
        f"분류 신뢰도: {confidence:.4f}",
        f"근거 설명: DS-MVTec 분류기가 이미지를 '{raw_category}'로 분류했습니다 "
        f"(신뢰도 {confidence:.4f}).",
    ]
    return format_cls_report(category, os.path.basename(imagepath), is_defect, extra)


def run_seg_inference_v2(category: str, imagepath: str) -> str:

    current_context().maskpath = None
    current_context().overlaypath = None
    current_context().originalcopypath = None
    current_context().heatmappath = None
    current_context().segjson = None

    if category not in SEGCKPTMAP:
        return f"ERROR SEG 미지원 카테고리: {category}"

    ckpt = SEGCKPTMAP[category]
    if not os.path.exists(imagepath):
        return f"ERROR: image not found: {imagepath}"
    if not os.path.exists(SEGINFERV2SCRIPT):
        return f"ERROR: seginfer script not found: {SEGINFERV2SCRIPT}"
    if not os.path.exists(ckpt):
        return f"ERROR: checkpoint not found: {ckpt}"

    outdir = os.path.join(SDMCWD, "DN", "results", f"{category}_single", current_context().request_id)
    os.makedirs(outdir, exist_ok=True)

    cmd = [
        sys.executable, SEGINFERV2SCRIPT,
        "--mode", "single",
        "--checkpoint", ckpt,
        "--image_path", os.path.abspath(imagepath),
        "--output_dir", outdir,
        "--encoder", SEGENCODER,
        "--img_size", str(SEGIMGSIZE),
        "--threshold", str(SEGTHRESHOLD),
        "--save_overlay",
        "--save_mask",
    ]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = INFERENCE_GPU

    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=SDMCWD, env=env, timeout=INFERENCE_TIMEOUT)
    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()

    if proc.returncode != 0:
        return (
            f"[ERROR] seg_infer.py 실행 실패 (code={proc.returncode})\n"
            f"CMD: {' '.join(cmd)}\n"
            f"{stderr or stdout}"
        )

    stem = Path(imagepath).stem

    rgbmask_candidates = [
        os.path.join(outdir, f"{stem}_rgb_mask.png"),
        os.path.join(outdir, f"{stem}_rgbmask.png"),
    ]
    overlay_candidates = [
        os.path.join(outdir, f"{stem}_overlay_improved.png"),
        os.path.join(outdir, f"{stem}_overlayimproved.png"),
    ]

    rgbmaskpath = next((p for p in rgbmask_candidates if os.path.exists(p)), None)
    overlaypath = next((p for p in overlay_candidates if os.path.exists(p)), None)
    originalcopypath = os.path.join(outdir, f"{stem}_original.png")
    heatmappath = os.path.join(outdir, f"{stem}_heatmap.png")

    # Streamlit은 일단 mask만 보여주고 있으므로, 기존 변수에 mask 경로를 유지 [file:3]
    if rgbmaskpath and os.path.exists(rgbmaskpath):
        current_context().maskpath = rgbmaskpath
    elif bool(overlaypath and os.path.exists(overlaypath)):
        current_context().maskpath = overlaypath
    else:
        current_context().maskpath = None

    # alias 동기화
    current_context().imagepath = os.path.abspath(imagepath)
    current_context().overlaypath = overlaypath if bool(overlaypath and os.path.exists(overlaypath)) else None
    current_context().originalcopypath = originalcopypath if os.path.exists(originalcopypath) else None
    # 1116: VisA 분할의 heatmap(분할 모델 확률 × 255에 JET 색)은 거의 전부 파란색이고 마스크와 정보가 같아
    # 화면("Anomaly Heatmap #N")에서는 뺌. 파일은 seg_infer.py가 그대로 저장하고 경로는 segjson에 남김.
    # (Real-IAD 분할의 MVAD heatmap은 run_realiad_seg에서 따로 넘기므로 변경 없음)
    saved_heatmap = heatmappath if os.path.exists(heatmappath) else None
    current_context().heatmappath = None

    # 추후 UI(투명도 슬라이더/오버레이)에서 파싱하기 쉽게 JSON도 함께 유지
    current_context().segjson = {
        "category": category,
        "input_imagepath": os.path.abspath(imagepath),
        "checkpoint": ckpt,
        "outputdir": outdir,
        "rgbmaskpath": rgbmaskpath if rgbmaskpath and os.path.exists(rgbmaskpath) else None,
        "overlayimprovedpath": current_context().overlaypath,
        "originalcopypath": current_context().originalcopypath,
        "heatmappath": saved_heatmap,
        "encoder": SEGENCODER,
        "threshold": float(SEGTHRESHOLD),
        "stdout_tail": "\n".join(stdout.splitlines()[-8:]) if stdout else "",
    }


    return (
        f"{category} 카테고리 이미지에 대해 결함 위치 세그멘테이션을 완료했습니다.\n"
        f"화면에 표시된 마스크/오버레이 이미지를 참고해 주세요."
    )


def run_disagreement(category: str, imagepath: str = None, pointcloud: str = None) -> str:
    """M3DM 2D-3D disagreement 엔진 호출 (m3dm 환경에서 subprocess 실행).
    입력 케이스: imagepath만=RGB, pointcloud만=3D, 둘 다=fusion까지.
    반환: JSON 문자열 (s_rgb, s_xyz, s_fusion 등)."""
    if not os.path.exists(M3DMSCRIPT):
        return f"ERROR: m3dm script not found: {M3DMSCRIPT}"
    cmd = [M3DMPYTHON, M3DMSCRIPT, "--category", category]
    if imagepath:
        if not os.path.exists(imagepath):
            return f"ERROR: image not found: {imagepath}"
        cmd += ["--image", os.path.abspath(imagepath)]
    if pointcloud:
        cmd += ["--pointcloud", os.path.abspath(pointcloud)]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = M3DM_GPU
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=M3DMCWD, env=env, timeout=INFERENCE_TIMEOUT)
    if proc.returncode != 0:
        return f"[ERROR] disagreement 실행 실패 (code={proc.returncode})\n{proc.stderr}"
    # JSON에서 message(사람이 읽을 문장)만 반환 (VisA run_cls_inference 방식)
    try:
        _data = json.loads(proc.stdout.strip())
        if _data.get("status") == "ok" and _data.get("message"):
            return _data["message"]
        if _data.get("status") == "error":
            return f"[disagreement 오류] {_data.get('error', '알 수 없음')}"
    except Exception:
        pass
    return proc.stdout


def detect_dataset_source(imgpath: str) -> "tuple[Optional[str], float]":
    """소스 분류기로 데이터셋을 판별한다. 반환: (source | None, confidence). 실패하면 예외."""
    initialize_classifiers()
    if predict_dataset_source is None:
        raise RuntimeError("dataset_classifier 모듈을 불러오지 못했습니다.")
    source_out = predict_dataset_source(imgpath, DATASETSOURCECKPT, device=DATASETSOURCEDEVICE)
    if not ENABLE_MVTEC3D and "mvtec3d" in source_out.get("probabilities", {}):
        # 체크포인트에 mvtec3d 클래스가 남아 있으므로, 빼고 나머지 중 최댓값을 쓴다
        probs = {k: v for k, v in source_out["probabilities"].items() if k != "mvtec3d"}
        total = sum(probs.values()) or 1.0
        best = max(probs, key=probs.get)
        source_out = {"source": best, "confidence": probs[best] / total}
    conf = float(source_out["confidence"])
    return (str(source_out["source"]) if conf >= DATASETSOURCEMINCONF else None), conf


def group_images_for_run(paths: List[str]) -> List[List[str]]:
    """앱이 한 번에 받은 이미지들을 에이전트 실행 단위로 묶는다.
    2~5장이 모두 Real-IAD 로 판별되면 한 제품의 여러 뷰로 보고 한 번에 실행한다(MVAD 5뷰 판정).
    그 외에는 지금처럼 1장씩 따로 실행한다."""
    initialize_classifiers()
    paths = [p for p in paths if p]
    if 2 <= len(paths) <= 5 and predict_dataset_source is not None:
        try:
            if all(detect_dataset_source(p)[0] == "realiad" for p in paths):
                return [paths]
        except Exception as exc:
            print(f"[group_images_for_run] 데이터셋 판별 실패, 1장씩 실행: {exc}")
    return [[p] for p in paths]
