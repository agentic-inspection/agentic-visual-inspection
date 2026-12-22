"""Server smoke check. Replay a supplied observation or run a real image."""
import argparse
import json
from pathlib import Path

import config
import rag
from troubleshooting import Sample, run_troubleshooting


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--case", type=Path, help="단일 관찰 JSON 파일")
    source.add_argument("--image", type=Path, help="라이브 이미지 경로")
    parser.add_argument("--question", default="불량이면 원인과 조치 방법을 알려줘")
    parser.add_argument("--trace", type=Path, help="관찰 재생 시 원문과 모델 입출력 저장 (새 파일)")
    args = parser.parse_args()
    if args.image and args.trace:
        parser.error("--trace는 --case에서만 사용합니다.")
    db = Path(config.CHROMA_DB_DIR).resolve()
    print("DB", db, "model", config.ORCH_MODEL, "embedding", config.EMBEDDING_MODEL)
    if not db.is_dir():
        parser.error("CHROMA_DB_DIR에 기존 DB 경로를 지정하세요.")
    collection = rag.chroma_client.get_collection(name="defect_knowledge_base_v2")
    if not collection.count():
        parser.error("지식 컬렉션이 비어 있습니다.")
    if args.image:
        import new_agent_1216 as api
        if not args.image.is_file():
            parser.error("이미지 경로를 확인하세요.")
        result = api.run_analysis(api.AnalysisRequest(args.question, [str(args.image.resolve())], review_on=True))
        print(result.task, result.category, result.is_defect, result.error)
        print(result.finaltext)
        info = result.metadata.get("troubleshoot_d", {})
        print(json.dumps(info, ensure_ascii=False, indent=2))
        if result.error or info.get("status") != "completed" or result.metadata.get("review_verdict") != "SKIPPED_4D":
            raise SystemExit("트러블슈팅 완료 경로가 아닙니다. 라우팅, 불량 판정 및 유형 입력을 확인하세요.")
        return
    obj = json.loads(args.case.read_text(encoding="utf-8"))
    sample = Sample(obj["category"], obj["defect_type"], obj.get("observation") or obj.get("vision_raw_mock"),
                    obj.get("user_question") or args.question)
    if not all(isinstance(v, str) and v.strip() for v in (sample.category, sample.defect_type, sample.observation)):
        parser.error("category, defect_type, observation이 필요합니다.")
    trace = {}
    if args.trace and args.trace.exists():
        parser.error("새 trace 파일명을 지정하세요.")
    try:
        answer, info = run_troubleshooting(sample, trace=trace)
        trace["answer"] = answer
        print(answer)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        front = trace["front"]
        if not info["mechanism_sha256"] or not front["quality_block"] and info["grade"] in ("Critical","Major","Minor"):
            raise SystemExit("관련 원인 또는 등급 근거가 부족합니다. DB와 결함 유형을 확인하세요.")
        if info["grade"] == "Critical" and not info["selection"]["include_sop"]:
            raise SystemExit("Critical SOP가 없습니다. 가이드 검색 결과를 확인하세요.")
        if info["grade"] == "Unknown":
            raise SystemExit("등급 판정이 보류되었습니다. 관찰과 기준서를 확인하세요.")
    finally:
        if args.trace:
            with args.trace.open("x", encoding="utf-8") as out:
                json.dump(trace, out, ensure_ascii=False, indent=2, default=str)


if __name__ == "__main__":
    main()
