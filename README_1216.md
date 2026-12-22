# 제조 불량 분석 에이전트 1216

## 적용

기존 프로젝트를 백업하고 Streamlit을 종료합니다. 1206 서버의 프로젝트 폴더에 이 ZIP의 내용을 복사합니다. 기존 가중치, DB, winclip_adapt와 외부 분류기 등 서버 자원은 유지합니다. 1216은 pipeline4d 폴더와 1206용 실행 파일을 읽지 않습니다. 두 버전은 agent_nodes.py와 rag.py 등을 공유하므로 예전 버전으로 돌아갈 때는 백업 전체를 사용하세요. 1206 패치를 추가로 적용할 필요가 없습니다.

기존 환경과 동일한 작업 디렉터리에서 실행합니다.

```bash
streamlit run stapp_1216.py
```

config.py의 CHROMA_DB_DIR와 defect_knowledge_base_v2 컬렉션을 그대로 사용합니다. 환경변수가 없으면 실행 위치 기준 ./chroma_db를 사용합니다. 이전에 사용하던 DB와 같은 위치인지 확인하세요.

## 소스 구성

루트의 실행 코드 11개와 선택적으로 사용하는 tests 폴더로 구성됩니다.

| 파일 | 담당 범위 |
|---|---|
| stapp_1216.py, ui_components.py | Streamlit 입력과 결과, 전문가 진행 화면 |
| new_agent_1216.py | 그래프 조립, 스트리밍, 검수 적용 여부와 공개 API |
| agent_nodes.py | 공통 상태, 질문 라우팅, 도구 선택과 일반 응답 |
| troubleshooting.py | 관찰 준비, 단계별 검색과 판단, 원문 보존, 보고서 조립, 그래프 노드 |
| vision.py, adaptive.py | 비전 판정과 적응학습 |
| rag.py, config.py | 공용 모델, 벡터 DB, 환경 설정 |
| chat_0327.py, reports.py | 대화 보관, 로그와 PDF |

## 트러블슈팅 코드 안내

- troubleshoot_node가 이번 요청의 판정과 질문을 확인하고 sample_from_turn이 관찰을 정리합니다.
- run_troubleshooting에 전체 실행 순서가 있습니다. 각 역할의 지시문과 검증은 quality_agent, cause_agent, history_agent, guide_agent, final_agent에 있습니다.
- retrieve는 단계별 상위 한 건을 검색합니다. 이력은 제품 기준으로 찾고, 나머지는 결함 유형까지 먼저 적용한 뒤 필요할 때 제품 기준으로 재시도합니다.
- group_cause가 관련 공정 문서의 설비와 전체 메커니즘을 묶습니다. 이력과 가이드가 이 묶음으로 검색하고 모델 판단을 수행합니다. 토론 루프는 없습니다.
- final_agent가 근거 ID의 순서와 SOP 포함 상태를 검증하고 render_report가 보고서를 만듭니다. 그래프는 이 노드에서 종료되며 자유 서술 검수를 생략합니다.
- 공개 결과의 finaltext, experts, troubleshoot_d, SKIPPED_4D와 phase4_d_pipeline 식별자는 호환성을 위해 유지합니다. 선택적 진단 JSON에서 이전의 중복 front.state와 front.diagnostics는 제거했습니다. 단계별 결과는 front, 호출·검색 기록은 최상위 formatter_calls, final_calls, search_attempts에서 확인합니다.

## 이미지 테스트

지원 제품의 불량 이미지 한 장에 아래처럼 질문합니다. 실제 확인한 값만 입력하세요.

```text
불량이면 원인과 조치를 알려줘
결함 유형: cut
실측: 길이 12 px
```

분류기가 결함 유형을 제공하면 해당 줄은 생략할 수 있습니다. 유형이 없거나 충돌하면 입력 확인을 요청합니다. 치수가 없으면 등급을 Unknown으로 보류하며 등급별 즉시 조치를 제시하지 않습니다. 신뢰도와 이상점수는 치수로 사용하지 않습니다. 여러 제품을 한 번에 올리면 질문의 공통 입력값을 각 제품에 적용하지 않습니다. 정상 판정은 기존 경로를 유지합니다.

## 선택 검증

루트에서 실행합니다. 첫 명령은 모델 없이 그래프를 테스트합니다. 나머지 명령에는 연구 서버 자원이 필요합니다.

```bash
python -m unittest discover -s tests -v
PYTHONPATH=. python tests/verify_server.py --case tests/example.json --trace trace_1216.json
PYTHONPATH=. python tests/verify_server.py --image /실제/불량이미지.png
```

관찰 재생은 입력 JSON에 제공된 관찰을 그대로 사용합니다. trace 파일은 새 이름을 지정하세요. 검색 문서와 모델 입출력이 포함되므로 필요 없으면 --trace 옵션을 생략하면 됩니다. 이미지 검증 명령은 불량 트러블슈팅 완료 경로를 확인합니다.

개발 환경에서 Python 3.12, LangGraph 1.3.3, langchain-core 1.9.5로 모의 테스트 10개를 통과했습니다. 다섯 등급의 모의 사례와 치수 누락 사례에서 1206 이식본의 모델 입력, 검색, 이벤트, 보고서와 일치했습니다. 실제 Gemma 성능, Critical 49건 재평가와 Streamlit 전체 실행은 연구 서버에서 확인할 항목입니다.
