"""백엔드 공개 API: 그래프 조립, 요청 초기화, 스트리밍, 결과 변환."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from functools import partial
from threading import RLock, Lock
from typing import Any, Dict, Iterator, List, Optional

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from config import ENABLE_MVTEC3D, MVTEC3D_CATEGORIES
from chat_0327 import ChatHistoryManager
import agent_nodes as nodes
import troubleshooting
import vision
import rag
import adaptive


@dataclass
class AnalysisRequest:
    usertext: str
    imagepaths: List[str] = field(default_factory=list)
    pointcloud: Optional[str] = None
    forcecategory: Optional[str] = None
    chat_id: Optional[str] = None
    explain_on: bool = False
    review_on: bool = False
    auto_save: bool = False
    allow_item_fields: bool = True


@dataclass
class AnalysisEvent:
    kind: str
    data: Dict[str, Any]


@dataclass
class AnalysisResult:
    task: str
    category: Optional[str]
    source: Optional[str]
    finaltext: str
    imagepath: Optional[str]
    imagepaths: List[str]
    is_defect: Optional[bool] = None
    artifacts: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    experts: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def as_dict(self):
        """The legacy key names remain available for saved chats and UI consumers."""
        result = dict(self.metadata)
        result.update(self.artifacts)
        result.update(task=self.task, routertask=self.task, category=self.category,
                      routercategory=self.category, source=self.source, finaltext=self.finaltext,
                      imagepath=self.imagepath, imagepaths=list(self.imagepaths),
                      is_defect=self.is_defect, error=self.error, experts=dict(self.experts))
        return result


class AgentRuntime:
    """Shared resources and checkpoint memory; transient results live in requests.

    A lock serializes access to the existing in-process classifiers and graph.
    This preserves their previous single-process execution assumptions while
    isolating Streamlit users by chat/thread ID and request_context.
    """
    def __init__(self):
        self.lock = RLock()
        self.training_lock = Lock()
        self.registry = {}
        self.by_name = {}
        self.threads = {}
        self.seeded = set()
        self.refresh_tools()
        self.app = self.build_graph()

    def refresh_tools(self):
        with self.lock:
            vision.refresh_catalog()
            registry, by_name = {}, {}
            for adapter in vision.DATASET_ADAPTERS.values():
                for category in adapter.list_categories():
                    entry = {}
                    for action, supported in (("cls", adapter.supports_cls(category)),
                                              ("seg", adapter.supports_seg(category))):
                        if not supported:
                            continue
                        tool = self.make_tool(action, adapter, category)
                        if tool.name in by_name:
                            raise ValueError(f"도구 이름 충돌: {tool.name}")
                        entry[action] = tool
                        by_name[tool.name] = tool
                    if entry:
                        registry[(adapter.source_key, category)] = entry
            by_name[nodes.summarize_conversation_history.name] = nodes.summarize_conversation_history
            if ENABLE_MVTEC3D:
                tool = StructuredTool.from_function(
                    func=self.check_disagreement, name="check_disagreement_2d_3d",
                    description="MVTec 3D-AD 전용 RGB/3D 결함 판정 교차검증")
                by_name[tool.name] = tool
            # Atomic reference swaps: readers never see a half-built registry.
            self.registry, self.by_name = registry, by_name
            print(f"[TOOLS] 제품 {len(registry)}개, 도구 {len(by_name)}개 등록")

    @staticmethod
    def make_tool(action, adapter, category):
        def run(imagepath: str) -> str:
            if action == "cls" and adapter.source_key == "visa":
                return nodes.run_integrated_analysis(
                    category, imagepath, explain_on=vision.current_context().explain_on)
            return adapter.run_cls(category, imagepath) if action == "cls" else adapter.run_seg(category, imagepath)
        return StructuredTool.from_function(
            func=run, name=vision.make_tool_name(action, adapter.source_key, category),
            description=f"[{adapter.source_key}] {category} {'불량/정상 판정' if action == 'cls' else '결함 위치 표시'} ({action.upper()})")

    @staticmethod
    def check_disagreement(category: str, imagepath: str = None, pointcloud: str = None) -> str:
        if category not in MVTEC3D_CATEGORIES:
            return f"ERROR: MVTec 3D-AD 전용 도구입니다. 지원 카테고리: {MVTEC3D_CATEGORIES}"
        if imagepath and imagepath.lower().endswith((".tif", ".tiff")):
            pointcloud, imagepath = pointcloud or imagepath, None
        if not imagepath and not pointcloud:
            return "ERROR: RGB 이미지 또는 3D 포인트클라우드가 필요합니다."
        return vision.run_disagreement(category, imagepath, pointcloud)

    def run_tools(self, state):
        last = (state.get("messages") or [None])[-1]
        messages = []
        context = vision.current_context()
        # VisA's optional explanation mixes a generated report with the CLS
        # output. The D branch uses the structured verdict directly.
        if state.get("routertask") == "TROUBLESHOOT" and state.get("routerdatasetsource") == "visa":
            context.explain_on = False
        for call in getattr(last, "tool_calls", None) or []:
            tool = self.by_name.get(call["name"])
            try:
                if tool is None:
                    raise ValueError(f"등록되지 않은 도구: {call['name']}")
                args = {key: value for key, value in (call.get("args") or {}).items() if key in tool.args}
                content = str(tool.invoke(args))
            except Exception as exc:
                content = f"ERROR: {call['name']} 실행 실패: {exc}"
            if content.startswith(("ERROR", "[ERROR]", "EXCEPTION:")):
                context.error = content
                context.is_defect = None
            messages.append(ToolMessage(content=content, tool_call_id=call["id"], name=call["name"]))
        return {"messages": messages, "lastclsisdefect": context.is_defect,
                "artifacts": context.as_dict(), "execution_error": context.error}

    def build_graph(self):
        graph = StateGraph(nodes.AgentState)
        graph.add_node("router", nodes.router_agent)
        graph.add_node("orchestrator", partial(nodes.orchestrator_node, registry_getter=lambda: self.registry))
        graph.add_node("override_args", nodes.override_tool_args)
        graph.add_node("tools", self.run_tools)
        graph.add_node("troubleshoot", troubleshooting.troubleshoot_node)
        graph.add_node("finalize", nodes.finalize_answer)
        graph.add_edge(START, "router")
        graph.add_conditional_edges("router", nodes.route_after_router,
                                    {"orchestrator": "orchestrator", "finalize": "finalize"})
        graph.add_conditional_edges("orchestrator", nodes.route_after_orchestrator,
                                    {"override_args": "override_args", "troubleshoot": "troubleshoot", "finalize": "finalize"})
        graph.add_edge("override_args", "tools")
        graph.add_edge("tools", "orchestrator")
        graph.add_edge("troubleshoot", END)
        graph.add_edge("finalize", END)
        return graph.compile(checkpointer=MemorySaver())

    def thread_id(self, chat_id):
        if not chat_id:
            return "request_" + uuid.uuid4().hex
        return self.threads.setdefault(chat_id, chat_id + "_" + uuid.uuid4().hex)

    @staticmethod
    def seed_messages(chat_id, usertext):
        """Restore original conversation messages after reload/process restart.

        The UI saves the current user input before execution. Exclude that last
        message so it is not submitted twice to the checkpoint reducer.
        """
        if not chat_id:
            return []
        manager = ChatHistoryManager()
        chats = manager.load_all_chats()
        chat = next((item for item in chats if item.get("id") == chat_id), {})
        messages = []
        for item in chat.get("messages", []):
            content = item.get("content", "")
            if isinstance(content, dict):
                content = content.get("finaltext", "")
            message_type = item.get("type", item.get("role", ""))
            cls = HumanMessage if message_type == "user" else AIMessage
            messages.append(cls(content=str(content)))
        if messages and isinstance(messages[-1], HumanMessage) and messages[-1].content == usertext:
            messages.pop()
        return messages


_RUNTIME = None
_RUNTIME_LOCK = RLock()


def get_runtime():
    global _RUNTIME
    with _RUNTIME_LOCK:
        if _RUNTIME is None:
            _RUNTIME = AgentRuntime()
        return _RUNTIME


def reset_chat_context(chat_id):
    """A loaded chat gets a fresh graph thread seeded from its saved messages."""
    if _RUNTIME is not None and chat_id:
        with _RUNTIME.lock:
            previous = _RUNTIME.threads.pop(chat_id, None)
            if previous:
                _RUNTIME.seeded.discard(previous)


def _initial_state(request, seed):
    paths = [path for path in request.imagepaths if path]
    # Explicitly reset per-turn values even when a checkpointer retained them.
    return {"messages": seed + [HumanMessage(content=request.usertext)], "chat_id": request.chat_id,
            "routerimagepath": paths[0] if paths else None, "routerimagepaths": paths,
            "routerpointcloud": request.pointcloud, "forcecategory": request.forcecategory,
            "explain_on": request.explain_on, "lastclsisdefect": None,
            "quality_verdict": "", "cause_analysis": "", "history_check": "", "action_plan": "",
            "quality_rag_doc": "", "cause_rag_doc": "", "history_rag_doc": "", "guide_rag_doc": "",
            "troubleshooting_result": None, "allow_item_fields": request.allow_item_fields,
            "artifacts": {}, "execution_error": None}


def stream_analysis(request: AnalysisRequest) -> Iterator[AnalysisEvent]:
    runtime = get_runtime()
    paths = [path for path in request.imagepaths if path]
    with runtime.lock, vision.request_context(paths[0] if paths else None, request.explain_on) as context:
        thread_id = runtime.thread_id(request.chat_id)
        seed = runtime.seed_messages(request.chat_id, request.usertext) if thread_id not in runtime.seeded else []
        state = _initial_state(request, seed)
        final = dict(state)
        runtime.seeded.add(thread_id)
        # The backend, rather than the UI, interprets LangGraph updates.
        for mode, update in runtime.app.stream(state, config={"configurable": {"thread_id": thread_id}},
                                               stream_mode=["updates", "custom"]):
            if mode == "custom":
                yield AnalysisEvent("expert", update)
                continue
            for node_name, output in update.items():
                if output is None:
                    continue
                for key, value in output.items():
                    if key == "messages":
                        final["messages"] = nodes.add_messages(final.get("messages", []), value)
                    else:
                        final[key] = value
                if node_name == "router":
                    yield AnalysisEvent("routing", {"task": output.get("routertask"), "category": output.get("routercategory"),
                                                    "source": output.get("routerdatasetsource")})

        finaltext = next((str(message.content) for message in reversed(final.get("messages", []))
                          if isinstance(message, AIMessage) and message.content and not getattr(message, "tool_calls", None)), "")
        metadata = {"categoryconf": final.get("routercategoryconf"), "category_pred": final.get("routercategory_pred"),
                    "categoryconf_pred": final.get("routercategoryconf_pred"), "category_mismatch": final.get("routercategory_mismatch"),
                    "productid": final.get("routerproductid"), "review_enabled": request.review_on}
        if final.get("troubleshooting_result"):
            # Retain the published result key for saved chats and API clients.
            metadata.update(troubleshoot_d=final["troubleshooting_result"], review_enabled=False)
            if request.review_on:
                metadata["review_verdict"] = "SKIPPED_4D"
                yield AnalysisEvent("review", metadata.copy())
        elif request.review_on and finaltext:
            raw = finaltext
            try:
                report = nodes.review_final_text(request.usertext, raw)
                verdict = nodes.extract_verdict(report)
                if verdict in {"REVISE", "BLOCK"}:
                    finaltext = nodes.extract_safe_answer(report) or raw
                metadata.update(review_report=report, review_verdict=verdict, raw_finaltext=raw, reviewed_finaltext=finaltext)
                if verdict == "UNKNOWN":
                    metadata["review_warning"] = "검수 모델이 형식을 위반하여 원문을 유지했습니다."
            except Exception as exc:
                metadata["review_warning"] = f"검수 실패로 원문을 유지했습니다: {type(exc).__name__}"
            yield AnalysisEvent("review", metadata.copy())
        experts = {role: {"text": final.get(text_key, ""), "rag_doc": final.get(rag_key, "")}
                   for role, (_, _, text_key, rag_key) in troubleshooting.EXPERTS.items()}
        result = AnalysisResult(task=final.get("routertask", "UNKNOWN"), category=final.get("routercategory"),
                                source=final.get("routerdatasetsource"), finaltext=finaltext,
                                imagepath=final.get("routerimagepath"), imagepaths=final.get("routerimagepaths") or [],
                                is_defect=final.get("lastclsisdefect"), artifacts=context.as_dict(),
                                metadata=metadata, experts=experts, error=context.error or final.get("execution_error"))
        result.metadata["is_rag_saved"] = False
        if request.auto_save and not result.error and (final.get("troubleshooting_result") or {}).get("status") != "needs_input":
            yield AnalysisEvent("memory", {"message": "대화의 기억 가치를 평가하고 있습니다."})
            try:
                if rag.evaluate_turn_for_rag(request.usertext, result.finaltext, result.task):
                    result.metadata["is_rag_saved"] = rag.save_conversation_turn_for_rag(
                        user_text=request.usertext, ai_text=result.finaltext, chat_id=request.chat_id or thread_id,
                        image_paths=result.imagepaths, hint_task=result.task, hint_category=result.category or "unknown")
            except Exception as exc:
                result.metadata["memory_warning"] = f"자동 기억 저장 실패: {exc}"
        yield AnalysisEvent("completed", {"result": result})


def run_analysis(request: AnalysisRequest) -> AnalysisResult:
    events = stream_analysis(request)
    try:
        for event in events:
            if event.kind == "completed":
                return event.data["result"]
    finally:
        events.close()
    raise RuntimeError("에이전트가 최종 결과를 반환하지 않았습니다.")


def inspect_product(source: str, category: str, imagepaths: List[str], action="cls"):
    """Deterministic inspection API used by the realtime monitor (no routing LLM)."""
    runtime = get_runtime()
    with runtime.lock, vision.request_context(imagepaths[0] if imagepaths else None) as context:
        tool = runtime.registry.get((source, category), {}).get(action)
        try:
            if tool is None:
                raise ValueError(f"{source}/{category}: {action} 도구가 없습니다.")
            text = str(tool.invoke({"imagepath": ",".join(imagepaths)}))
            if text.startswith(("ERROR", "[ERROR]", "EXCEPTION:")):
                context.error = text
        except Exception as exc:
            text = context.error = f"ERROR: {exc}"
        return {**context.as_dict(), "finaltext": text, "source": source, "category": category}


def group_images_for_run(paths):
    runtime = get_runtime()
    with runtime.lock:
        return vision.group_images_for_run(paths)


def stream_adaptive_training(category):
    runtime = get_runtime()
    if not runtime.training_lock.acquire(blocking=False):
        yield adaptive.TrainingEvent("completed", "다른 세션에서 적응학습이 이미 실행 중입니다.", success=False)
        return
    try:
        with runtime.lock:
            for event in adaptive.stream_training(category):
                if event.kind == "completed" and event.success:
                    try:
                        runtime.refresh_tools()
                    except Exception as exc:
                        yield adaptive.TrainingEvent("completed", f"학습 후 도구 갱신 실패: {exc}", success=False)
                        return
                yield event
    finally:
        runtime.training_lock.release()


def runagent_for_streamlit(usertext, imagepath=None, forcecategory=None, chat_id=None, explain_on=False):
    """Compatibility wrapper: same implementation as the streaming UI path."""
    request = AnalysisRequest(usertext, [imagepath] if imagepath else [], forcecategory=forcecategory,
                              chat_id=chat_id, explain_on=explain_on)
    return run_analysis(request).as_dict()


def runagent_userinput(userinput):
    print(run_analysis(AnalysisRequest(userinput)).finaltext)


def decide_adaptive_registration(usertext):
    return adaptive.decide_adaptive_registration(usertext)


def review_final_text(user_request, final_text):
    return nodes.review_final_text(user_request, final_text)


def generate_chat_title(user_text, agent_text):
    return nodes.generate_chat_title(user_text, agent_text)


def evaluate_turn_for_rag(user_text, ai_text, task):
    return rag.evaluate_turn_for_rag(user_text, ai_text, task)


def save_conversation_turn_for_rag(*args, **kwargs):
    return rag.save_conversation_turn_for_rag(*args, **kwargs)
