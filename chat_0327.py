import os
import json
import uuid
from datetime import datetime
from typing import List, Dict, Any, Optional

HISTORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat_history.json")

class ChatHistoryManager:
    def __init__(self, filepath: str = HISTORY_FILE):
        self.filepath = filepath
        self._ensure_file()

    def _ensure_file(self):
        if not os.path.exists(self.filepath):
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump({"chats": []}, f, ensure_ascii=False, indent=2)

    def load_all_chats(self) -> List[Dict[str, Any]]:
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            # 최신순 정렬 (내림차순)
            return sorted(data.get("chats", []), key=lambda x: x.get("createdAt", ""), reverse=True)
        except Exception as e:
            print(f"History load failed: {e}")
            return []

    def save_chat(self, chat_data: Dict[str, Any]):
        """새 채팅을 추가하거나 기존 채팅을 업데이트"""
        all_chats = self.load_all_chats()
        
        # 기존 ID가 있는지 확인
        existing_index = next((i for i, c in enumerate(all_chats) if c["id"] == chat_data["id"]), None)
        
        if existing_index is not None:
            all_chats[existing_index] = chat_data
        else:
            all_chats.insert(0, chat_data) # 최신을 맨 앞에

        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump({"chats": all_chats}, f, ensure_ascii=False, indent=2)

    def create_new_chat(self, title: str = "새로운 대화") -> Dict[str, Any]:
        return {
            "id": f"chat_{uuid.uuid4().hex[:8]}",
            "title": title,
            "category": "unknown",
            "createdAt": datetime.now().isoformat(),
            "messages": []
        }

    def append_message(self, chat_id: str, role: str, content: Any, attachments: List[str] = None):
        """메시지 추가 및 저장"""
        all_chats = self.load_all_chats()
        target_chat = next((c for c in all_chats if c["id"] == chat_id), None)
        
        if target_chat:
            msg = {
                "id": f"msg_{uuid.uuid4().hex[:12]}",
                "type": "user" if role == "user" else "agent",
                "content": content,
                "timestamp": datetime.now().isoformat()
            }
            if attachments:
                msg["attachments"] = attachments
            
            target_chat["messages"].append(msg)
            
            # 제목이 '새로운 대화'이고 유저 메시지라면 제목 업데이트 (첫 문장으로)
            if target_chat["title"] == "새로운 대화" and role == "user":
                target_chat["title"] = str(content)[:20] + "..."

            self.save_chat(target_chat)
            
    def get_formatted_history(self, chat_id: str) -> str:
        """특정 채팅방의 대화 내용을 LLM 입력용 텍스트로 변환"""
        all_chats = self.load_all_chats()
        chat_data = next((c for c in all_chats if c["id"] == chat_id), None)
        
        if not chat_data:
            return "대화 내역이 존재하지 않습니다."
            
        formatted_lines = []
        for msg in chat_data.get("messages", []):
            role = "사용자" if msg["type"] == "user" else "AI 에이전트"
            timestamp = msg.get("timestamp", "")[:19]
            
            # 내용은 문자열일 수도 있고, 에이전트의 결과 dict일 수도 있음
            content = msg["content"]
            text_content = ""
            
            if isinstance(content, dict):
                # 에이전트 결과물인 경우 finaltext만 추출
                text_content = content.get("finaltext", str(content))
            else:
                text_content = str(content)
                
            formatted_lines.append(f"[{timestamp}] {role}: {text_content}")
            
        return "\n".join(formatted_lines)
    
    def update_chat_title(self, chat_id: str, new_title: str):
        """특정 채팅방의 제목을 강제로 업데이트"""
        all_chats = self.load_all_chats()
        target_chat = next((c for c in all_chats if c["id"] == chat_id), None)
        
        if target_chat:
            target_chat["title"] = new_title
            self.save_chat(target_chat)
            
            
    def delete_chat(self, chat_id: str) -> bool:
        """특정 채팅방을 삭제하고 성공 여부를 반환"""

        # 현재 저장된 전체 채팅 목록을 불러옴
        all_chats = self.load_all_chats()

        # 삭제할 chat_id를 제외한 채팅들만 남김
        filtered_chats = [c for c in all_chats if c.get("id") != chat_id]

        # 삭제 전후 길이가 같으면 해당 채팅이 없었던 것이라 False 반환
        if len(filtered_chats) == len(all_chats):
            return False

        # 삭제가 반영된 채팅 목록을 JSON 파일에 다시 저장
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump({"chats": filtered_chats}, f, ensure_ascii=False, indent=2)

        # 정상 삭제 완료
        return True