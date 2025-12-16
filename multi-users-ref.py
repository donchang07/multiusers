"""
PDF 기반 멀티유저 멀티세션 RAG 챗봇
- Supabase 인증/세션 저장/로드
- OpenAI/Anthropic/Gemini 키를 사이드바에서 입력
- Streamlit Cloud 호환
"""

import os
import sys
import streamlit as st
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from supabase import create_client, Client
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from pydantic import Field, PrivateAttr
import re

# 현재 디렉토리를 Python 경로에 추가
current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

# 환경 변수 로드 (로컬 개발용 - Streamlit Cloud에서는 secrets 사용)
# Streamlit Cloud에서는 secrets가 우선이므로, 로컬에서만 .env 파일 로드
try:
    # Streamlit이 실행 중이고 secrets가 있으면 .env 로드 안 함
    if hasattr(st, "secrets"):
        try:
            # secrets가 있으면 .env 파일은 로드하지 않음 (Streamlit Cloud)
            if st.secrets:
                pass  # secrets 사용
            else:
                load_dotenv()  # secrets가 없으면 .env 로드
        except Exception:
            load_dotenv()  # secrets 접근 실패 시 .env 로드
    else:
        load_dotenv()  # Streamlit이 초기화되지 않았으면 .env 로드
except Exception:
    load_dotenv()  # 예외 발생 시 .env 로드

# 텍스트 정제 함수
def sanitize_text(text: str) -> str:
    """제어문자를 제거해 DB 저장 시 오류를 최소화."""
    if text is None:
        return ""
    cleaned = text.replace("\x00", "")
    cleaned = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)
    return cleaned

# Supabase 클라이언트 초기화
@st.cache_resource
def init_supabase() -> Optional[Client]:
    """Supabase 클라이언트 초기화 (Streamlit Cloud secrets 우선 사용)"""
    # Streamlit Cloud secrets 우선 확인 (배포 환경용)
    try:
        if hasattr(st, "secrets"):
            try:
                secrets_dict = st.secrets
                # Streamlit Cloud secrets에서 환경 변수로 로드
                for key in ["SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY", "SUPABASE_ANON_KEY"]:
                    try:
                        if key in secrets_dict:
                            os.environ[key] = str(secrets_dict[key])
                    except Exception:
                        pass
            except Exception:
                # secrets 파일이 없으면 .env 파일 사용 (로컬 개발)
                pass
    except Exception:
        pass  # Streamlit이 초기화되지 않았어도 계속 진행
    
    # 환경 변수에서 Supabase 설정 가져오기 (secrets 또는 .env에서)
    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_ANON_KEY")
    
    if not supabase_url or not supabase_key:
        return None
    
    try:
        client = create_client(supabase_url, supabase_key)
        # 연결 테스트
        client.table("sessions").select("id").limit(1).execute()
        return client
    except Exception as e:
        # session_state는 Streamlit이 실행 중일 때만 사용 가능
        try:
            if hasattr(st, "session_state"):
                st.session_state.supabase_error = str(e)
        except Exception:
            pass
        return None

supabase = init_supabase()

def get_supabase_status() -> Dict[str, Any]:
    """Supabase 연결/환경 상태 점검"""
    url = os.getenv("SUPABASE_URL")
    service_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    anon_key = os.getenv("SUPABASE_ANON_KEY")
    key = service_key or anon_key
    
    status: Dict[str, Any] = {
        "has_url": bool(url),
        "has_service_key": bool(service_key),
        "has_anon_key": bool(anon_key),
        "has_key": bool(key),
        "connected": supabase is not None,
        "query_ok": False,
        "error": None,
    }
    
    if supabase:
        try:
            supabase.table("sessions").select("id").limit(1).execute()
            status["query_ok"] = True
        except Exception as e:
            status["error"] = str(e)
    elif hasattr(st.session_state, "supabase_error"):
        status["error"] = st.session_state.supabase_error
    elif not url:
        status["error"] = "SUPABASE_URL이 설정되지 않았습니다."
    elif not key:
        status["error"] = "SUPABASE_SERVICE_ROLE_KEY 또는 SUPABASE_ANON_KEY가 설정되지 않았습니다."
    
    return status

# Supabase 기반 Retriever (user_id 필터링 포함)
class SessionRetriever(BaseRetriever):
    """세션별 벡터 검색 Retriever (user_id 필터링)"""
    
    k: int = Field(default=10, description="검색할 문서 수")
    _supabase: Client = PrivateAttr()
    _embeddings: OpenAIEmbeddings = PrivateAttr()
    _session_id: Optional[str] = PrivateAttr()
    _user_id: Optional[str] = PrivateAttr()
    
    def __init__(self, supabase_client: Client, embeddings: OpenAIEmbeddings, session_id: Optional[str] = None, user_id: Optional[str] = None, k: int = 10):
        super().__init__(k=k)
        self._supabase = supabase_client
        self._embeddings = embeddings
        self._session_id = session_id
        self._user_id = user_id
    
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """쿼리에 대한 유사 문서 검색"""
        try:
            query_embedding = self._embeddings.embed_query(query)
            
            # Supabase RPC 함수 호출 (user_id 필터링)
            rpc_params = {
                'query_embedding': query_embedding,
                'match_threshold': 0.7,
                'match_count': self.k * 2,
                'filter_user_id': self._user_id if self._user_id else None
            }
            
            result = self._supabase.rpc('match_documents', rpc_params).execute()
            
            documents = []
            if result.data:
                for item in result.data:
                    metadata = item.get('metadata', {})
                    item_session_id = metadata.get('session_id') if isinstance(metadata, dict) else None
                    item_user_id = item.get('user_id') if 'user_id' in item else None
                    
                    # session_id와 user_id 필터링
                    if self._session_id and item_session_id != self._session_id:
                        continue
                    if self._user_id and item_user_id != self._user_id:
                        continue
                    
                    doc = Document(
                        page_content=item.get('content', ''),
                        metadata=metadata if isinstance(metadata, dict) else {}
                    )
                    documents.append(doc)
                    
                    if len(documents) >= self.k:
                        break
            
            return documents
        except Exception as e:
            import traceback
            st.error(f"Retriever 오류: {str(e)}")
            st.error(traceback.format_exc())
            return []

# 페이지 설정
st.set_page_config(
    page_title="PDF 기반 멀티유저 멀티세션 RAG 챗봇",
    page_icon="📚",
    layout="wide"
)

# 초기 상태 설정
if "conversation_memory" not in st.session_state:
    st.session_state.conversation_memory = []

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "current_session_id" not in st.session_state:
    st.session_state.current_session_id = str(uuid.uuid4())

if "selected_model" not in st.session_state:
    st.session_state.selected_model = "gpt-5.1"

if "sessions_loaded" not in st.session_state:
    st.session_state.sessions_loaded = False

if "user_id" not in st.session_state:
    st.session_state.user_id = None

if "user_email" not in st.session_state:
    st.session_state.user_email = None

# CSS 스타일 (ref.py 참고)
st.markdown("""
<style>
/* 헤딩 스타일 */
h1 {
    font-size: 1.4rem !important;
    font-weight: 600 !important;
    color: #ff69b4 !important; /* 분홍색 */
}
h2 {
    font-size: 1.2rem !important;
    font-weight: 600 !important;
    color: #ffd700 !important; /* 노랑색 */
}
h3 {
    font-size: 1.1rem !important;
    font-weight: 600 !important;
    color: #1f77b4 !important; /* 청색 */
}
h4 {
    font-size: 1.1rem !important;
    font-weight: 600 !important;
}
h5 {
    font-size: 1rem !important;
    font-weight: 600 !important;
}
h6 {
    font-size: 0.95rem !important;
    font-weight: 600 !important;
}

/* 채팅 메시지 스타일 */
.stChatMessage {
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
}

/* 답변 내용 스타일 */
.stChatMessage p {
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
    margin: 0.5rem 0 !important;
}

/* 리스트 스타일 */
.stChatMessage ul, .stChatMessage ol {
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
    margin: 0.5rem 0 !important;
}

.stChatMessage li {
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
    margin: 0.3rem 0 !important;
}

/* 강조 텍스트 스타일 */
.stChatMessage strong, .stChatMessage b {
    font-size: 0.95rem !important;
    font-weight: 600 !important;
}

/* 인용문 스타일 */
.stChatMessage blockquote {
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
    margin: 0.5rem 0 !important;
    padding-left: 1rem !important;
    border-left: 3px solid #e0e0e0 !important;
}

/* 코드 스타일 */
.stChatMessage code {
    font-size: 0.9rem !important;
    background-color: #f5f5f5 !important;
    padding: 0.2rem 0.4rem !important;
    border-radius: 3px !important;
}

/* 전체 텍스트 일관성 */
.stChatMessage * {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
}

/* 버튼 스타일 */
.stButton > button {
    background-color: #ff69b4 !important;
    color: white !important;
    border: none !important;
    border-radius: 5px !important;
    padding: 0.5rem 1rem !important;
    font-weight: bold !important;
}

.stButton > button:hover {
    background-color: #ff1493 !important;
}

/* 사이드바 버튼 폰트 크기 축소 */
.stSidebar .stButton > button {
    font-size: 0.7rem !important;
    padding: 0.3rem 0.65rem !important;
}
</style>
""", unsafe_allow_html=True)

# 제목
st.markdown("""
<div style="text-align: center; margin-top: -4rem; margin-bottom: 0.5rem;">
    <h1 style="font-size: 2.5rem; font-weight: bold; margin: 0;">
        <span style="color: #1f77b4;">PDF</span> 
        <span style="color: #ffffff; font-size: 0.7em;">기반</span> 
        <span style="color: #9b59b6;">멀티유저</span>
        <span style="color: #ffd700;">멀티세션</span> 
        <span style="color: #d62728; font-size: 0.7em;">RAG 챗봇</span>
    </h1>
</div>
""", unsafe_allow_html=True)

st.markdown("PDF 파일을 업로드하고 내용에 관해 질문해보세요!")

# 인증 함수들
def sign_up(email: str, password: str) -> tuple[Optional[Any], Optional[str]]:
    """회원가입"""
    if not supabase:
        return None, "Supabase 연결이 없습니다."
    try:
        response = supabase.auth.sign_up({
            "email": email,
            "password": password
        })
        if response.user:
            return response, None
        return None, "회원가입에 실패했습니다."
    except Exception as e:
        return None, str(e)

def sign_in(email: str, password: str) -> tuple[Optional[Any], Optional[str]]:
    """로그인"""
    if not supabase:
        return None, "Supabase 연결이 없습니다."
    try:
        response = supabase.auth.sign_in_with_password({
            "email": email,
            "password": password
        })
        if response.user:
            return response, None
        return None, "로그인에 실패했습니다."
    except Exception as e:
        return None, str(e)

def sign_out():
    """로그아웃"""
    if supabase:
        try:
            supabase.auth.sign_out()
        except:
            pass
    st.session_state.user_id = None
    st.session_state.user_email = None
    st.session_state.chat_history = []
    st.session_state.conversation_memory = []
    st.session_state.current_session_id = str(uuid.uuid4())
    st.session_state.retriever = None
    st.session_state.processed_files = []

# 세션 관리 함수들
def get_sessions() -> List[Dict]:
    """Supabase에서 현재 사용자의 세션 목록 가져오기"""
    if not supabase or not st.session_state.user_id:
        return []
    
    try:
        result = supabase.table("sessions").select(
            "id, title, created_at, updated_at, session_id"
        ).eq("user_id", st.session_state.user_id).order("updated_at", desc=True).limit(100).execute()
        
        if result.data:
            return result.data
        else:
            return []
    except Exception as e:
        st.error(f"세션 목록 조회 실패: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        return []

def create_session() -> Optional[str]:
    """새 세션 생성"""
    if not supabase or not st.session_state.user_id:
        return None
    
    try:
        session_id = str(uuid.uuid4())
        result = supabase.table("sessions").insert({
            "id": session_id,
            "session_id": session_id,
            "user_id": st.session_state.user_id,
            "title": "New Chat"
        }).execute()
        
        if result.data:
            return result.data[0]["id"]
        return None
    except Exception as e:
        st.error(f"세션 생성 실패: {str(e)}")
        return None

def save_session(session_id: str):
    """현재 세션을 Supabase에 저장"""
    if not supabase or not st.session_state.user_id:
        st.error("Supabase 연결이 없거나 로그인이 필요합니다.")
        return False
    
    try:
        session_data = {
            "id": session_id,
            "session_id": session_id,
            "user_id": st.session_state.user_id,
            "title": "New Chat"
        }
        
        # 세션 제목 자동 생성 (첫 질문과 답변이 있을 때)
        if len(st.session_state.chat_history) >= 2:
            user_msg = next((msg["content"] for msg in st.session_state.chat_history if msg["role"] == "user"), "")
            ai_msg = next((msg["content"] for msg in st.session_state.chat_history if msg["role"] in ["assistant", "ai"]), "")
            
            if user_msg and ai_msg:
                try:
                    # API 키 가져오기 (사이드바에서 입력한 값)
                    api_key = os.getenv("OPENAI_API_KEY")
                    if api_key:
                        llm = ChatOpenAI(model="gpt-5.1", temperature=0.7, openai_api_key=api_key)
                        prompt = f"""다음 질문과 답변을 기반으로 핵심 키워드 2-3개를 추출하여 간결한 세션 제목을 생성해주세요.

사용자 질문: {user_msg[:200]}
AI 답변: {ai_msg[:300]}

요구사항:
- 핵심 키워드 2-3개를 조합하여 제목 생성
- 15-20자 이내의 간결한 제목
- 한글로 작성
- 따옴표나 특수문자 없이 작성
- 키워드만 조합한 형태로 작성
- 제목만 출력하세요 (설명 없이)

제목:"""
                        title = llm.invoke(prompt).content.strip()
                        title = title.strip('"').strip("'").strip()
                        if len(title) > 30:
                            title = title[:27] + "..."
                        session_data["title"] = title if title else "New Chat"
                except Exception as e:
                    pass
        
        # 기존 세션이 있는지 확인
        try:
            existing = supabase.table("sessions").select("id").eq("id", session_id).eq("user_id", st.session_state.user_id).execute()
        except Exception as e:
            st.error(f"세션 조회 실패: {str(e)}")
            return False
        
        if existing.data:
            # 업데이트
            try:
                update_data = {"title": session_data.get("title", "New Chat")}
                supabase.table("sessions").update(update_data).eq("id", session_id).eq("user_id", st.session_state.user_id).execute()
            except Exception as e:
                st.error(f"세션 업데이트 실패: {str(e)}")
                return False
        else:
            # 새로 생성
            try:
                supabase.table("sessions").insert(session_data).execute()
            except Exception as e:
                st.error(f"세션 생성 실패: {str(e)}")
                return False
        
        # 메시지 저장
        existing_messages = []
        try:
            messages_result = supabase.table("messages").select("id, role, content").eq("session_id", session_id).execute()
            if messages_result.data:
                existing_messages = [(msg.get("role"), msg.get("content", "")[:1000]) for msg in messages_result.data]
        except Exception as e:
            pass
        
        saved_count = 0
        for msg in st.session_state.chat_history:
            try:
                role = msg.get("role")
                if not role:
                    continue
                
                if role == "assistant":
                    role = "ai"
                
                msg_content = str(msg.get("content", "")).strip()
                if not msg_content:
                    continue
                
                # 중복 체크
                msg_content_preview = msg_content[:1000]
                is_duplicate = False
                for existing_role, existing_content_preview in existing_messages:
                    if existing_role == role and existing_content_preview == msg_content_preview:
                        is_duplicate = True
                        break
                
                if is_duplicate:
                    continue
                
                # 메시지 저장
                try:
                    result = supabase.table("messages").insert({
                        "session_id": str(session_id),
                        "role": str(role),
                        "content": str(msg_content)
                    }).execute()
                    
                    if result.data:
                        saved_count += 1
                        existing_messages.append((role, msg_content_preview))
                except Exception as e:
                    pass
            except Exception as e:
                continue
        
        return True
    except Exception as e:
        import traceback
        st.error(f"세션 저장 중 오류 발생: {str(e)}")
        st.error(traceback.format_exc())
        return False

def load_session(session_id: str) -> bool:
    """Supabase에서 세션 로드"""
    if not supabase or not st.session_state.user_id:
        st.error("Supabase 연결이 없거나 로그인이 필요합니다.")
        return False
    
    try:
        result = supabase.table("messages").select(
            "id, role, content, created_at"
        ).eq("session_id", session_id).execute()
        
        if result.data:
            from datetime import datetime
            result.data.sort(key=lambda x: x.get("created_at", ""))
        
        if result.data and len(result.data) > 0:
            st.session_state.chat_history = []
            st.session_state.conversation_memory = []
            
            loaded_count = 0
            for msg in result.data:
                role = msg.get("role", "")
                content = msg.get("content", "")
                
                if not role or not content:
                    continue
                
                display_role = "assistant" if role == "ai" else role
                
                st.session_state.chat_history.append({
                    "role": display_role,
                    "content": content
                })
                
                if role == "user":
                    st.session_state.conversation_memory.append(f"사용자: {content}")
                elif role == "ai":
                    st.session_state.conversation_memory.append(f"AI: {content}")
                
                loaded_count += 1
            
            # Retriever 복원
            try:
                api_key = os.getenv("OPENAI_API_KEY")
                if api_key:
                    embeddings = OpenAIEmbeddings(openai_api_key=api_key)
                    st.session_state.retriever = SessionRetriever(
                        supabase,
                        embeddings,
                        session_id,
                        st.session_state.user_id,
                        k=10
                    )
                else:
                    st.session_state.retriever = None
            except Exception as e:
                st.session_state.retriever = None
                st.warning(f"Retriever 복원 실패: {str(e)}")
            
            if loaded_count > 0:
                return True
            else:
                return False
        else:
            st.session_state.chat_history = []
            st.session_state.conversation_memory = []
            st.session_state.retriever = None
            return True
    except Exception as e:
        st.error(f"세션 로드 실패: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        return False

def delete_session(session_id: str) -> bool:
    """세션 삭제"""
    if not supabase or not st.session_state.user_id:
        return False
    
    try:
        # 문서 삭제
        try:
            all_docs = supabase.table("documents").select("id, metadata, user_id").eq("user_id", st.session_state.user_id).execute()
            if all_docs.data:
                deleted_count = 0
                for doc in all_docs.data:
                    metadata = doc.get("metadata", {})
                    if isinstance(metadata, dict) and metadata.get("session_id") == session_id:
                        try:
                            supabase.table("documents").delete().eq("id", doc["id"]).execute()
                            deleted_count += 1
                        except:
                            continue
        except:
            pass
        
        # 세션 삭제
        supabase.table("sessions").delete().eq("id", session_id).eq("user_id", st.session_state.user_id).execute()
        
        return True
    except Exception as e:
        import traceback
        st.error(f"세션 삭제 중 오류 발생: {str(e)}")
        st.error(traceback.format_exc())
        return False

def generate_followup_questions(user_question: str, ai_response: str, context_text: str) -> List[str]:
    """향후 더 필요한 질문 3개 생성"""
    try:
        model_name = st.session_state.selected_model
        api_key = os.getenv("OPENAI_API_KEY")
        
        if not api_key:
            return []
        
        if model_name == "gpt-5.1":
            llm = ChatOpenAI(model="gpt-5.1", temperature=1, openai_api_key=api_key)
        elif model_name == "claude-sonnet-4-5":
            claude_key = os.getenv("ANTHROPIC_API_KEY")
            if not claude_key:
                return []
            llm = ChatAnthropic(model="claude-sonnet-4-5", temperature=1, anthropic_api_key=claude_key)
        elif model_name == "gemini-3-pro-preview":
            gemini_key = os.getenv("GOOGLE_API_KEY")
            if not gemini_key:
                return []
            llm = ChatGoogleGenerativeAI(model="gemini-3-pro-preview", temperature=1, google_api_key=gemini_key)
        else:
            llm = ChatOpenAI(model="gpt-5.1", temperature=1, openai_api_key=api_key)
        
        prompt = f"""다음 질문과 답변을 기반으로, 사용자가 더 깊이 있게 알아볼 수 있는 관련 질문 3개를 생성해주세요.

원래 질문: {user_question}

답변 내용:
{ai_response[:1000]}

관련 문서 컨텍스트:
{context_text[:500]}

요구사항:
- 답변 내용과 관련 문서를 바탕으로 더 깊이 있는 질문 생성
- 각 질문은 한 문장으로 작성
- 질문은 구체적이고 실용적이어야 함
- 질문만 출력 (번호나 설명 없이)
- 각 질문은 줄바꿈으로 구분

관련 질문:"""
        
        questions_text = llm.invoke(prompt).content.strip()
        
        questions = []
        for line in questions_text.split('\n'):
            line = line.strip()
            if line:
                for prefix in ['1.', '2.', '3.', '질문 1:', '질문 2:', '질문 3:', '-', '•']:
                    if line.startswith(prefix):
                        line = line[len(prefix):].strip()
                if line and len(line) > 5:
                    questions.append(line)
        
        return questions[:3]
    except Exception as e:
        return []

def save_documents_to_supabase(chunks: List[Any], embeddings: OpenAIEmbeddings, session_id: str):
    """문서를 Supabase에 저장"""
    if not supabase or not st.session_state.user_id:
        return False
    
    try:
        batch_size = 50
        saved_count = 0
        
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i:i + batch_size]
            
            texts = []
            cleaned_chunks = []
            for chunk in batch_chunks:
                clean_text = sanitize_text(chunk.page_content)
                if not clean_text.strip():
                    continue
                meta = (chunk.metadata or {}).copy()
                for k, v in list(meta.items()):
                    if isinstance(v, str):
                        meta[k] = sanitize_text(v)
                chunk.page_content = clean_text
                chunk.metadata = meta
                texts.append(clean_text)
                cleaned_chunks.append(chunk)
            
            if not texts:
                continue
            
            batch_embeddings = embeddings.embed_documents(texts)
            
            documents_to_save = []
            for chunk, embedding in zip(cleaned_chunks, batch_embeddings):
                metadata = chunk.metadata.copy() if chunk.metadata else {}
                metadata["session_id"] = session_id
                
                documents_to_save.append({
                    "content": chunk.page_content,
                    "metadata": metadata,
                    "embedding": embedding,
                    "user_id": st.session_state.user_id
                })
            
            if documents_to_save:
                try:
                    result = supabase.table("documents").insert(documents_to_save).execute()
                    if result.data:
                        saved_count += len(result.data)
                except Exception as e:
                    st.warning(f"문서 저장 중 일부 오류 발생: {str(e)}")
        
        return saved_count > 0
    except Exception as e:
        st.error(f"문서 저장 중 오류 발생: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        return False

# 사이드바 설정
with st.sidebar:
    # API 키 입력 (사이드바 상단)
    st.markdown('<h2 style="color: #1f77b4;">🔑 API 키 입력</h2>', unsafe_allow_html=True)
    
    openai_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-...", key="sb_openai_key")
    anthropic_key = st.text_input("Anthropic API Key", type="password", placeholder="sk-ant-...", key="sb_anthropic_key")
    gemini_key = st.text_input("Google (Gemini) API Key", type="password", placeholder="AIza...", key="sb_gemini_key")
    
    # API 키를 환경 변수에 설정
    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key.strip()
    if anthropic_key:
        os.environ["ANTHROPIC_API_KEY"] = anthropic_key.strip()
    if gemini_key:
        os.environ["GOOGLE_API_KEY"] = gemini_key.strip()
    
    st.markdown("---")
    
    # 로그인/회원가입 섹션
    st.markdown('<h2 style="color: #ffd700;">👤 사용자 인증</h2>', unsafe_allow_html=True)
    
    if st.session_state.user_id:
        st.success(f"✅ 로그인됨: {st.session_state.user_email}")
        if st.button("로그아웃", use_container_width=True):
            sign_out()
            st.rerun()
    else:
        login_tab, signup_tab = st.tabs(["로그인", "회원가입"])
        
        with login_tab:
            login_email = st.text_input("이메일", key="login_email")
            login_password = st.text_input("비밀번호", type="password", key="login_password")
            if st.button("로그인", use_container_width=True):
                if login_email and login_password:
                    response, error = sign_in(login_email, login_password)
                    if response and response.user:
                        st.session_state.user_id = str(response.user.id)
                        st.session_state.user_email = response.user.email
                        st.success("로그인 성공!")
                        st.rerun()
                    else:
                        st.error(f"로그인 실패: {error}")
                else:
                    st.warning("이메일과 비밀번호를 입력하세요.")
        
        with signup_tab:
            signup_email = st.text_input("이메일", key="signup_email")
            signup_password = st.text_input("비밀번호", type="password", key="signup_password")
            if st.button("회원가입", use_container_width=True):
                if signup_email and signup_password:
                    response, error = sign_up(signup_email, signup_password)
                    if response and response.user:
                        st.success("회원가입 성공! 로그인해주세요.")
                        st.info("이메일 확인이 필요할 수 있습니다.")
                    else:
                        st.error(f"회원가입 실패: {error}")
                else:
                    st.warning("이메일과 비밀번호를 입력하세요.")
    
    st.markdown("---")
    
    # LLM 모델 선택
    st.markdown('<h2 style="color: #1f77b4;">🤖 LLM 모델 선택</h2>', unsafe_allow_html=True)
    
    selected_model = st.selectbox(
        "모델 선택",
        options=["gpt-5.1", "claude-sonnet-4-5", "gemini-3-pro-preview"],
        index=["gpt-5.1", "claude-sonnet-4-5", "gemini-3-pro-preview"].index(st.session_state.selected_model) if st.session_state.selected_model in ["gpt-5.1", "claude-sonnet-4-5", "gemini-3-pro-preview"] else 0,
        key="model_selectbox"
    )
    st.session_state.selected_model = selected_model
    
    st.markdown("---")
    
    # Supabase 상태 표시
    with st.expander("🔍 Supabase 상태", expanded=False):
        sb_status = get_supabase_status()
        st.write(f"**URL 설정:** {'✅' if sb_status['has_url'] else '❌'}")
        st.write(f"**키 설정:** {'✅' if sb_status['has_key'] else '❌'}")
        st.write(f"**클라이언트 생성:** {'✅' if sb_status['connected'] else '❌'}")
        st.write(f"**쿼리 테스트:** {'✅' if sb_status['query_ok'] else '❌'}")
        if sb_status.get("error"):
            st.error(f"**오류:** {sb_status['error']}")
    
    # 세션 관리 섹션 (로그인된 경우만)
    if st.session_state.user_id:
        st.markdown('<h2 style="color: #1f77b4;">📁 세션 관리</h2>', unsafe_allow_html=True)
        
        if supabase:
            sessions = get_sessions()
            
            session_options = ["새 세션"]
            session_map = {}
            for s in sessions:
                title = s.get("title", "New Chat")
                session_id = s.get("id")
                
                created_at = s.get("created_at", "")
                if created_at:
                    try:
                        from datetime import datetime, timezone, timedelta
                        if isinstance(created_at, str):
                            dt = datetime.fromisoformat(created_at.replace('Z', '+00:00'))
                        else:
                            dt = created_at
                        kst = timezone(timedelta(hours=9))
                        dt_kst = dt.astimezone(kst)
                        date_str = dt_kst.strftime("%m/%d %H:%M")
                        display_title = f"{title} ({date_str})"
                    except Exception:
                        display_title = title
                else:
                    display_title = title
                
                if display_title in session_map:
                    counter = 1
                    while f"{display_title} #{counter}" in session_map:
                        counter += 1
                    display_title = f"{display_title} #{counter}"
                
                unique_key = display_title
                session_options.append(unique_key)
                session_map[unique_key] = session_id
            
            current_index = 0
            if st.session_state.current_session_id:
                for idx, s in enumerate(sessions):
                    if s["id"] == st.session_state.current_session_id:
                        current_index = idx + 1
                        break
            
            selected_session_display = st.selectbox(
                "세션 선택",
                options=session_options,
                index=current_index,
                key="session_selectbox"
            )
            
            if selected_session_display != "새 세션":
                selected_session_id = session_map.get(selected_session_display)
            else:
                selected_session_id = None
            
            # 세션 선택 시 자동 로드
            if selected_session_id and selected_session_id != st.session_state.current_session_id:
                if st.session_state.current_session_id:
                    save_session(st.session_state.current_session_id)
                with st.spinner(f"세션 '{selected_session_display}' 자동 로드 중..."):
                    if load_session(selected_session_id):
                        st.session_state.current_session_id = selected_session_id
                        st.success(f"✅ 세션 '{selected_session_display}'이(가) 로드되었습니다.")
                        st.rerun()
            
            # 세션 관리 버튼들
            col1, col2 = st.columns(2)
            with col1:
                if st.button("📂 세션 로드", use_container_width=True, disabled=(selected_session_display == "새 세션" or selected_session_id is None)):
                    if selected_session_id:
                        if st.session_state.current_session_id and st.session_state.current_session_id != selected_session_id:
                            save_session(st.session_state.current_session_id)
                        with st.spinner(f"세션 '{selected_session_display}'을 로드하는 중..."):
                            if load_session(selected_session_id):
                                st.session_state.current_session_id = selected_session_id
                                message_count = len(st.session_state.chat_history)
                                if message_count > 0:
                                    st.success(f"✅ 세션 '{selected_session_display}'이 로드되었습니다! (메시지 {message_count}개)")
                                else:
                                    st.info(f"세션 '{selected_session_display}'이 로드되었습니다. (빈 세션)")
                                st.rerun()
                            else:
                                st.error(f"❌ 세션 '{selected_session_display}' 로드에 실패했습니다.")
            
            with col2:
                if st.button("➕ 새 세션", use_container_width=True):
                    if st.session_state.current_session_id:
                        save_session(st.session_state.current_session_id)
                    new_session_id = create_session()
                    if new_session_id:
                        st.session_state.current_session_id = new_session_id
                        st.session_state.chat_history = []
                        st.session_state.conversation_memory = []
                        st.session_state.processed_files = []
                        st.session_state.retriever = None
                        st.success("✅ 새 세션이 생성되었습니다!")
                        st.rerun()
                    else:
                        st.error("❌ 새 세션 생성에 실패했습니다.")
            
            col_save, col_delete = st.columns(2)
            with col_save:
                if st.button("💾 세션 저장", use_container_width=True):
                    if st.session_state.current_session_id:
                        if save_session(st.session_state.current_session_id):
                            st.success("✅ 세션이 저장되었습니다!")
            
            with col_delete:
                if selected_session_display != "새 세션" and sessions:
                    if st.button("🗑️ 세션 삭제", use_container_width=True, type="secondary"):
                        selected_session_id = session_map.get(selected_session_display)
                        if selected_session_id:
                            session_title = selected_session_display
                            with st.spinner("세션을 삭제하는 중..."):
                                if delete_session(selected_session_id):
                                    st.success(f"✅ 세션 '{session_title}'이 완전히 삭제되었습니다!")
                                    if selected_session_id == st.session_state.current_session_id:
                                        new_session_id = create_session()
                                        if new_session_id:
                                            st.session_state.current_session_id = new_session_id
                                            st.session_state.chat_history = []
                                            st.session_state.conversation_memory = []
                                            st.session_state.processed_files = []
                                            st.session_state.retriever = None
                                    st.rerun()
                                else:
                                    st.error("❌ 세션 삭제에 실패했습니다.")
                else:
                    st.button("🗑️ 세션 삭제", use_container_width=True, disabled=True, type="secondary")
            
            if st.button("🔄 화면 초기화", use_container_width=True):
                st.session_state.chat_history = []
                st.session_state.conversation_memory = []
                st.session_state.processed_files = []
                st.session_state.retriever = None
                st.success("✅ 화면이 초기화되었습니다!")
                st.rerun()
            
            if st.button("🗂️ vectordb", use_container_width=True):
                sources = set()
                if supabase and st.session_state.current_session_id:
                    try:
                        doc_res = supabase.table("documents").select("metadata").eq("user_id", st.session_state.user_id).execute()
                        if doc_res.data:
                            for d in doc_res.data:
                                meta = d.get("metadata", {}) or {}
                                if meta.get("session_id") == st.session_state.current_session_id:
                                    src = meta.get("source")
                                    if src:
                                        sources.add(str(src))
                    except Exception as e:
                        st.error(f"벡터 DB 조회 실패: {str(e)}")
                if st.session_state.processed_files:
                    for f in st.session_state.processed_files:
                        sources.add(str(f))
                if sources:
                    st.info("현재 세션에 저장된 파일명:\n" + "\n".join(sorted(sources)))
                else:
                    st.warning("현재 세션에서 확인된 파일명이 없습니다.")
        else:
            st.warning("Supabase가 연결되지 않았습니다.")
    else:
        st.info("로그인 후 세션 관리 기능을 사용할 수 있습니다.")
    
    st.markdown("---")
    
    # PDF 파일 업로드
    st.markdown('<h2 style="color: #1f77b4;">📄 PDF 파일 업로드</h2>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader("PDF 파일을 선택하세요", type="pdf", accept_multiple_files=True)
    
    if uploaded_files:
        if not st.session_state.user_id:
            st.warning("로그인 후 파일을 처리할 수 있습니다.")
        elif not os.getenv("OPENAI_API_KEY"):
            st.warning("OpenAI API 키를 입력하세요.")
        else:
            if st.button("파일 처리하기"):
                with st.spinner("PDF 파일을 처리 중입니다..."):
                    try:
                        temp_dir = tempfile.TemporaryDirectory()
                        
                        all_docs = []
                        new_files = []
                        
                        for uploaded_file in uploaded_files:
                            if uploaded_file.name in st.session_state.processed_files:
                                continue
                            
                            temp_file_path = os.path.join(temp_dir.name, uploaded_file.name)
                            
                            with open(temp_file_path, "wb") as f:
                                f.write(uploaded_file.getbuffer())
                            
                            loader = PyPDFLoader(temp_file_path)
                            documents = loader.load()
                            
                            for doc in documents:
                                doc.metadata["source"] = uploaded_file.name
                            
                            all_docs.extend(documents)
                            new_files.append(uploaded_file.name)
                        
                        if not all_docs:
                            st.success("모든 파일이 이미 처리되었습니다.")
                        else:
                            text_splitter = RecursiveCharacterTextSplitter(
                                chunk_size=500,
                                chunk_overlap=100,
                                length_function=len
                            )
                            chunks = text_splitter.split_documents(all_docs)
                            
                            total_chunks = len(chunks)
                            st.info(f"총 {total_chunks}개의 청크를 처리합니다.")
                            
                            api_key = os.getenv("OPENAI_API_KEY")
                            if not api_key:
                                st.error("OPENAI_API_KEY가 설정되지 않았습니다.")
                            else:
                                embeddings = OpenAIEmbeddings(openai_api_key=api_key)
                                
                                retriever_ready = False
                                retriever_backend = None
                                
                                if supabase and st.session_state.user_id:
                                    save_ok = save_documents_to_supabase(chunks, embeddings, st.session_state.current_session_id)
                                    if save_ok:
                                        st.success(f"✅ {total_chunks}개 청크가 저장되었습니다! (Supabase)")
                                        try:
                                            st.session_state.retriever = SessionRetriever(
                                                supabase,
                                                embeddings,
                                                st.session_state.current_session_id,
                                                st.session_state.user_id,
                                                k=10
                                            )
                                            retriever_ready = True
                                            retriever_backend = "supabase"
                                        except Exception as e:
                                            st.warning(f"Supabase 기반 검색기 초기화 실패: {str(e)}")
                                
                                if not retriever_ready:
                                    try:
                                        vectorstore = FAISS.from_documents(chunks, embeddings)
                                        st.session_state.vectorstore = vectorstore
                                        st.session_state.retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
                                        retriever_ready = True
                                        retriever_backend = "local_faiss"
                                        st.success("✅ 로컬 벡터스토어로 검색이 준비되었습니다.")
                                    except Exception as e:
                                        st.error(f"로컬 벡터스토어 생성 실패: {str(e)}")
                                
                                if retriever_ready:
                                    st.info(f"검색 백엔드: {retriever_backend}")
                                
                                st.session_state.processed_files.extend(new_files)
                                
                                if supabase and st.session_state.user_id:
                                    save_session(st.session_state.current_session_id)
                                    st.success("파일이 처리되었고 세션이 자동 저장되었습니다!")
                    
                    except Exception as e:
                        st.error(f"파일 처리 중 오류가 발생했습니다: {str(e)}")
                        st.error("파일이 손상되었거나 지원되지 않는 형식일 수 있습니다.")
    
    if st.session_state.processed_files:
        st.markdown('<h3 style="color: #ffd700;">처리된 파일 목록</h3>', unsafe_allow_html=True)
        for file in st.session_state.processed_files:
            st.write(f"- {file}")
    
    if st.session_state.processed_files:
        st.subheader("📊 시스템 상태")
        st.info(f"처리된 파일 수: {len(st.session_state.processed_files)}")
        st.info(f"대화 기록 수: {len(st.session_state.chat_history)}")

# 앱 시작 시 세션 자동 로드
if supabase and st.session_state.user_id and not st.session_state.sessions_loaded:
    sessions = get_sessions()
    if sessions:
        latest_session_id = sessions[0]["id"]
        if load_session(latest_session_id):
            st.session_state.current_session_id = latest_session_id
            st.session_state.sessions_loaded = True

# 대화 내용 표시
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# 사용자 입력 영역
if prompt := st.chat_input("질문을 입력하세요"):
    if not st.session_state.user_id:
        st.warning("로그인 후 질문할 수 있습니다.")
        st.stop()
    
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.write(prompt)
    
    if st.session_state.retriever is None:
        with st.chat_message("assistant"):
            st.write("먼저 PDF 파일을 업로드하고 처리해주세요.")
        st.session_state.chat_history.append({"role": "assistant", "content": "먼저 PDF 파일을 업로드하고 처리해주세요."})
    else:
        try:
            retrieved_docs = st.session_state.retriever.invoke(prompt)
            
            if not retrieved_docs:
                response = f"죄송합니다. '{prompt}'에 대한 관련 문서를 찾을 수 없습니다."
                with st.chat_message("assistant"):
                    st.write(response)
                st.session_state.chat_history.append({"role": "assistant", "content": response})
            else:
                top_docs = retrieved_docs[:3]
                
                context_text = ""
                max_context_length = 8000
                current_length = 0
                
                for i, doc in enumerate(top_docs):
                    doc_text = f"[문서 {i+1}]\n{doc.page_content}\n\n"
                    if current_length + len(doc_text) > max_context_length:
                        st.warning(f"토큰 제한으로 인해 문서 {i+1}개만 사용합니다.")
                        break
                    context_text += doc_text
                    current_length += len(doc_text)
                
                conversation_context = ""
                if st.session_state.conversation_memory:
                    conversation_context = "\n\n=== 이전 대화 맥락 ===\n"
                    recent_conversations = st.session_state.conversation_memory[-50:]
                    for conv in recent_conversations:
                        conversation_context += f"{conv}\n"
                    conversation_context += "=== 대화 맥락 끝 ===\n"
                
                system_prompt = f"""
질문: {prompt}

관련 문서:
{context_text}{conversation_context}

위 문서 내용과 이전 대화 맥락을 모두 고려하여 질문에 답변해주세요.
이전 대화에서 언급된 내용이 있다면 그것을 참조하여 더 정확하고 맥락적인 답변을 제공하세요.

답변 형식:
- 답변은 반드시 헤딩(# ## ###)을 사용하여 구조화하세요
- 주요 주제는 # (H1)로, 세부 내용은 ## (H2)로, 구체적 설명은 ### (H3)로 구분하세요
- 답변이 길거나 복잡한 경우 여러 헤딩을 사용하여 가독성을 높이세요
- 답변은 서술형으로 작성하되 존대말을 사용하세요
- 개조식이나 불완전한 문장을 사용하지 말고, 완전한 문장으로 서술하세요

주의사항:
- 답변 중간에 (문서1), (문서2) 같은 참조 표시를 하지 마세요
- "참조 문서:", "제공된 문서", "문서 1, 문서 2" 같은 문구를 사용하지 마세요
- 답변은 순수한 내용만 포함하고, 참조 관련 문구는 전혀 포함하지 마세요
- 답변 끝에 참조 정보나 출처 관련 문구를 추가하지 마세요
"""
                
                model_name = st.session_state.selected_model
                api_key = os.getenv("OPENAI_API_KEY")
                
                if model_name == "gpt-5.1":
                    llm = ChatOpenAI(model="gpt-5.1", temperature=1, openai_api_key=api_key, streaming=True)
                elif model_name == "claude-sonnet-4-5":
                    claude_key = os.getenv("ANTHROPIC_API_KEY")
                    if not claude_key:
                        st.error("ANTHROPIC_API_KEY가 설정되지 않았습니다.")
                        st.stop()
                    llm = ChatAnthropic(model="claude-sonnet-4-5", temperature=1, anthropic_api_key=claude_key, streaming=True)
                elif model_name == "gemini-3-pro-preview":
                    gemini_key = os.getenv("GOOGLE_API_KEY")
                    if not gemini_key:
                        st.error("GOOGLE_API_KEY가 설정되지 않았습니다.")
                        st.stop()
                    llm = ChatGoogleGenerativeAI(model="gemini-3-pro-preview", temperature=1, google_api_key=gemini_key, streaming=True)
                else:
                    llm = ChatOpenAI(model="gpt-5.1", temperature=1, openai_api_key=api_key, streaming=True)
                
                with st.chat_message("assistant"):
                    response_placeholder = st.empty()
                    full_response = ""
                    
                    for chunk in llm.stream(system_prompt):
                        if hasattr(chunk, 'content'):
                            content = chunk.content
                        else:
                            content = str(chunk)
                        
                        if content:
                            full_response += content
                            response_placeholder.write(full_response + "▌")
                    
                    followup_questions = []
                    if retrieved_docs:
                        followup_questions = generate_followup_questions(prompt, full_response, context_text)
                    
                    if followup_questions:
                        full_response += "\n\n---\n\n"
                        full_response += "### 💡 더 알아보기\n\n"
                        full_response += "다음 질문들도 도움이 될 수 있습니다:\n\n"
                        for i, question in enumerate(followup_questions, 1):
                            full_response += f"{i}. {question}\n"
                    
                    response_placeholder.write(full_response)
                
                response = full_response
                
                st.session_state.chat_history.append({"role": "assistant", "content": response})
                
                st.session_state.conversation_memory.append(f"사용자: {prompt}")
                st.session_state.conversation_memory.append(f"AI: {response}")
                if len(st.session_state.conversation_memory) > 100:
                    st.session_state.conversation_memory = st.session_state.conversation_memory[-100:]
                
                if supabase and st.session_state.user_id:
                    save_session(st.session_state.current_session_id)

        except Exception as e:
            with st.chat_message("assistant"):
                st.write(f"오류가 발생했습니다: {str(e)}")
            st.session_state.chat_history.append({"role": "assistant", "content": f"오류가 발생했습니다: {str(e)}"})

