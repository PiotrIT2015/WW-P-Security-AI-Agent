"""
WW-P Security AI Agent — Streamlit user interface.

Run from the repository root:
    streamlit run ui/streamlit_app.py

The UI deliberately delegates project-specific dependency wiring to a runtime
factory. By default it expects:
    agent_runtime.py  ->  build_runtime()

Set WWP_AGENT_RUNTIME="package.module:function" to use another factory.
The returned runtime must implement the contract documented in ui/README.md.
"""

from __future__ import annotations

import importlib
import logging
import os
from typing import Any
from uuid import uuid4

import streamlit as st

import sys
from pathlib import Path

# Ensure project root is available for runtime imports.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

LOGGER = logging.getLogger("wwp.ui")
logging.basicConfig(level=logging.INFO)

st.set_page_config(
    page_title="WW-P Security AI Agent",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #0b1220; color: #e5edf7; }
    [data-testid="stSidebar"] { background: #111c2e; }
    .wwp-hero {
        padding: 1.25rem 1.5rem; border: 1px solid #263850;
        border-radius: 16px; background: linear-gradient(120deg,#13243b,#102c35);
        margin-bottom: 1.2rem;
    }
    .wwp-kicker { color: #61d6c5; text-transform: uppercase;
        letter-spacing: .12em; font-size: .75rem; font-weight: 700; }
    .wwp-subtitle { color: #a9bad0; margin-top: -.25rem; }
    div[data-testid="stChatMessage"] {
        border: 1px solid #263850; border-radius: 14px;
        background: rgba(18, 31, 49, .72); padding: .5rem .75rem;
    }
    .wwp-note { color: #9fb0c5; font-size: .82rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _load_factory():
    target = os.getenv("WWP_AGENT_RUNTIME", "agent_runtime:build_runtime")
    if ":" not in target:
        raise RuntimeError(
            "WWP_AGENT_RUNTIME musi mieć format 'moduł:funkcja', "
            "np. agent_runtime:build_runtime."
        )
    module_name, function_name = target.split(":", 1)
    module = importlib.import_module(module_name)
    factory = getattr(module, function_name)
    if not callable(factory):
        raise TypeError(f"{target} nie jest funkcją.")
    return factory


@st.cache_resource(show_spinner="Inicjalizacja WW-P Security AI Agent...")
def _get_runtime():
    return _load_factory()()


def _get_attr(obj: Any, name: str, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _state_to_text(state: Any) -> str:
    """Extract final answer from AgentState without assuming one exact layout."""
    answer = _get_attr(state, "final_response")
    if isinstance(answer, str) and answer.strip():
        return answer.strip()

    messages = _get_attr(state, "messages", [])
    if isinstance(messages, list):
        for message in reversed(messages):
            role = _get_attr(message, "role")
            content = _get_attr(message, "content")
            if role == "assistant" and isinstance(content, str) and content.strip():
                return content.strip()

    status = _get_attr(state, "status")
    if isinstance(status, dict):
        answer = status.get("final_response")
        if isinstance(answer, str) and answer.strip():
            return answer.strip()

    return "Agent zakończył przetwarzanie, ale nie zwrócił tekstowej odpowiedzi."


def _status_snapshot(runtime) -> dict:
    try:
        result = runtime.health_check()
        return result if isinstance(result, dict) else {"available": bool(result)}
    except Exception as exc:
        LOGGER.warning("Runtime health check failed: %s", type(exc).__name__)
        return {"available": False, "reason": "Nie udało się sprawdzić stanu runtime."}


def _login(runtime, username: str, password: str):
    # Contract: authenticate returns either UserContext or (UserContext, token).
    result = runtime.authenticate(username, password)
    if isinstance(result, tuple):
        return result[0]
    return result


def _init_state():
    defaults = {
        "authenticated_user": None,
        "conversation_id": str(uuid4()),
        "chat_history": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_state()

with st.sidebar:
    st.markdown("## 🛡️ WW-P Security AI Agent")
    st.caption("Security First · Local AI · Controlled Autonomy")
    st.divider()

    st.markdown("### Połączenie")
    try:
        runtime = _get_runtime()
        health = _status_snapshot(runtime)
        available = bool(health.get("available", health.get("ok", False)))
        if available:
            st.success("Runtime dostępny")
        else:
            st.warning("Runtime uruchomiony, ale usługi wymagają sprawdzenia")
        st.caption(f"Model: {getattr(runtime, 'model_name', 'wg konfiguracji runtime')}")
        if health:
            with st.expander("Szczegóły diagnostyczne"):
                st.json(health)
    except Exception as exc:
        runtime = None
        st.error("Nie można zainicjalizować agenta.")
        st.caption("Sprawdź konfigurację runtime opisaną w ui/README.md.")
        LOGGER.exception("Runtime initialization failed: %s", type(exc).__name__)

    st.divider()
    st.markdown("### Użytkownik")
    user = st.session_state.authenticated_user

    if user is None:
        with st.form("login_form", clear_on_submit=False):
            username = st.text_input("Login")
            password = st.text_input("Hasło", type="password")
            submitted = st.form_submit_button("Zaloguj", use_container_width=True)

        if submitted:
            if runtime is None:
                st.error("Agent nie jest gotowy. Nie można się zalogować.")
            elif not username.strip() or not password:
                st.warning("Podaj login i hasło.")
            else:
                try:
                    authenticated_user = _login(runtime, username.strip(), password)
                    if not getattr(authenticated_user, "user_id", None):
                        raise ValueError("Authentication returned no valid user_id.")
                    st.session_state.authenticated_user = authenticated_user
                    st.session_state.chat_history = []
                    st.session_state.conversation_id = str(uuid4())
                    st.rerun()
                except Exception:
                    LOGGER.exception("Authentication failed.")
                    st.error("Logowanie nie powiodło się. Sprawdź dane lub konfigurację uwierzytelniania.")
    else:
        st.success(f"Zalogowano: {getattr(user, 'user_id', 'użytkownik')}")
        roles = getattr(user, "roles", None)
        groups = getattr(user, "groups", None)
        if roles:
            st.caption("Role: " + ", ".join(sorted(map(str, roles))))
        if groups:
            st.caption("Grupy: " + ", ".join(sorted(map(str, groups))))
        if st.button("Wyloguj", use_container_width=True):
            st.session_state.authenticated_user = None
            st.session_state.chat_history = []
            st.session_state.conversation_id = str(uuid4())
            st.rerun()

    st.divider()
    st.markdown("### Rozmowa")
    if st.button("＋ Nowa rozmowa", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.conversation_id = str(uuid4())
        st.rerun()
    st.caption("Historia rozmowy jest przechowywana w bieżącej sesji przeglądarki.")


st.markdown(
    """
    <div class="wwp-hero">
      <div class="wwp-kicker">Local-first AI security assistant</div>
      <h1>WW-P Security AI Agent</h1>
      <div class="wwp-subtitle">
        Asystent do analizy wiedzy technicznej i cyberbezpieczeństwa,
        oparty na lokalnym LLM, Secure RAG i kontrolowanym wykonywaniu narzędzi.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

col_a, col_b, col_c = st.columns(3)
with col_a:
    st.metric("Silnik AI", "Ollama", help="Model wskazany w konfiguracji runtime.")
with col_b:
    st.metric("Baza wiedzy", "Secure RAG", help="Wyszukiwanie z kontrolą RBAC/ACL.")
with col_c:
    st.metric("Narzędzia", "Tool Registry", help="Wywołania narzędzi podlegają uprawnieniom.")

st.markdown("#### Rozmowa z agentem")
st.markdown(
    '<div class="wwp-note">Nie wklejaj haseł, tokenów, kluczy API ani poufnych danych. '
    'Agent powinien otrzymywać wyłącznie uprawnienia niezbędne do zadania.</div>',
    unsafe_allow_html=True,
)

for item in st.session_state.chat_history:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])
        if item.get("metadata") and item["role"] == "assistant":
            with st.expander("Szczegóły wykonania"):
                st.json(item["metadata"])

logged_in = st.session_state.authenticated_user is not None
if not logged_in:
    st.info("Zaloguj się w panelu po lewej stronie, aby rozpocząć rozmowę.")
elif runtime is None:
    st.error("Runtime agenta nie jest dostępny. Sprawdź konfigurację.")
else:
    prompt = st.chat_input("Zadaj pytanie dotyczące systemów IT lub cyberbezpieczeństwa...")
    if prompt:
        prompt = prompt.strip()
        if not prompt:
            st.warning("Wpisz treść pytania.")
        elif len(prompt) > 10_000:
            st.warning("Pytanie jest zbyt długie (limit 10 000 znaków).")
        else:
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Agent analizuje pytanie..."):
                    try:
                        state = runtime.run(
                            user=st.session_state.authenticated_user,
                            prompt=prompt,
                            conversation_id=st.session_state.conversation_id,
                        )
                        answer = _state_to_text(state)
                        metadata = {}
                        if hasattr(runtime, "get_status"):
                            try:
                                metadata = runtime.get_status(state) or {}
                            except Exception:
                                LOGGER.exception("Could not read agent execution status.")
                        st.markdown(answer)
                        if metadata:
                            with st.expander("Szczegóły wykonania"):
                                st.json(metadata)
                        st.session_state.chat_history.append(
                            {"role": "assistant", "content": answer, "metadata": metadata}
                        )
                    except Exception:
                        LOGGER.exception("Agent request failed.")
                        safe_message = (
                            "Wystąpił błąd podczas przetwarzania zapytania. "
                            "Sprawdź logi aplikacji i stan Ollama."
                        )
                        st.error(safe_message)
                        st.session_state.chat_history.append(
                            {"role": "assistant", "content": safe_message}
                        )
