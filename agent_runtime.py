"""
agent_runtime.py

Runtime integration layer for WW-P Security AI Agent.

Connects:
- SecureRAGApplication
- AuthenticationManager
- OllamaClient
- AgentCore
- Secure RAG adapter and context builder
- Tool Registry and execution bridge

Compatible with Python 3.10+.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

from skills import (
    SkillManager,
    SkillLoader,
    SkillRegistry,
)

from tools.windows import ReadWindowsEventLogsTool

from skills import SkillSelector

from app import create_development_application

from agent.core import AgentCore
from agent.context import ContextManager

from agent.rag.adapter import RAGAdapter
from agent.rag.context_builder import RAGContextBuilder

from llm.tool_adapter import ToolDefinitionAdapter
from llm.tool_bridge import ToolExecutionBridge
from llm.tool_result_handler import ToolResultHandler

from tools.registry import ToolRegistry
from tools.executor import ToolExecutor


logger = logging.getLogger("secure_rag.agent_runtime")


class AgentRuntime:
    """
    Application runtime used by the Streamlit interface.

    Authentication is delegated to SecureRAGApplication.
    Session tokens are retained internally and validated before
    every agent execution.
    """

    def __init__(
        self,
        application: Any,
        agent: AgentCore,
        model_name: str,
        tool_registry: ToolRegistry,
    ) -> None:
        self.application = application
        self.agent = agent
        self.model_name = model_name
        self.tool_registry = tool_registry

        self._session_tokens: dict[str, str] = {}
        self._session_lock = threading.RLock()

    # ---------------------------------------------------------
    # AUTHENTICATION
    # ---------------------------------------------------------

    def authenticate(self, username: str, password: str) -> Any:
        """
        Authenticate a user through the existing application.

        Returns:
            UserContext

        The session token is retained internally for subsequent
        session validation.
        """

        if not isinstance(username, str) or not username.strip():
            raise ValueError("Username cannot be empty.")

        if not isinstance(password, str) or not password:
            raise ValueError("Password cannot be empty.")

        user, session_token = self.application.login(
            username=username.strip(),
            password=password,
        )

        session_id = getattr(user, "session_id", None)

        if not session_id:
            raise RuntimeError(
                "Authentication succeeded but no session ID was returned."
            )

        if not session_token:
            raise RuntimeError(
                "Authentication succeeded but no session token was returned."
            )

        with self._session_lock:
            self._session_tokens[session_id] = session_token

        logger.info(
            "User authenticated: user_id=%s",
            getattr(user, "user_id", "unknown"),
        )

        return user

    def _validate_user_session(self, user: Any) -> Any:
        """
        Validate the original application session.

        No synthetic UserContext objects are created.
        """

        if user is None:
            raise PermissionError("Authentication is required.")

        session_id = getattr(user, "session_id", None)

        if not session_id:
            raise PermissionError("User session ID is missing.")

        with self._session_lock:
            session_token = self._session_tokens.get(session_id)

        if not session_token:
            raise PermissionError(
                "Session token is missing. Please log in again."
            )

        return self.application.validate_session(
            session_id=session_id,
            token=session_token,
        )

    def logout(self, user: Any) -> None:
        """Revoke the application session and remove its local token."""

        if user is None:
            return

        session_id = getattr(user, "session_id", None)

        if not session_id:
            return

        with self._session_lock:
            token = self._session_tokens.pop(session_id, None)

        if token:
            try:
                self.application.auth_manager.revoke_session(session_id)
            except Exception:
                logger.exception("Could not revoke user session.")

    # ---------------------------------------------------------
    # AGENT EXECUTION
    # ---------------------------------------------------------

    def run(
        self,
        *,
        user: Any,
        prompt: str,
        conversation_id: str | None = None,
    ) -> Any:
        """
        Execute one agent interaction.

        The authenticated UserContext is validated before
        AgentCore receives it.
        """

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        validated_user = self._validate_user_session(user)

        logger.info(
            "Agent execution started: user_id=%s conversation_id=%s",
            getattr(validated_user, "user_id", "unknown"),
            conversation_id,
        )

        return self.agent.run(
            user=validated_user,
            prompt=prompt.strip(),
            conversation_id=conversation_id,
        )

    # ---------------------------------------------------------
    # STATUS
    # ---------------------------------------------------------

    def get_status(self, state: Any) -> dict[str, Any]:
        """Return AgentCore execution metadata."""

        return self.agent.get_status(state)

    # ---------------------------------------------------------
    # HEALTH CHECK
    # ---------------------------------------------------------

    def health_check(self) -> dict[str, Any]:
        """
        Check the availability of the runtime components.

        Health information is diagnostic only. It does not
        replace authentication or authorization.
        """

        result: dict[str, Any] = {
            "available": True,
            "model": self.model_name,
            "ollama": False,
            "retrieval": False,
            "agent": True,
            "tool_registry": {
                "available": True,
                "tools_count": 0,
            },
        }

        # Ollama
        try:
            client = self.application.llm.client
            ollama_status = client.health_check()

            if isinstance(ollama_status, dict):
                result["ollama"] = bool(
                    ollama_status.get(
                        "available",
                        ollama_status.get("status") == "ok",
                    )
                )
                result["ollama_details"] = ollama_status
            else:
                result["ollama"] = bool(ollama_status)

        except Exception as exc:
            logger.warning("Ollama health check failed: %s", exc)
            result["ollama_error"] = str(exc)

        # Secure RAG
        try:
            result["retrieval"] = (
                self.application.retriever is not None
            )
        except Exception as exc:
            logger.warning("RAG health check failed: %s", exc)
            result["retrieval_error"] = str(exc)

        # Tool Registry
        # Tool Registry
        try:
            result["tool_registry"]["tools_count"] = (
            self.tool_registry.count
            )

            result["tool_registry"]["registered_tools"] = (
            self.tool_registry.list_names()
            )

        except Exception as exc:
            logger.warning(
                "Tool registry health check failed: %s",
                exc,
            )

        result["available"] = bool(
            result["ollama"]
            and result["retrieval"]
            and result["agent"]
        )

        return result


# =============================================================
# RUNTIME FACTORY
# =============================================================

def build_runtime() -> AgentRuntime:
    """
    Build the complete WW-P Security AI Agent runtime.

    Uses the existing development application bootstrap,
    rather than duplicating Secure RAG initialization.
    """

    logger.info("Initializing WW-P Security AI Agent runtime.")

    # ---------------------------------------------------------
    # 1. Initialize existing application
    # ---------------------------------------------------------

    application = create_development_application()

    if application is None:
        raise RuntimeError(
            "Could not initialize SecureRAGApplication."
        )

    # ---------------------------------------------------------
    # 2. Verify Ollama client
    # ---------------------------------------------------------

    llm_generator = getattr(application, "llm", None)

    if llm_generator is None:
        raise RuntimeError(
            "LLM is not configured in SecureRAGApplication."
        )

    ollama_client = getattr(llm_generator, "client", None)

    if ollama_client is None or not callable(
        getattr(ollama_client, "chat", None)
    ):
        raise RuntimeError(
            "Configured Ollama client does not expose chat()."
        )

    model_name = os.getenv(
        "OLLAMA_MODEL",
        getattr(ollama_client, "model", "unknown"),
    )

    # ---------------------------------------------------------
    # 3. Verify Secure RAG
    # ---------------------------------------------------------

    retriever = getattr(application, "retriever", None)

    if retriever is None:
        raise RuntimeError(
            "Secure Retriever is not initialized. "
            "Check configure_secure_retrieval()."
        )

    # ---------------------------------------------------------
    # 4. Initialize Tool Registry
    # ---------------------------------------------------------

    tool_registry = ToolRegistry()

    # Register Windows Event Logs tool.
    tool_registry.register(
        ReadWindowsEventLogsTool()
    )

    logger.info(
        "Registered tools: %s",
        tool_registry.list_names(),
    )

    # Tool definitions
    tool_adapter = ToolDefinitionAdapter(tool_registry)

    # Tool executor automatically initializes RBAC policies
    # based on each registered tool's required_roles.
    tool_executor = ToolExecutor(tool_registry)

    logger.info(
        "Tool permission policies: %s",
        tool_executor.permission_manager.list_policies(),
    )

    tool_bridge = ToolExecutionBridge(tool_executor)

    result_handler = ToolResultHandler()

    tool_bridge = ToolExecutionBridge(tool_executor)

    result_handler = ToolResultHandler()

    # ---------------------------------------------------------
    # 5. Initialize RAG integration
    # ---------------------------------------------------------

    rag_adapter = RAGAdapter(
        retriever=retriever,
        query_processor=application._apply_prompt_guard,
    )

    rag_context_builder = RAGContextBuilder()

    # ---------------------------------------------------------
    # 6. Initialize conversation context manager
    # ---------------------------------------------------------

    context_manager = ContextManager()
    
    # ---------------------------------------------------------
    # Initialize Agent Skills
    # ---------------------------------------------------------

    skill_manager = SkillManager()

    skill_loader = SkillLoader(
        manager=skill_manager,
    )

    skill_registry = SkillRegistry(
        loader=skill_loader,
    )

    registered_skills = skill_registry.load_all()
    
    # ---------------------------------------------------------
    # Initialize automatic Skill selection
    # ---------------------------------------------------------

    skill_selector = SkillSelector(
        registry=skill_registry,
        min_score=0.20,
        min_margin=0.08,
    )

    auto_select_skills = (
        os.getenv(
            "AGENT_AUTO_SELECT_SKILLS",
            "false",
        ).strip().lower() in {"1", "true", "yes", "on"}
    )

    logger.info(
        "Automatic Skill selection: %s",
        auto_select_skills,
    )

    logger.info(
        "Agent Skills initialized. Registered=%d, Skills=%s",
        skill_registry.count(),
        skill_registry.list_skills(),
    )

    # ---------------------------------------------------------
    # 7. Initialize AgentCore
    # ---------------------------------------------------------

    max_iterations = int(
        os.getenv("AGENT_MAX_ITERATIONS", "5")
    )

    agent = AgentCore(
        ollama_client=ollama_client,
        tool_adapter=tool_adapter,
        tool_bridge=tool_bridge,
        result_handler=result_handler,
        max_iterations=max_iterations,
        context_manager=context_manager,
        rag_adapter=rag_adapter,
        rag_context_builder=rag_context_builder,
        skill_registry=skill_registry,
        skill_selector=skill_selector,
        auto_select_skills=auto_select_skills,
    )

    logger.info(
        "WW-P Security AI Agent runtime initialized. "
        "Model=%s, max_iterations=%s",
        model_name,
        max_iterations,
    )

    return AgentRuntime(
        application=application,
        agent=agent,
        model_name=model_name,
        tool_registry=tool_registry,
    )