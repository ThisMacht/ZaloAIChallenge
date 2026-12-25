"""DataMate Dual-Path (SQL + Pandas) + Adversarial Auditor Agent (`datamate.agent`)."""

from datamate.agent.executor import (
    ExecutionOutcome,
    PersistentSandboxPool,
    answers_equivalent,
    extract_python_code,
)
from datamate.agent.orchestrator import (
    BatchChatBackend,
    DualPathOrchestrator,
    QuestionTrace,
)
from datamate.agent.prompts import (
    build_auditor_prompt,
    build_question_prompt,
    build_repair_prompt,
    build_shared_prefix_content,
)
from datamate.agent.vllm_backend import (
    DualModelVLLMBackend,
    VLLMChatBackend,
    VLLMConfig,
)

__all__ = [
    "BatchChatBackend",
    "DualModelVLLMBackend",
    "DualPathOrchestrator",
    "ExecutionOutcome",
    "PersistentSandboxPool",
    "QuestionTrace",
    "VLLMChatBackend",
    "VLLMConfig",
    "answers_equivalent",
    "build_auditor_prompt",
    "build_question_prompt",
    "build_repair_prompt",
    "build_shared_prefix_content",
    "extract_python_code",
]
