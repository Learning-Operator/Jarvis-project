"""JARVIS instruction generation: user text request -> structured TaskInstructions."""
from .backends import (BackendError, OllamaBackend, OpenAICompatBackend, ScriptedBackend,
                       make_backend)
from .context import PlanningContext
from .generator import GenerationError, generate_instructions
from .models import SCHEMA_VERSION, InstructionFormatError, Material, Step, TaskInstructions

__all__ = [
    "SCHEMA_VERSION", "TaskInstructions", "Step", "Material", "InstructionFormatError",
    "generate_instructions", "GenerationError", "PlanningContext",
    "OllamaBackend", "OpenAICompatBackend", "ScriptedBackend", "BackendError", "make_backend",
]
