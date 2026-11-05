"""JARVIS instruction generation: user text request -> structured TaskInstructions."""
from .backends import BackendError, OpenAICompatBackend, ScriptedBackend
from .generator import GenerationError, generate_instructions
from .models import SCHEMA_VERSION, InstructionFormatError, Material, Step, TaskInstructions

__all__ = [
    "SCHEMA_VERSION", "TaskInstructions", "Step", "Material", "InstructionFormatError",
    "generate_instructions", "GenerationError",
    "OpenAICompatBackend", "ScriptedBackend", "BackendError",
]
