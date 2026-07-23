"""Learned BA-HAM memory controller (RL) with utility-heuristic fallback.

BA-HAM's research contribution remains the five-tier store. The default
``Architecture.BAHAM`` policy is a discrete RL controller over
route / k / maintenance actions. When no checkpoint is available, the action
is invalid, or retrieval returns empty, the controller falls back to the
hand-designed utility packer in ``MemoryStore.retrieve_baham``.
"""

from __future__ import annotations

from .controller import BahamRlController, default_checkpoint_path

__all__ = ["BahamRlController", "default_checkpoint_path"]
