# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""EGL render platform — GPU-accelerated headless rendering via EGL (no X11 needed)."""

from __future__ import annotations

from pathlib import Path

from .base import EnvVars, RenderPlatform


class EGLPlatform(RenderPlatform):
    """GPU-accelerated headless rendering via EGL (no X11 needed)."""

    @property
    def name(self) -> str:
        return "egl"

    def wrap_command(self, cmd: list[str], screen_config: str) -> list[str]:
        return cmd

    def get_env_vars(self) -> EnvVars:
        return EnvVars(replace={"PYOPENGL_PLATFORM": "egl"})

    def get_system_deps(self) -> list[str]:
        return ["egl"]
