"""EGL rendering for the headless Habitat bridge."""
from .base import EnvVars, RenderPlatform, SimulatorRenderAdapter, WorkerBinding
from .egl import EGLPlatform

def get_render_platform(name):
    if name != "egl":
        raise ValueError(f"Expected EGL render platform, got {name}")
    return EGLPlatform()
