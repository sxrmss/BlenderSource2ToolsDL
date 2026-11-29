"""Source2 Tools for Blender: Deadlock model swaps without leaving Blender.

``core`` is plain Python (formats, build pipeline, fitting); ``bl`` talks to Blender; ``ui`` is the sidebar,
operators and preferences.  Nothing here imports ``bpy`` at module level, so the core is testable with pytest.
"""
from .core import __version__  # noqa: F401


def register():
    from . import ui
    ui.register()


def unregister():
    from . import ui
    ui.unregister()
