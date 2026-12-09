from pathlib import Path

import streamlit.components.v1 as components


_SESSION_STORAGE = components.declare_component(
    "music_genre_browser_session",
    path=str(Path(__file__).with_name("browser_session_component")),
)


def browser_session_storage(action, token=None):
    if action not in {"read", "set", "remove"}:
        raise ValueError(f"Unknown browser session action: {action}")
    return _SESSION_STORAGE(
        action=action,
        token=token,
        key="music_genre_auth_session",
        default=None,
        height=0,
    )
