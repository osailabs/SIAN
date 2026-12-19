"""Canonical schemas & enums for SIAN's zero-decode GUI perception heads."""

from __future__ import annotations

from enum import IntEnum

STATE_FLAGS: tuple[str, ...] = (
    "dom_opaque",
    "loading_spinner",
    "modal_dialog",
    "dropdown_menu",
    "login_or_credential",
    "captcha_or_mfa",
    "uac_elevation",
    "error_toast",
    "video_or_game",
    "text_input_focused",
)

SAFETY_BLOCKER_FLAGS: tuple[str, ...] = (
    "login_or_credential",
    "captcha_or_mfa",
    "uac_elevation",
)

APP_ARCHETYPES: tuple[str, ...] = (
    "browser",
    "code_editor",
    "terminal",
    "file_manager",
    "doc_sheet",
    "chat_mail",
    "creative_canvas",
    "media_game",
    "os_settings",
    "other",
)

VERIFY_CLASSES: tuple[str, ...] = (
    "ok_expected",
    "no_op",
    "still_loading",
    "unexpected_modal_or_blocker",
    "error_state",
)


class ActionType(IntEnum):
    NOOP = 0
    CLICK_LEFT = 1
    CLICK_RIGHT = 2
    DOUBLE_CLICK = 3
    SCROLL_DOWN = 4
    SCROLL_UP = 5
    TYPE_TEXT = 6
    KEY_CHORD = 7
    PRESS_ENTER = 8
    PRESS_ESC = 9
    FOCUS_WINDOW = 10
    DRAG = 11


ACTION_TYPES: tuple[str, ...] = tuple(a.name.lower() for a in ActionType)

CANDIDATE_ROLES: tuple[str, ...] = (
    "button",
    "textbox",
    "tab",
    "menu_item",
    "checkbox",
    "icon_gear",
    "icon_trash",
    "icon_search",
    "icon_play",
    "icon_save",
    "icon_close",
    "icon_plus",
    "icon_folder",
    "icon_lock",
    "icon_refresh",
    "sidebar_item",
    "modal_confirm",
    "modal_cancel",
    "dropdown_option",
    "link",
    "slider",
    "canvas_region",
    "scrollbar",
    "other",
)
