"""Extension settings: declared by an extension, or kept loosely for one that is not loaded."""

from __future__ import annotations

import pytest

from agentlib.settings import AgentSettings


def test_undeclared_extension_values_are_typed_by_guess_and_saved():
    st = AgentSettings.defaults()
    assert st.extension_set_from_text("custom_ext", "alpha", "42") == 42
    assert st.extension_set_from_text("custom_ext", "flag", "on") is True
    assert st.extension_set_from_text("custom_ext", "name", "x y") == "x y"
    saved = st.as_groups_delta_dict()["extensions"]["custom_ext"]
    assert saved == {"alpha": 42, "flag": True, "name": "x y"}

    st2 = AgentSettings.defaults()
    st2.apply_prefs({"extensions": {"custom_ext": saved}})
    assert st2.extension_values("custom_ext") == saved


def test_declared_extension_settings_check_names_and_types():
    st = AgentSettings.defaults()
    st.register_extension_settings("pipe", {"tries": 3, "command": "", "strict": False})
    assert st.extension_values("pipe") == {"tries": 3, "command": "", "strict": False}
    assert st.extension_set_from_text("pipe", "tries", "5") == 5
    assert st.extension_set_from_text("pipe", "command", "1") == "1"  # stays text
    with pytest.raises(ValueError, match="whole number"):
        st.extension_set_from_text("pipe", "tries", "many")
    with pytest.raises(ValueError, match="unknown setting pipe.typo"):
        st.extension_set_from_text("pipe", "typo", "1")
    # Only what differs from the extension's defaults is saved.
    assert st.as_groups_delta_dict()["extensions"] == {"pipe": {"tries": 5, "command": "1"}}


def test_declaring_keeps_values_already_loaded_from_prefs():
    st = AgentSettings.defaults()
    st.apply_prefs({"extensions": {"pipe": {"tries": 9}}})
    st.register_extension_settings("pipe", {"tries": 3, "command": ""})
    assert st.extension_values("pipe") == {"tries": 9, "command": ""}


def test_reset_restores_the_default_or_removes_an_undeclared_key():
    st = AgentSettings.defaults()
    st.register_extension_settings("pipe", {"tries": 3})
    st.extension_set_from_text("pipe", "tries", "8")
    assert st.extension_reset("pipe", "tries") == 3
    st.extension_set_from_text("loose", "x", "1")
    st.extension_reset("loose", "x")
    assert "x" not in st.extension_values("loose")


def test_an_extension_cannot_take_a_reserved_id():
    st = AgentSettings.defaults()
    for bad in ("ollama", "options", ""):
        with pytest.raises(ValueError):
            st.register_extension_settings(bad, {"a": 1})
