"""The TUI matches the terminal's colour scheme by asking the terminal for its colours."""

from agentlib import terminal_colors as tc

_REPLIES = (
    "\x1b]10;rgb:8383/9494/9696\x1b\\"  # foreground (Solarized Dark)
    "\x1b]11;rgb:0000/2b2b/3636\x07"  # background, BEL-terminated
    + "".join(f"\x1b]4;{i};rgb:{i:x}0/00/ff\x1b\\" for i in range(16))
    + "\x1b[?62;4c"
)


def test_parses_foreground_background_and_palette():
    colors = tc.parse_color_replies(_REPLIES)
    assert colors["fg"] == "#839496"
    assert colors["bg"] == "#002b36"
    assert colors[4] == "#4000ff"
    assert len(colors) == 18


def test_short_hex_components_are_scaled():
    assert tc.parse_color_replies("\x1b]11;rgb:f/0/8\x07")["bg"] == "#ff0088"


def test_theme_uses_the_terminal_colors():
    theme = tc.textual_theme_from_colors(tc.parse_color_replies(_REPLIES))
    assert theme.background == "#002b36"
    assert theme.foreground == "#839496"
    assert theme.primary == "#4000ff"
    assert theme.dark is True


def test_light_background_gives_a_light_theme():
    theme = tc.textual_theme_from_colors({"fg": "#000000", "bg": "#fdf6e3"})
    assert theme.dark is False


def test_no_reply_means_no_theme():
    assert tc.textual_theme_from_colors({}) is None
    assert tc.rich_terminal_theme_from_colors({"fg": "#000000", "bg": "#ffffff"}) is None


def test_named_colors_map_to_the_terminal_palette():
    rich_theme = tc.rich_terminal_theme_from_colors(tc.parse_color_replies(_REPLIES))
    assert rich_theme.background_color == (0, 43, 54)
    assert rich_theme.ansi_colors[6] == (96, 0, 255)
