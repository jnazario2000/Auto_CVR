"""Functional tests for the playable CMD/terminal CLI, DEFAULT_LEVEL, and Windows launcher."""

from pathlib import Path

from game import DEFAULT_LEVEL, PacManGame, run_cli


def test_default_level_is_playable_and_valid():
    g = PacManGame(DEFAULT_LEVEL)
    assert g.status == "playing"
    assert g.lives == 3
    assert g.remaining_pellets >= 10
    assert len(g.ghosts) >= 2
    rendered = g.render_ascii()
    assert "P" in rendered
    assert "G" in rendered
    assert "#" in rendered
    assert "o" in rendered


def test_run_cli_accepts_wasd_moves_ignores_bad_keys_and_quits_cleanly():
    level = [
        "######",
        "#P.. #",
        "######",
    ]
    commands = iter(["d", "invalid_key", "", "q"])
    outputs: list[str] = []

    game = run_cli(
        level_map=level,
        input_fn=lambda _prompt="": next(commands),
        output_fn=outputs.append,
        clear_screen=False,
    )

    assert isinstance(game, PacManGame)
    # 'd' ate first pellet (+10), 'invalid_key' ignored, '' repeated RIGHT eating second pellet (+10 -> 20)
    assert game.score == 20
    assert game.status == "won"
    combined = "\n".join(outputs)
    assert "20" in combined
    assert "#" in combined


def test_run_cli_quit_early_and_windows_bat_launcher_exists():
    level = [
        "######",
        "#P.. #",
        "######",
    ]
    commands = iter(["q"])
    outputs: list[str] = []

    game = run_cli(
        level_map=level,
        input_fn=lambda _prompt="": next(commands),
        output_fn=outputs.append,
        clear_screen=False,
    )
    assert game.status == "playing"
    assert game.tick == 0

    project_root = Path(__file__).resolve().parents[1]
    bat = project_root / "play_pacman.bat"
    assert bat.exists(), "play_pacman.bat must exist so Windows users can double-click to launch CMD"
    bat_text = bat.read_text(encoding="utf-8").lower()
    assert "game.py" in bat_text
