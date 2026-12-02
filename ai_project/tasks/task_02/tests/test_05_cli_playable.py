"""Functional tests for the playable CMD/terminal CLI, DEFAULT_LEVEL, and Windows launcher."""

from pathlib import Path

from game import DEFAULT_LEVEL, PacManGame, run_cli


def test_default_level_is_playable_and_valid():
    rows = (
        DEFAULT_LEVEL.splitlines()
        if isinstance(DEFAULT_LEVEL, str)
        else list(DEFAULT_LEVEL)
    )
    assert len(rows) >= 7, f"DEFAULT_LEVEL must have at least 7 rows, got {len(rows)}"
    row_lengths = [len(r) for r in rows]
    assert len(set(row_lengths)) == 1, (
        f"All rows in DEFAULT_LEVEL must have equal width (rectangular grid), got lengths: {row_lengths}"
    )
    assert row_lengths[0] >= 11, (
        f"DEFAULT_LEVEL must be at least 11 columns wide, got {row_lengths[0]}"
    )
    flat = "".join(rows)
    assert flat.count("P") == 1, f"DEFAULT_LEVEL must contain exactly 1 'P' spawn, found {flat.count('P')}"
    assert flat.count("G") >= 2, f"DEFAULT_LEVEL must contain at least 2 'G' spawns, found {flat.count('G')}"
    assert flat.count("o") >= 2, f"DEFAULT_LEVEL must contain at least 2 'o' power pellets, found {flat.count('o')}"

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

    # Stepping on DEFAULT_LEVEL must succeed cleanly without IndexError or ghost crashes
    for direction in ("RIGHT", "LEFT", "DOWN", "UP"):
        if g.status != "playing":
            break
        res = g.step(direction)
        assert isinstance(res, dict)
        assert "score" in res and "pacman_pos" in res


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
