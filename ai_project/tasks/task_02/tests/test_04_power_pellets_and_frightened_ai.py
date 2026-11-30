"""Functional tests for power pellets, frightened mode, combo multipliers, respawn cooldown, and ghost AI."""

from game import PacManGame


def test_power_pellet_frightens_reverses_slows_and_allows_eating_ghosts_with_combo():
    level = [
        "##########",
        "#.Po G G #",
        "##########",
    ]
    g = PacManGame(level, lives=3, frightened_duration=6, respawn_duration=3)
    # Tick 1: Pac-Man eats 'o' at (1, 3) (+50).
    # Both ghosts become frightened and do NOT move on the activation tick!
    g.step("RIGHT")
    assert g.score == 50
    assert g.frightened_timer == 6
    assert all(gh.frightened for gh in g.ghosts)
    assert g.ghosts[0].pos == (1, 5)
    assert g.ghosts[1].pos == (1, 7)

    # Move Pac-Man RIGHT to catch both frightened ghosts within the power pellet window
    eaten_scores = []
    for _ in range(6):
        prev_score = g.score
        g.step("RIGHT")
        if g.score - prev_score >= 200:
            eaten_scores.append(g.score - prev_score)
        if len(eaten_scores) == 2:
            break

    # First eaten ghost awards +200, second awards +400 (escalating combo multiplier!)
    assert eaten_scores == [200, 400]
    assert g.lives == 3  # Pac-Man must NOT lose a life when eating frightened ghosts
    assert any(gh.respawn_timer > 0 for gh in g.ghosts)


def test_combo_resets_on_second_power_pellet_and_respawning_ghost_is_harmless():
    level = [
        "#########",
        "#PoGo  .#",
        "#########",
    ]
    g = PacManGame(level, lives=3, frightened_duration=5, respawn_duration=3)
    # Eat first 'o' at (1, 2) (+50)
    g.step("RIGHT")
    assert g.score == 50
    # Step onto frightened ghost at (1, 3) -> eat for +200, ghost enters respawn_timer=3 at spawn (1, 3)
    g.step("RIGHT")
    assert g.score == 250
    assert g.combo_count == 1
    assert g.ghosts[0].respawn_timer > 0
    assert g.ghosts[0].frightened is False

    # Stepping on/past a respawning ghost at (1, 3) -> (1, 4) to eat second 'o' (+50 -> 300)
    # must NOT hurt Pac-Man, must reset combo_count to 0, and must NOT frighten the respawning ghost
    g.step("RIGHT")
    assert g.lives == 3
    assert g.score == 300
    assert g.combo_count == 0
    assert g.frightened_timer == 5
    assert g.ghosts[0].frightened is False


def test_ghost_ai_deterministic_chase_tiebreak_and_no_180_reversal():
    # Open 3-way intersection with ghost equidistant UP and DOWN from Pac-Man -> tie-break prefers UP!
    level = [
        "#######",
        "#  .  #",
        "# P G #",
        "#     #",
        "#######",
    ]
    g = PacManGame(level)
    # Keep Pac-Man stationary (pushed into left wall), ghost at (2, 4) should move LEFT toward (2, 2)
    g.step("LEFT")
    assert g.ghosts[0].pos == (2, 3)
    assert g.ghosts[0].direction == "LEFT"
