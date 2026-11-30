"""Functional tests for ghost collisions, head-on tile swaps, life loss, and game over."""

from game import PacManGame


def test_ghost_collision_decrements_lives_resets_positions_and_ends_game():
    level = [
        "#######",
        "#P G .#",
        "#######",
    ]
    g = PacManGame(level, lives=2)
    assert g.pacman.pos == (1, 1)
    assert g.ghosts[0].pos == (1, 3)

    # Pac-Man moves RIGHT to (1, 2); ghost chases LEFT to (1, 2) -> same-tile collision!
    g.step("RIGHT")
    assert g.lives == 1
    assert g.status == "playing"
    # Both entities reset to spawn after non-fatal death
    assert g.pacman.pos == (1, 1)
    assert g.ghosts[0].pos == (1, 3)

    # Second collision reduces lives to 0 -> status == 'lost'
    g.step("RIGHT")
    assert g.lives == 0
    assert g.status == "lost"

    # Subsequent steps after loss are no-ops
    lost_tick = g.tick
    g.step("RIGHT")
    assert g.tick == lost_tick


def test_head_on_tile_swap_counts_as_collision():
    # Pac-Man at (1, 1) and Ghost immediately adjacent at (1, 2).
    # Pac-Man moves RIGHT to (1, 2) while Ghost chases LEFT to (1, 1) -> head-on swap!
    level = [
        "######",
        "#PG .#",
        "######",
    ]
    g = PacManGame(level, lives=2)
    assert g.pacman.pos == (1, 1)
    assert g.ghosts[0].pos == (1, 2)

    g.step("RIGHT")
    assert g.lives == 1
    assert g.pacman.pos == (1, 1)
    assert g.ghosts[0].pos == (1, 2)
