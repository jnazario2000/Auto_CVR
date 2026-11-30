"""Functional tests for pellet pickup, scoring, win condition, and post-win freeze."""

from game import PacManGame


def test_pellet_pickup_scores_once_and_triggers_win():
    level = [
        "######",
        "#P..o#",
        "######",
    ]
    g = PacManGame(level)
    assert g.score == 0
    assert g.remaining_pellets == 3
    assert g.status == "playing"

    # Eat first '.' (+10)
    res1 = g.step("RIGHT")
    assert res1["score"] == 10
    assert g.remaining_pellets == 2

    # Walking back onto the already-eaten tile must NOT double-score
    g.step("LEFT")
    g.step("RIGHT")
    assert g.score == 10

    # Eat second '.' (+10 -> 20)
    g.step("RIGHT")
    assert g.score == 20
    assert g.remaining_pellets == 1

    # Eat 'o' power pellet (+50 -> 70) -> all pellets cleared -> status == 'won'
    res_win = g.step("RIGHT")
    assert res_win["score"] == 70
    assert g.remaining_pellets == 0
    assert g.status == "won"

    # Further steps after winning must be strict no-ops
    tick_at_win = g.tick
    g.step("LEFT")
    assert g.tick == tick_at_win
    assert g.pacman.pos == (1, 4)


def test_winning_on_final_pellet_takes_priority_over_ghost_move():
    # Pac-Man eats the final pellet at (1, 2); ghost at (1, 3) should NOT kill Pac-Man after win
    level = [
        "######",
        "#P. G#",
        "######",
    ]
    g = PacManGame(level, lives=1)
    g.step("RIGHT")
    assert g.status == "won"
    assert g.lives == 1
    assert g.score == 10
