"""Functional tests for board parsing, walls, input buffering, and wraparound tunnels."""

import pytest

from game import PacManGame


def test_stops_at_walls_and_validates_direction():
    level = [
        "#####",
        "#P .#",
        "#####",
    ]
    g = PacManGame(level)
    assert g.pacman.pos == (1, 1)

    # Moving into left or top wall must keep Pac-Man stationary
    g.step("LEFT")
    assert g.pacman.pos == (1, 1)
    g.step("UP")
    assert g.pacman.pos == (1, 1)

    # Moving right into open floor succeeds, then stops at right wall
    g.step("RIGHT")
    assert g.pacman.pos == (1, 2)
    g.step("RIGHT")
    assert g.pacman.pos == (1, 3)
    g.step("RIGHT")
    assert g.pacman.pos == (1, 3)

    with pytest.raises(ValueError):
        g.set_direction("DIAGONAL")


def test_buffered_turn_keeps_moving_until_corridor_opens():
    level = [
        "#######",
        "#P   .#",
        "### ###",
        "###.###",
        "#######",
    ]
    g = PacManGame(level)
    # Start moving RIGHT from (1, 1) -> (1, 2)
    g.step("RIGHT")
    assert g.pacman.pos == (1, 2)

    # Queue DOWN while blocked by wall at (2, 2): Pac-Man must NOT stop;
    # it must continue RIGHT to (1, 3) and then automatically turn DOWN on the next tick!
    g.set_direction("DOWN")
    g.step()
    assert g.pacman.pos == (1, 3)
    assert g.pacman.direction == "RIGHT"

    g.step()
    assert g.pacman.pos == (2, 3)
    assert g.pacman.direction == "DOWN"


def test_horizontal_wraparound_tunnel_open_and_blocked():
    # Include a second pellet at (1, 2) so eating the pellet at (1, 4)
    # does not immediately trigger the win condition before testing the return wrap.
    open_tunnel = [
        "#####",
        "P . .",
        "#####",
    ]
    g = PacManGame(open_tunnel)
    assert g.pacman.pos == (1, 0)

    # Moving LEFT from col 0 wraps to col 4 (which has a pellet!)
    g.step("LEFT")
    assert g.pacman.pos == (1, 4)
    assert g.score == 10
    assert g.status == "playing"

    # Moving RIGHT from col 4 wraps back to col 0
    g.step("RIGHT")
    assert g.pacman.pos == (1, 0)

    # Blocked tunnel: opposite edge is a wall '#', so wraparound must be rejected
    blocked_tunnel = [
        "#####",
        "P  .#",
        "#####",
    ]
    g2 = PacManGame(blocked_tunnel)
    g2.step("LEFT")
    assert g2.pacman.pos == (1, 0)
