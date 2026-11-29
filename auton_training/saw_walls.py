"""The arena walls under the saw rules: solid, smooth, and touched by any part of a body.

The team's arena map (battlebot_models/hazards.npy) is a hand-drawn grid: a
band along the y = 0 wall with a bulge in its middle, and a bulge in the
middle of the x = 0 and x = 48 walls. Here the same three bulges are
rectangular blocks standing out from the wall, as they are in the arena, and
they are wall: nothing drives over them. The classic rules keep the grid as
it is.

Everything is in arena feet. ``inset_*`` is how far the wall stands in from
the square's edge at a place along it.
"""

import torch

from config import ARENA_FT, DEVICE

BAND_FT = 4.0                      # the y = 0 wall stands this far in along its whole length
#          centre along the wall, half width, depth (ft)
BULGE_X0 = (24.5, 13.5, 2.5)       # middle of the x = 0 wall
BULGE_X1 = (24.5, 13.5, 3.0)       # middle of the x = 48 wall
BULGE_Y0 = (27.0, 15.0, 2.0)       # middle of the y = 0 wall, on top of the band

# The three wall bulges as axis-aligned boxes (x0, x1, y0, y1) for analytical ray casting.
BULGE_BOXES = (
    (0.0, BULGE_X0[2], BULGE_X0[0] - BULGE_X0[1], BULGE_X0[0] + BULGE_X0[1]),
    (ARENA_FT - BULGE_X1[2], float(ARENA_FT), BULGE_X1[0] - BULGE_X1[1], BULGE_X1[0] + BULGE_X1[1]),
    (BULGE_Y0[0] - BULGE_Y0[1], BULGE_Y0[0] + BULGE_Y0[1], BAND_FT, BAND_FT + BULGE_Y0[2]),
)


def _bump(s, spec):
    """A rectangular block: the full depth within the half width of its centre, nothing outside."""
    c, hw, d = spec
    return d * ((s - c).abs() <= hw).to(s.dtype)


def inset_x0(y): return _bump(y, BULGE_X0)
def inset_x1(y): return _bump(y, BULGE_X1)
def inset_y0(x): return BAND_FT + _bump(x, BULGE_Y0)


def penetration(px, py):
    """How far points are inside each wall (x0, x1, y0, y1), ft; negative is clear floor."""
    return (inset_x0(py) - px, px - (ARENA_FT - inset_x1(py)), inset_y0(px) - py, py - ARENA_FT)


def ray_distances(x, y, cx, sy, max_range):
    """Exact distance (ft, clamped to [0, max_range]) from ray origins ``x, y`` (n, 1)
    along unit directions ``cx, sy`` (n, m) to the BattleBox outer walls and three
    wall bulges. Pure (n, m) slab math: no 3D ray-marching grid."""
    tiny = 1e-6
    safe_cx = torch.where(cx >= 0, cx.clamp(min=tiny), cx.clamp(max=-tiny))
    safe_sy = torch.where(sy >= 0, sy.clamp(min=tiny), sy.clamp(max=-tiny))
    inv_x, inv_y = 1.0 / safe_cx, 1.0 / safe_sy
    # Outer arena walls: x in [0, ARENA_FT], y in [BAND_FT, ARENA_FT]
    tx = torch.where(cx >= 0, (ARENA_FT - x) * inv_x, (0.0 - x) * inv_x)
    ty = torch.where(sy >= 0, (ARENA_FT - y) * inv_y, (BAND_FT - y) * inv_y)
    reach = torch.minimum(tx, ty).clamp(0.0, max_range)
    # Analytical ray-AABB slab intersection against each wall bulge
    for x0, x1, y0, y1 in BULGE_BOXES:
        t1x, t2x = (x0 - x) * inv_x, (x1 - x) * inv_x
        t1y, t2y = (y0 - y) * inv_y, (y1 - y) * inv_y
        t_enter = torch.maximum(torch.minimum(t1x, t2x), torch.minimum(t1y, t2y))
        t_exit = torch.minimum(torch.maximum(t1x, t2x), torch.maximum(t1y, t2y))
        hit = t_exit >= t_enter.clamp(min=0.0)
        reach = torch.where(hit, torch.minimum(reach, t_enter.clamp(min=0.0)), reach)
    return reach


def raster():
    """The walls as the 48 x 48 cell grid the rays, the spawns and the scripted drivers use:
    (cells whose centre is wall, ft from each cell to the nearest wall cell)."""
    c = torch.arange(ARENA_FT, dtype=torch.float32) + 0.5
    y, x = torch.meshgrid(c, c, indexing="ij")
    wall = torch.stack(penetration(x, y)).max(dim=0).values > 0
    wy, wx = torch.nonzero(wall, as_tuple=True)
    d = torch.sqrt((x.reshape(-1, 1) - (wx + 0.5)) ** 2 + (y.reshape(-1, 1) - (wy + 0.5)) ** 2).min(dim=1).values
    return wall.to(DEVICE), d.reshape(ARENA_FT, ARENA_FT).to(DEVICE)


def outline(step=0.5):
    """The walls as polylines for the drawings: {"x0": [[x, y], ...], "x1": ..., "y0": ...}."""
    # the regular samples, plus a point just either side of each block's two ends so its sides draw square
    eps = 1e-3
    edges = [c + side * hw + e for c, hw, _ in (BULGE_X0, BULGE_X1, BULGE_Y0) for side in (-1, 1) for e in (-eps, eps)]
    s = torch.cat([torch.arange(0.0, ARENA_FT + 1e-6, step), torch.tensor(edges)]).clamp(0.0, ARENA_FT).sort().values
    pts = lambda xs, ys: [[round(float(a), 3), round(float(b), 3)] for a, b in zip(xs, ys)]
    return {"x0": pts(inset_x0(s), s), "x1": pts(ARENA_FT - inset_x1(s), s), "y0": pts(s, inset_y0(s))}
