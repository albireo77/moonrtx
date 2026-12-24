"""
SunlightMixin: the way the Moon's ground gives back sunlight.

PlotOptiX lights the ground as a matt ball: the lower the Sun over a place, the
darker it is. The Moon is no such ball. Its loose, shadow-filled soil sends
light back the way it came, and at full Moon the disk is as bright at the edge
as in the middle, where a matt one falls to half two thirds of the way out.

What the real ground does is well described by the lunar-Lambert law (McEwen
1991): a share L of light given back as Lommel and Seeliger have it, which at
full Moon makes a flat disk, and the rest as from a matt surface. L follows the
phase angle - all of it at full Moon, a fifth at the quarters, none from a
crescent of 104 degrees on - so the quarters look much as a matt ball does.

PlotOptiX has no such ground to choose. The Sun's light is changed instead, on
its way: a square stands across it, see-through and painted with how much more
light than a matt ball each place under it needs. Every shadow ray goes through
it and is passed on in its colour, so the shadows are the ray tracer's own and
nothing has to follow the view.

The square stands behind the camera, where no ray from the eye has to go through
it: nearer than the eye it would cost 40% on top of every frame. That far out
the light reaching one place is spread over a patch of the square, the Sun not
being a point, so the square is painted with the pattern that comes out right
once it has been spread (see screen_pattern).
"""

import math
from functools import lru_cache

import cv2
import numpy as np
from plotoptix.materials import m_transparent_diffuse


def lommel_seeliger_share(phase_deg: float) -> float:
    """McEwen's L for a phase angle: 1 at full Moon, 0 from 104 degrees on."""
    a = phase_deg
    return min(1.0, max(0.0, 1.0 - 0.019 * a + 2.42e-4 * a ** 2 - 1.46e-6 * a ** 3))


# The smallest Sun near full Moon, as a share of the real one's radius, and the
# phase angles it is so small up to and the real one again from: in settled
# pictures, and in the quick ones of a held key
SMALL_SUN = 0.25
SMALL_SUN_SETTLED = (8.0, 20.0)
SMALL_SUN_QUICK = (30.0, 60.0)


def sun_share(phase_deg: float, quick: bool) -> float:
    """
    The radius of the Sun to light the Moon with, as a share of the real one.

    Each ray sent to a random point of the Sun crosses the square at another
    place, and where the pattern is steep, towards the edge of a full Moon,
    brings back another light: grain, three times as strong there as without
    the square. The smaller the Sun, the less of it. What a small Sun gets wrong
    is the soft edge of shadows, of which a full Moon has next to none to see.
    """
    small, real = SMALL_SUN_QUICK if quick else SMALL_SUN_SETTLED
    way = min(1.0, max(0.0, (round(phase_deg) - small) / (real - small)))
    return SMALL_SUN + (1.0 - SMALL_SUN) * way


# Below this much of cos(Sun's zenith angle) + cos(Earth's) the light is raised
# no further. The law asks for ever more towards the very edge, on ground as
# smooth as a ball; the map's relief turns some of it to the Sun there already,
# and at 0.5 the disk comes out level
SCREEN_EDGE_LIMIT = 0.5
# Texels across the pattern, and the most any of them may raise the light by
SCREEN_TEXELS = 128
SCREEN_MOST = 10.0
# How far past the Moon's edge the light is still looked after, in Moon radii:
# room for the mountains standing up there
SCREEN_MARGIN = 0.03
_SPREAD_STEPS = 10


@lru_cache(maxsize=256)
def screen_pattern(phase_deg: int, spread: float) -> np.ndarray:
    """
    How much the light is to be raised, over the Moon as the Sun sees it: the
    Sun overhead in the middle, the Earth towards the last column. It reaches
    1 + SCREEN_MARGIN + spread Moon radii from the middle.

    Raised against the place right under the Sun, which stays as bright as the
    matt ball has it, so the brightness setting means what it did.

    Parameters
    ----------
    phase_deg : int
        The phase angle; whole degrees, so that a pattern drawn once serves again
    spread : float
        Radius of the patch the light reaching one place is spread over, in Moon
        radii; 0 for a point of a Sun
    """
    n = SCREEN_TEXELS
    texel = 2.0 * (1.0 + SCREEN_MARGIN + spread) / n
    across = (np.arange(n) + 0.5 - n / 2) * texel
    x, y = np.meshgrid(across, across)
    r = np.hypot(x, y)
    phase = math.radians(phase_deg)
    to_sun = np.sqrt(np.clip(1.0 - r ** 2, 0.0, None))
    to_earth = np.clip(x * math.sin(phase) + to_sun * math.cos(phase), 0.0, None)

    share = lommel_seeliger_share(phase_deg)
    wanted = 2.0 * share / np.maximum(to_sun + to_earth, SCREEN_EDGE_LIMIT) + 1.0 - share
    wanted /= 2.0 * share / (1.0 + max(0.0, math.cos(phase))) + 1.0 - share
    wanted = wanted.astype(np.float32)
    if spread < texel:
        return wanted

    # The Sun's disk, as the patch, and then the pattern that spread by it gives
    # what is wanted over the Moon, closed in on step by step (Richardson and
    # Lucy's way, which keeps it above nothing). Past the Moon's edge no light
    # is wanted in particular, and the pattern is free there to help the edge
    k = int(math.ceil(spread / texel)) + 1
    side = np.arange(-k, k + 1) * texel
    patch = np.clip((spread - np.hypot(side[None, :], side[:, None])) / texel + 0.5, 0.0, 1.0)
    patch = (patch / patch.sum()).astype(np.float32)

    def spread_out(a):
        return cv2.filter2D(a, -1, patch, borderType=cv2.BORDER_REPLICATE)

    moon = (r <= 1.0).astype(np.float32)
    reached = spread_out(moon)
    counts = reached > 1e-3
    pattern = wanted.copy()
    for _ in range(_SPREAD_STEPS):
        step = spread_out(moon * wanted / np.maximum(spread_out(pattern), 1e-6))
        pattern[counts] *= step[counts] / reached[counts]
        np.clip(pattern, 0.05, SCREEN_MOST, out=pattern)
    return pattern


class SunlightMixin:
    """Mixin giving the Moon's ground its own way of shining."""

    SUN_SCREEN_NAME = "sun_screen"
    # Behind the camera wherever it goes round the Moon, which is 32.2 Moon radii
    # off at the most (see moon_camera_distance). A camera further out still sees
    # the Moon as it should, through the square, only more slowly
    SUN_SCREEN_DISTANCE = 350.0
    SUN_SCREEN_PARKED = 1.0e-6          # the square's side while it is not needed

    def _init_sun_screen(self):
        """Put the square into the scene, out of the way; called from init_renderer."""
        self._sun_screen_drawn = None
        self._sun_screen_boost = 1.0
        self.rt.set_texture_2d(self.SUN_SCREEN_NAME,
                               np.ones((2, 2, 4), dtype=np.float32) * [1, 1, 1, 0])
        # Alpha 0 is see-through, both to the eye and to the light, which is
        # passed on in the texture's colour
        material = m_transparent_diffuse.copy()
        material["ColorTextures"] = [self.SUN_SCREEN_NAME]
        self.rt.setup_material(self.SUN_SCREEN_NAME, material)
        self.rt.set_data(self.SUN_SCREEN_NAME, geom="Parallelograms", mat=self.SUN_SCREEN_NAME,
                         pos=[[0.0, -self.SUN_SCREEN_DISTANCE, 0.0]],
                         u=[self.SUN_SCREEN_PARKED, 0.0, 0.0], v=[0.0, 0.0, self.SUN_SCREEN_PARKED],
                         c=[1.0, 1.0, 1.0])

    def _place_sun_screen(self, share: float):
        """
        Stand the square across the light as it falls now, and paint it for the
        phase. It can only take light away, so the light is raised by the most
        it is to give (_sun_screen_boost, see _sun_light_colour) and the rest is
        held back.

        Parameters
        ----------
        share : float
            The light's radius as a share of the real Sun's; 0 for a point, as
            in an eclipse, whose light is not spread
        """
        phase = int(round(self.moon_ephem.phase_angle))
        if lommel_seeliger_share(phase) <= 0.0:
            if self._sun_screen_drawn is not None:
                self._sun_screen_drawn = None
                self._sun_screen_boost = 1.0
                self.rt.update_data(self.SUN_SCREEN_NAME, u=[self.SUN_SCREEN_PARKED, 0.0, 0.0],
                                    v=[0.0, 0.0, self.SUN_SCREEN_PARKED])
            return

        # From a place on the Moon the Sun's radius, brought down to the square
        out = self.SUN_SCREEN_DISTANCE / self.SUN_LIGHT_DISTANCE
        spread = round(self.SUN_RADIUS * share * out / self.reference_radius, 4)
        if self._sun_screen_drawn != (phase, spread):
            pattern = screen_pattern(phase, spread)
            self._sun_screen_boost = float(pattern.max())
            texture = np.zeros(pattern.shape + (4,), dtype=np.float32)
            texture[..., :3] = (pattern / self._sun_screen_boost)[..., None]
            self.rt.set_texture_2d(self.SUN_SCREEN_NAME, texture, addr_mode="Clamp", refresh=False)
            self._sun_screen_drawn = (phase, spread)

        # Across the light, the side of the last column towards the Earth, which
        # stands where the default camera does. At full Moon to the hundredth of
        # a degree there is no such side, and any will do
        sun = np.asarray(self.light_pos, dtype=float)
        sun /= np.linalg.norm(sun)
        towards = np.array([0.0, -1.0, 0.0])
        towards -= (towards @ sun) * sun
        if np.linalg.norm(towards) < 1e-4:
            towards = np.cross(sun, [1.0, 0.0, 0.0])
        towards /= np.linalg.norm(towards)
        up = np.cross(sun, towards)
        # The light draws together on its way to the Sun, by a hair
        half = self.reference_radius * (1.0 + SCREEN_MARGIN + spread) * (1.0 - out)
        corner = sun * self.SUN_SCREEN_DISTANCE - half * (towards + up)
        self.rt.update_data(self.SUN_SCREEN_NAME, pos=[corner.tolist()],
                            u=(2 * half * towards).tolist(), v=(2 * half * up).tolist())
