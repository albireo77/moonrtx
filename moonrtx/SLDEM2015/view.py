"""
The Moon in Mercator projection, for picking a place on (see local_maps_gui.py).

Only the picture and its geometry are here, nothing of the window it is shown
in. The projection keeps shapes true, so a crater looks round wherever it is,
and the strip between 60 S and 60 N, all there are Kaguya heights for, is where
it stretches things least.
"""

import math
from typing import Optional

import cv2
import numpy as np

LAT_LIMIT = 60.0
KM_PER_RADIAN = 1737.4
# How far in the view goes: ground to a pixel, in km, at the equator
FINEST_KM_PER_PIXEL = 0.12
# Rows at a time read from the elevation map while it is being thinned out
_READ_ROWS = 512
# Degrees between the lines of the grid; which is used goes by how close the view is
GRID_STEPS = (0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0)
# How much of the grid's white shows over the ground, and on the equator and the
# zero meridian
_GRID_SHARE, _GRID_MAIN_SHARE = 0.28, 0.6
# How much of the tint is laid over the ground that finished maps cover
_COVERED_SHARE = 0.25
# How much of the ground shows through the margins the grid's degrees are written on
_MARGIN_SHARE = 0.35
# Relief is lit from the north-west, as maps are
_LIGHT = np.array([-0.5, 0.5, 0.75])
_LIGHT /= np.linalg.norm(_LIGHT)


def _merc(lat_deg):
    return np.arcsinh(np.tan(np.radians(lat_deg)))


Y_LIMIT = float(_merc(LAT_LIMIT))


def _reductions(image: np.ndarray) -> list:
    """The image and its halvings, for showing it small without glitter."""
    levels = [image]
    while levels[-1].shape[0] > 400:
        h, w = levels[-1].shape[:2]
        levels.append(cv2.resize(levels[-1], (w // 2, h // 2), interpolation=cv2.INTER_AREA))
    return levels


class MoonView:
    """
    A window's worth of the map: what is in the middle, how large, and the
    picture of it. Its color and its relief are given to it when they have been
    loaded, and it draws with what it has.
    """

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.color: Optional[list] = None
        self.relief: Optional[list] = None
        self.heights = None                 # builder.Heights, for close views
        self.show_near_side()

    # ---- where things are ----

    def show_near_side(self):
        """The half turned to the Earth, as large as fits."""
        self.lon, self.y = 0.0, 0.0
        self.scale = max(self.width / math.pi, self._smallest_scale())

    def _smallest_scale(self) -> float:
        """
        Pixels to a radian. No smaller than shows all the latitudes there are,
        nor than shows the whole way round once.
        """
        return max(self.height / (2 * Y_LIMIT), self.width / (2 * math.pi))

    def _settle(self):
        self.scale = min(max(self.scale, self._smallest_scale()), KM_PER_RADIAN / FINEST_KM_PER_PIXEL)
        room = Y_LIMIT - self.height / 2 / self.scale
        self.y = min(max(self.y, -room), room) if room > 0 else 0.0
        self.lon = (self.lon + 180.0) % 360.0 - 180.0

    def resize(self, width: int, height: int):
        self.scale *= width / self.width
        self.width, self.height = width, height
        self._settle()

    def drag(self, dx: float, dy: float):
        """Move the ground by that many pixels right and down."""
        self.lon -= math.degrees(dx / self.scale)
        self.y += dy / self.scale
        self._settle()

    def zoom(self, factor: float, px: float, py: float):
        """Closer or farther, the ground under a pixel staying under it."""
        lon, y = self._at(px, py)
        self.scale *= factor
        self._settle()
        self.lon = lon - math.degrees((px - self.width / 2) / self.scale)
        self.y = y + (py - self.height / 2) / self.scale
        self._settle()

    def center_on(self, lat: float, lon: float, across_km: Optional[float] = None):
        """Bring a place to the middle, showing that much ground across if asked."""
        if across_km is not None:
            self.scale = self.width * KM_PER_RADIAN * math.cos(math.radians(lat)) / across_km
        self.lon, self.y = lon, float(_merc(lat))
        self._settle()

    def _at(self, px, py):
        return (self.lon + np.degrees((px - self.width / 2) / self.scale),
                self.y - (py - self.height / 2) / self.scale)

    def place(self, px: float, py: float) -> Optional[tuple]:
        """Latitude and longitude under a pixel, or None past the map's edge."""
        lon, y = self._at(px, py)
        lat = math.degrees(math.atan(math.sinh(y)))
        if abs(lat) >= LAT_LIMIT:
            return None
        return lat, (float(lon) + 180.0) % 360.0 - 180.0

    def pixel(self, lat, lon) -> tuple:
        """Where a place is drawn, by the shorter way round from the middle."""
        away = (np.asarray(lon, dtype=float) - self.lon + 180.0) % 360.0 - 180.0
        return (self.width / 2 + np.radians(away) * self.scale,
                self.height / 2 - (_merc(np.asarray(lat, dtype=float)) - self.y) * self.scale)

    def km_per_pixel(self, lat: float) -> float:
        return KM_PER_RADIAN * math.cos(math.radians(lat)) / self.scale

    def grid(self, apart: float) -> tuple:
        """
        Latitudes and longitudes of the grid's lines in view, those of the
        closest grid whose lines are at least that many pixels apart.
        """
        step = next((s for s in GRID_STEPS if math.radians(s) * self.scale >= apart), GRID_STEPS[-1])
        lats = np.arange(-LAT_LIMIT, LAT_LIMIT + step / 2, step)
        lons = np.arange(-180.0, 180.0, step)
        y = self.pixel(lats, 0.0)[1]
        x = self.pixel(0.0, lons)[0]
        return lats[(y >= 0) & (y < self.height)], lons[(x >= 0) & (x < self.width)]

    # ---- the picture ----

    def set_color(self, rgb: np.ndarray):
        """The color map, any size, north up and longitude -180 at its left."""
        self.color = _reductions(rgb)

    def set_heights(self, heights):
        """
        The elevation map. It is far too large to draw from whole, so one height
        in four each way is kept for the wide views; close ones read the map.
        """
        factors, thinned = heights.factors, []
        step = max(1, factors.shape[1] // 11520)
        for row in range(0, factors.shape[0], _READ_ROWS):
            part = np.asarray(factors[row:row + _READ_ROWS:step, ::step])
            thinned.append((part * heights.radius_scale - 1.0) * heights.radius_m)
        self.relief = _reductions(np.concatenate(thinned).astype(np.float32))
        self.heights = heights

    def _taken_from(self, levels: list, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """The view cut from the reduction whose samples are nearest its pixels in size."""
        pixel_deg = math.degrees(1.0 / self.scale)
        image = levels[0]
        for level in levels:
            if 180.0 / level.shape[0] <= pixel_deg * 1.2:
                image = level
        h, w = image.shape[:2]
        # The columns are laid out from the view's left edge and wrapped by
        # remap, so the join at 180 degrees is blended over like any other place
        cols = (lon + 180.0) / 360.0 * w - 0.5
        rows = np.clip((90.0 - lat) / 180.0 * h - 0.5, 0, h - 1)
        cols, rows = np.meshgrid(cols.astype(np.float32), rows.astype(np.float32))
        return cv2.remap(image, cols, rows, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    def _inside(self, circles: list, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """
        Which pixels lie in any of the circles on the ground, each given by the
        latitude and longitude of its middle and its radius in degrees. Along a
        row, a circle takes in the longitudes up to so far either side of its middle.
        """
        inside = np.zeros((len(lat), len(lon)), dtype=bool)
        sin_lat, cos_lat = np.sin(np.radians(lat)), np.cos(np.radians(lat))
        for middle_lat, middle_lon, radius in circles:
            sine, cosine = math.sin(math.radians(middle_lat)), math.cos(math.radians(middle_lat))
            reach = (math.cos(math.radians(radius)) - sin_lat * sine) / (cos_lat * cosine)
            rows = np.flatnonzero(reach <= 1.0)
            if rows.size:
                rows = slice(rows[0], rows[-1] + 1)
                away = np.abs((lon - middle_lon + 180.0) % 360.0 - 180.0)
                inside[rows] |= away <= np.degrees(np.arccos(np.clip(reach[rows], -1.0, 1.0)))[:, None]
        return inside

    def render(self, quick: bool = False, grid: tuple = ((), ()), grid_width: int = 1,
               margins: tuple = (0, 0), covered: tuple = (), tint: tuple = (255, 255, 255)) -> np.ndarray:
        """
        The view as rows of RGB bytes. Past the latitudes shown it is dark.
        Drawn quickly, a close view has its relief from the thinned heights.
        The grid is as grid() gives it, its lines that many pixels wide,
        and the margins, at the left and at the bottom, are darkened for its degrees.
        The ground in any of the circles covered (see _inside) is tinted, evenly
        where they overlap.
        """
        lon, _ = self._at(np.arange(self.width) + 0.5, 0.0)
        _, y = self._at(0.0, np.arange(self.height) + 0.5)
        lat = np.degrees(np.arctan(np.sinh(y)))

        if self.color is not None:
            picture = self._taken_from(self.color, lat, lon).astype(np.float32)
        else:
            picture = np.full((self.height, self.width, 3), 110.0, dtype=np.float32)

        if self.relief is not None:
            km = KM_PER_RADIAN * np.cos(np.radians(lat)) / self.scale        # to a pixel, by row
            if not quick and km.max() < 0.8 * math.pi * KM_PER_RADIAN / self.relief[0].shape[0]:
                ground = self.heights.meters(*np.meshgrid(lat, lon, indexing="ij"))
            else:
                ground = self._taken_from(self.relief, lat, lon)
            down, right = np.gradient(ground.astype(np.float32))
            meters = (km * 1000.0).astype(np.float32)[:, None]
            east, north = right / meters, -down / meters
            # A slope seen from far off is averaged away, so it is drawn steeper
            steeper = np.clip(np.sqrt(km.mean()) * 1.6, 1.0, 4.0)
            east, north = east * steeper, north * steeper
            light = ((-east * _LIGHT[0] - north * _LIGHT[1] + _LIGHT[2])
                     / np.sqrt(east * east + north * north + 1.0))
            picture *= np.clip(light / _LIGHT[2], 0.15, 1.7)[..., None]

        if covered:
            inside = self._inside(covered, lat, lon)
            picture[inside] += (np.array(tint, dtype=np.float32) - picture[inside]) * _COVERED_SHARE

        lats, lons = grid
        for value, rows in [(v, True) for v in lats] + [(v, False) for v in lons]:
            at = self.pixel(value, 0.0)[1] if rows else self.pixel(0.0, value)[0]
            first = max(0, int(at) - (grid_width - 1) // 2)
            line = picture[first:first + grid_width] if rows else picture[:, first:first + grid_width]
            share = _GRID_MAIN_SHARE if value == 0 else _GRID_SHARE
            line += (255.0 - line) * share      # in place: a part of the picture

        left, bottom = margins
        picture[:, :left] *= _MARGIN_SHARE
        picture[self.height - bottom:, left:] *= _MARGIN_SHARE

        picture[np.abs(lat) > LAT_LIMIT] = 25.0
        return np.clip(picture, 0, 255).astype(np.uint8)
