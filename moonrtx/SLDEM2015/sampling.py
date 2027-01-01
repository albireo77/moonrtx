"""
The number work of making a local elevation map (see builder.py).

It runs in worker processes, each of which imports this module afresh, so
nothing heavier than numpy is imported here: PlotOptiX, which data_loader
brings with it, takes seconds to import and is not needed by any of it.
"""

import os
import signal
from typing import NamedTuple, Optional

import numpy as np

# SLDEM2015, the merged LOLA and Kaguya heights at 512 samples to a degree
# (59 m), comes in tiles of 45 x 30 degrees between 60 S and 60 N.
TILE_PPD = 512
TILE_LON_DEG = 45
TILE_LAT_DEG = 30
TILE_LAT_LIMIT = 60.0
TILE_BANDS = ("30N_60N", "00N_30N", "30S_00S", "60S_30S")       # from the north
TILE_COLUMNS = 360 // TILE_LON_DEG
TILE_SHAPE = (TILE_LAT_DEG * TILE_PPD, TILE_LON_DEG * TILE_PPD)
# The compressed tiles hold heights as unsigned 16-bit numbers, half a metre to
# a unit, this one being the 1737.4 km reference radius. Checked against LOLA:
# the two agree to within half a metre on average
TILE_ZERO = 32768
TILE_METERS_PER_UNIT = 0.5

# Kaguya heights are used this far from the map's pole, in degrees, fading into
# LOLA over the last of it. Farther out the map's own samples lie too far apart
# to show what Kaguya adds
KAGUYA_REACH_DEG = 29.0
KAGUYA_FADE_DEG = 1.5
# And they fade out this short of the parallel their survey ends at
KAGUYA_LAT_FADE_DEG = 0.5

# Reductions of the tiles kept for sampling: where the map's samples are far
# apart, they are taken from heights averaged over about as much ground
TILE_LEVELS = (1, 2, 4)


class MapJob(NamedTuple):
    """Everything a worker needs to fill a band of rows."""
    out: str                            # the map being written, .npy
    height: int
    width: int
    radius_m: float                     # the reference radius heights are counted from
    radius_scale: float                 # see data_loader.load_elevation_data
    axes: tuple                         # the map's north, zero longitude and east
    lola: str                           # the ordinary map's downscaled cache, .npy
    lola_full: Optional[str]            # its source, when that can be read in place
    lola_full_offset: int
    lola_full_shape: tuple
    lola_meters_per_unit: float
    tiles_folder: str


def tile_name(index: int) -> str:
    """The name SLDEM2015 gives the tile: its latitudes, then its longitudes, east from 0."""
    band, column = divmod(index, TILE_COLUMNS)
    west = column * TILE_LON_DEG
    return f"{TILE_BANDS[band]}_{west:03d}_{west + TILE_LON_DEG:03d}"


def tile_index(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """The tile each place lies in. Meaningful only within TILE_LAT_LIMIT of the equator."""
    band = np.clip((TILE_LAT_LIMIT - lat) // TILE_LAT_DEG, 0, len(TILE_BANDS) - 1)
    column = np.clip((lon % 360.0) // TILE_LON_DEG, 0, TILE_COLUMNS - 1)
    return (band * TILE_COLUMNS + column).astype(np.int64)


def across_spacing_m(distance_deg, width: int, radius_m: float):
    """
    Ground between neighbouring samples of a row, that far from the map's pole.
    The rows themselves are as far apart everywhere.
    """
    return 2 * np.pi * radius_m * np.sin(np.radians(distance_deg)) / width


def tile_level(across_m: float) -> int:
    """Which reduction of the tiles to sample where a row's samples are that far apart."""
    return 1 if across_m < 90 else 2 if across_m < 180 else 4


def tile_file(folder: str, index: int, level: int) -> str:
    return os.path.join(folder, f"{tile_name(index)}.{level}.npy")


def decode_tile(job: tuple) -> tuple:
    """
    Unpack a downloaded tile into the reductions asked for, each with a border
    one sample wide for its neighbours' edges (see join_tiles). Until those are
    filled in, the border repeats the tile's own edge.

    Returns the tile and None, or the tile and what is wrong with its file when
    that is damaged.
    """
    path, folder, index, levels, threads = job
    # Read by OpenJPEG as it opens a file; it decodes on one thread otherwise,
    # five times slower
    os.environ["OPJ_NUM_THREADS"] = str(threads)
    from PIL import Image, UnidentifiedImageError
    Image.MAX_IMAGE_PIXELS = None       # a tile is past Pillow's limit, and known
    try:
        with Image.open(path) as image:
            units = np.array(image)
    except (OSError, ValueError, SyntaxError) as e:
        # Pillow's own complaints of what is in a file carry no error number;
        # those that do are the system's, of a file it would not read
        if getattr(e, "errno", None) is not None:
            raise
        return index, "not a JPEG 2000 file" if isinstance(e, UnidentifiedImageError) else str(e)
    if units.shape != TILE_SHAPE or units.dtype != np.uint16:
        return index, f"not an SLDEM2015 tile: {units.shape}, {units.dtype}"
    rows = 1024
    for level in levels:
        h, w = TILE_SHAPE[0] // level, TILE_SHAPE[1] // level
        # Whole half-metres at full size, metres once averaged
        out = np.lib.format.open_memmap(tile_file(folder, index, level), mode="w+",
                                        dtype=np.int16 if level == 1 else np.float32,
                                        shape=(h + 2, w + 2))
        for y in range(0, TILE_SHAPE[0], rows):
            block = units[y:y + rows].astype(np.int32) - TILE_ZERO
            if level > 1:
                block = block.reshape(-1, level, w, level).mean((1, 3), dtype=np.float32) \
                    * TILE_METERS_PER_UNIT
            out[1 + y // level:1 + (y + rows) // level, 1:-1] = block
        out[0], out[-1] = out[1], out[-2]
        out[:, 0], out[:, -1] = out[:, 1], out[:, -2]
        out.flush()
        del out
    return index, None


def join_tiles(folder: str, tiles: dict):
    """
    Give each tile its neighbours' edge samples, so that heights are blended
    across the joins as they are anywhere else. tiles maps index to its levels.
    """
    for index, levels in tiles.items():
        band, column = divmod(index, TILE_COLUMNS)
        for level in levels:
            mine = None
            for down in (-1, 0, 1):
                for right in (-1, 0, 1):
                    if (down, right) == (0, 0) or not 0 <= band + down < len(TILE_BANDS):
                        continue
                    other = (band + down) * TILE_COLUMNS + (column + right) % TILE_COLUMNS
                    if level not in tiles.get(other, ()):
                        continue
                    if mine is None:
                        mine = np.load(tile_file(folder, index, level), mmap_mode="r+")
                    theirs = np.load(tile_file(folder, other, level), mmap_mode="r")
                    to = {-1: slice(0, 1), 0: slice(1, -1), 1: slice(-1, None)}
                    # The sample just inside their border, on the side facing this tile
                    of = {-1: slice(-2, -1), 0: slice(1, -1), 1: slice(1, 2)}
                    mine[to[down], to[right]] = theirs[of[down], of[right]]
            if mine is not None:
                mine.flush()


def blend(grid: np.ndarray, row: np.ndarray, col: np.ndarray, wrap: bool) -> np.ndarray:
    """Heights between a grid's samples, from the four around each place."""
    h, w = grid.shape
    r0 = np.floor(row).astype(np.int64)
    c0 = np.floor(col).astype(np.int64)
    fr = (row - r0).astype(np.float32)
    fc = (col - c0).astype(np.float32)
    r1 = np.clip(r0 + 1, 0, h - 1)
    r0 = np.clip(r0, 0, h - 1)
    if wrap:
        c1 = (c0 + 1) % w
        c0 = c0 % w
    else:
        c1 = np.clip(c0 + 1, 0, w - 1)
        c0 = np.clip(c0, 0, w - 1)
    return ((grid[r0, c0] * (1 - fr) + grid[r1, c0] * fr) * (1 - fc)
            + (grid[r0, c1] * (1 - fr) + grid[r1, c1] * fr) * fc)


def sample_global(grid: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """An ordinary whole-Moon map, north up and longitude -180 at its left, at these places."""
    h, w = grid.shape
    return blend(grid, (90.0 - lat) / 180.0 * h - 0.5, (lon + 180.0) / 360.0 * w - 0.5, True)


def turned_places(first: int, last: int, height: int, width: int, axes: tuple) -> tuple:
    """
    Latitude and longitude, in degrees, of the samples in rows first to last of
    a map whose pole and zero longitude lie along axes (see TurnedMap.axes).
    """
    lat = np.pi / 2 - (np.arange(first, last) + 0.5) * np.pi / height
    lon = -np.pi + (np.arange(width) + 0.5) * 2 * np.pi / width
    up, out = np.sin(lat)[:, None], np.cos(lat)[:, None]
    north, zero_lon, east = axes
    x, y, z = (up * north[i] + out * (np.cos(lon) * zero_lon[i] + np.sin(lon) * east[i])
               for i in range(3))
    return np.degrees(np.arcsin(np.clip(z, -1.0, 1.0))), np.degrees(np.arctan2(x, -y))


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return (t * t * (3 - 2 * t)).astype(np.float32)


_job: Optional[MapJob] = None


def leave_ctrl_c():
    """Ctrl+C reaches every process in the console; the main one stops the rest."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def start_worker(job: MapJob):
    global _job
    leave_ctrl_c()
    _job = job


def make_band(rows: tuple) -> int:
    """Fill rows first to last of the map, and say how many that was."""
    job = _job
    first, last = rows
    height, width = job.height, job.width
    distance = (first + last) / 2 / height * 180.0
    across = across_spacing_m(distance, width, job.radius_m)
    lola = np.load(job.lola, mmap_mode="r")
    lola_m = np.pi * job.radius_m / lola.shape[0]
    # Where the samples are farther apart than the ordinary map's, more are
    # taken and averaged, or narrow ridges would come and go between them
    k = 1 if across < 1.4 * lola_m else max(2, round(across / lola_m))
    lat, lon = turned_places(first, last, height, width * k, job.axes)

    share = None
    if (first + 0.5) / height * 180.0 < KAGUYA_REACH_DEG:
        from_pole = (np.arange(first, last) + 0.5) / height * 180.0
        share = (_smooth((KAGUYA_REACH_DEG - from_pole) / KAGUYA_FADE_DEG)[:, None]
                 * _smooth((TILE_LAT_LIMIT - np.abs(lat)) / KAGUYA_LAT_FADE_DEG))
        level = tile_level(across)
        ppd = TILE_PPD / level
        kaguya = np.zeros(lat.shape, dtype=np.float32)
        index = np.where(share > 0, tile_index(lat, lon), -1)
        for tile in np.unique(index):
            if tile < 0:
                continue
            here = index == tile
            path = tile_file(job.tiles_folder, int(tile), level)
            if not os.path.isfile(path):
                share[here] = 0         # not one of those planned for: left to LOLA
                continue
            band, column = divmod(int(tile), TILE_COLUMNS)
            top = TILE_LAT_LIMIT - band * TILE_LAT_DEG
            # Past the border sample on either side, and half a sample in
            row = (top - lat[here]) * ppd + 0.5
            col = (lon[here] % 360.0 - column * TILE_LON_DEG) * ppd + 0.5
            heights = blend(np.load(path, mmap_mode="r"), row, col, False)
            kaguya[here] = heights * TILE_METERS_PER_UNIT if level == 1 else heights

    if share is not None and share.min() >= 1:
        meters = kaguya
    else:
        if across < 200 and job.lola_full is not None:
            source = np.memmap(job.lola_full, dtype="<i2", mode="r",
                               offset=job.lola_full_offset, shape=job.lola_full_shape)
            meters = sample_global(source, lat, lon) * job.lola_meters_per_unit
        else:
            meters = (sample_global(lola, lat, lon) * job.radius_scale - 1.0) * job.radius_m
        if share is not None:
            meters = meters * (1 - share) + kaguya * share
    if k > 1:
        meters = meters.reshape(last - first, width, k).mean(2)

    out = np.lib.format.open_memmap(job.out, mode="r+")
    # As the ordinary map: a factor of the radius, never past the highest peak
    out[first:last] = np.minimum((1.0 + meters / job.radius_m) / job.radius_scale, 1.0)
    return last - first
