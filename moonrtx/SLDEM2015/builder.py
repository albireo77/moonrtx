"""
Making a local elevation map: one that shows the ground around a chosen place
in far more detail than the ordinary map a graphics card has room for.

The heights are SLDEM2015's, LOLA's laser heights merged with Kaguya's stereo
pictures, 59 m apart. The map made is a turned one (see data_loader.TurnedMap):
it still covers the whole Moon, but its pole, where a map's samples crowd
together, stands beside the place chosen.

The command line (local_maps.py) and the window (local_maps_gui.py) are both only a way of
asking for what is done here. Whatever needs PlotOptiX is imported where it is
used, since the worker processes import the program that started them.
"""

import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, wait
from multiprocessing import TimeoutError as PoolTimeout, active_children, get_context
from typing import Callable, NamedTuple, Optional

import numpy as np

from moonrtx.SLDEM2015 import sampling

TILES_URL = "https://imbrium.mit.edu/DATA/SLDEM2015/TILES/JP2/SLDEM2015_512_{}.JP2"
TILE_DOWNLOAD_MB = 172          # as they average, for saying how much there is to fetch

# PlotOptiX takes no height map taller than this. Every map is made as tall, so
# its rows are 83 m apart, and the memory there is decides how wide it is
MAP_HEIGHT = 65536
GIB = 1024 ** 3
COLUMNS_PER_GIB = GIB // (4 * MAP_HEIGHT)
MAP_SIZES_GIB = (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16)

# Graphics memory everything but the elevation map takes at Full HD, in MB: the
# desktop and other programs, the renderer, the stars, and the color map at the
# most it may be (see data_loader._TURNED_COLOR_MAX_BYTES). With it an 8 GB card
# is given a 6 GB map, which was measured to leave some 400 MB free
GPU_RESERVED_MB = 600 + 350 + 253 + 450

# Where the pole may stand: this far outside the place chosen, in degrees, and
# within a ring this wide. Close by, a star-shaped mark shows on the ground at
# the pole, so it is put on the roughest ground there is, where it is lost
POLE_CLEARANCE_DEG = 1.75
POLE_RING_DEG = 1.5
POLE_PATCH_KM = 12.0
# The largest feature the pole is kept outside of, in km
POLE_FEATURE_MAX_KM = 350.0
# Nor is it put in a named crater this large, in km, which someone may well look at
POLE_AVOID_KM = 10.0
# Degrees it stays inside the latitudes there are Kaguya heights for
POLE_LAT_MARGIN_DEG = 2.0

# A feature larger than this, in km, says too little of where a place is to name it
NAMING_MAX_KM = 1200.0
# A map is named after the feature alone this close to its middle, in km; farther
# out the coordinates are added, or maps of two places in one sea would share a name
NAMED_ALONE_KM = 100.0

# Ends the name of a map that is not finished
PART = ".part"

DECODERS = 2                    # tiles unpacked at a time; each takes some 2 GB of RAM
DOWNLOADS = 4
MAX_WORKERS = 14
# As Windows starts processes. Elsewhere a forked one would take over whatever
# threads the window has running
SPAWN = get_context("spawn")

Progress = Callable[[str, float], None]


class LocalMapError(RuntimeError):
    """A map cannot be made, for a reason worth telling the user as it is."""


class Cancelled(Exception):
    """The user stopped the work."""


class Heights(NamedTuple):
    """The ordinary elevation map, which the new one is filled from and goes with."""
    path: str                   # the survey map, there or not
    downscale: int
    factors: np.ndarray         # as data_loader.load_elevation_data gives them
    radius_scale: float
    radius_m: float

    def meters(self, lat, lon) -> np.ndarray:
        factors = sampling.sample_global(self.factors, np.asarray(lat, dtype=float),
                                         np.asarray(lon, dtype=float))
        return (factors * self.radius_scale - 1.0) * self.radius_m


def _fine_radius_km(width: int, radius_m: float) -> float:
    """How far from a map's pole its rows' samples are no farther apart than the rows."""
    return math.asin(min(width / (2 * MAP_HEIGHT), 1.0)) * radius_m / 1000.0


class FinishedMap(NamedTuple):
    """A local map made before, as the .json beside it tells of it."""
    path: str
    name: str
    lat: float
    lon: float
    pole_lat: float
    pole_lon: float
    width: int
    radius_m: float
    made: float                 # when it was written, as os.path.getmtime gives it

    @property
    def size_gib(self) -> float:
        return self.width / COLUMNS_PER_GIB

    @property
    def fine_radius_km(self) -> float:
        return _fine_radius_km(self.width, self.radius_m)


class MapPlan(NamedTuple):
    """What a map will be, worked out before anything is downloaded."""
    name: str
    lat: float
    lon: float
    pole_lat: float
    pole_lon: float
    size_gib: int
    radius_m: float
    tiles: dict                 # tile index -> the reductions of it needed

    @property
    def width(self) -> int:
        return self.size_gib * COLUMNS_PER_GIB

    @property
    def row_spacing_m(self) -> float:
        return math.pi * self.radius_m / MAP_HEIGHT

    @property
    def fine_radius_km(self) -> float:
        return _fine_radius_km(self.width, self.radius_m)

    @property
    def pole_distance_km(self) -> float:
        return (math.radians(distance_deg(self.lat, self.lon, self.pole_lat, self.pole_lon))
                * self.radius_m / 1000.0)

    @property
    def file_name(self) -> str:
        return f"{file_stem(self.name)}_SLDEM2015_{MAP_HEIGHT}x{self.width}.npy"


def data_folder() -> str:
    from moonrtx.main import DATA_DIRECTORY_PATH
    return DATA_DIRECTORY_PATH


def tiles_folder() -> str:
    """Where the downloaded tiles are kept, for the next map that needs them."""
    return os.path.join(data_folder(), "sldem2015")


def tile_path(index: int) -> str:
    return os.path.join(tiles_folder(), f"SLDEM2015_512_{sampling.tile_name(index)}.JP2")


def place_text(lat: float, lon: float) -> str:
    """The place as it is written on a lunar map: 29.72 N, 3.99 W."""
    return (f"{abs(lat):.2f}° {'N' if lat >= 0 else 'S'}, "
            f"{abs(lon):.2f}° {'E' if lon >= 0 else 'W'}")


def file_stem(name: str) -> str:
    """The name in letters any file system takes."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9.-]+", "_", plain).strip("_.") or "Map"


def default_name(lat: float, lon: float) -> str:
    return (f"{abs(lat):.2f}{'N' if lat >= 0 else 'S'}_"
            f"{abs(lon):.2f}{'E' if lon >= 0 else 'W'}")


def direction(lat, lon) -> np.ndarray:
    """Unit vector to a place in the Moon's own frame (see TurnedMap.axes)."""
    lat, lon = np.radians(lat), np.radians(lon)
    return np.array([np.cos(lat) * np.sin(lon), -np.cos(lat) * np.cos(lon), np.sin(lat)])


def distance_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    a, b = direction(lat1, lon1), direction(lat2, lon2)
    return math.degrees(math.atan2(np.linalg.norm(np.cross(a, b)), float(a @ b)))


def around(lat: float, lon: float, east_deg, north_deg) -> tuple:
    """
    Latitude and longitude of places that far east and north of one, measured
    along the ground straight from it, so that a grid of them is as good at the
    Moon's own poles as anywhere.
    """
    up = direction(lat, lon)
    north = direction(lat + 90.0, lon)
    east = np.cross(north, up)
    east_deg, north_deg = np.broadcast_arrays(np.asarray(east_deg, dtype=float),
                                              np.asarray(north_deg, dtype=float))
    away = np.radians(np.hypot(east_deg, north_deg))
    bearing = np.arctan2(east_deg, north_deg)
    x, y, z = (np.cos(away) * up[i]
               + np.sin(away) * (np.cos(bearing) * north[i] + np.sin(bearing) * east[i])
               for i in range(3))
    return np.degrees(np.arcsin(np.clip(z, -1.0, 1.0))), np.degrees(np.arctan2(x, -y))


def gpu_memory_mb() -> Optional[int]:
    """Memory of the first NVIDIA card, in MB, or None when its driver will not say."""
    try:
        shown = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return int(shown.stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def suggested_size_gib(memory_mb: Optional[int]) -> int:
    """The largest map that leaves the card room for everything else, or the smallest there is."""
    if memory_mb is None:
        return 6
    fitting = [size for size in MAP_SIZES_GIB if size * 1024 <= memory_mb - GPU_RESERVED_MB]
    return max(fitting, default=MAP_SIZES_GIB[0])


def heights_missing() -> bool:
    """Whether the ordinary elevation map would have to be downloaded."""
    from moonrtx.main import DEFAULT_ELEVATION_FILE_LOCAL_PATH as path
    return not os.path.isfile(path) and _cached_downscale(path) is None


def _cached_downscale(path: str) -> Optional[int]:
    """
    The downscaled elevation map to use of those there are, the handiest first.
    The coarse ones serve only where the map they were made from is gone: with
    it there, a better one can be made.
    """
    from moonrtx.data_loader import downscale_cache_available
    usable = (2, 1, 3) if os.path.isfile(path) else (2, 1, 3, 4, 5, 6, 8)
    return next((d for d in usable if downscale_cache_available(path, d)), None)


def load_heights(on_progress=None) -> Heights:
    """
    The ordinary elevation map, downloaded and prepared first where it has not
    been: MoonRTX reads heights from it when it shows a local map as well.
    """
    from moonrtx.data_loader import MOON_REFERENCE_RADIUS_M, load_elevation_data
    from moonrtx.main import DEFAULT_ELEVATION_FILE_LOCAL_PATH as path, check_elevation_file
    downscale = _cached_downscale(path) or 2
    if not check_elevation_file(path, downscale, on_progress):
        raise LocalMapError("The LOLA elevation map is not present and could not be downloaded.\n"
                            "A download that broke off continues when you try again.")
    factors, radius_scale = load_elevation_data(path, downscale)
    if not os.path.isfile(f"{path}.ds{downscale}.npy"):
        # Made in memory only; the worker processes read it from its file
        raise LocalMapError(f"The downscaled elevation map could not be saved beside {path}.")
    return Heights(path, downscale, factors, radius_scale, MOON_REFERENCE_RADIUS_M)


def find_features(features: list, typed: str) -> list:
    """
    Features there are Kaguya heights for whose name has what was typed in it,
    compared as MoonRTX's own Find does, so accents do not matter. One named
    just so comes first, then those starting with it.
    """
    from moonrtx.renderer_dialogs import _search_key
    typed = _search_key(typed)
    found = [(_search_key(f.name), f) for f in features if abs(f.lat) < sampling.TILE_LAT_LIMIT]
    found = [(key, f) for key, f in found if typed in key]
    found.sort(key=lambda kf: (kf[0] != typed, not kf[0].startswith(typed), kf[0]))
    return [f for _, f in found]


def feature_at(features: list, lat: float, lon: float):
    """
    The smallest named feature the place is in, as MoonRTX's status bar has it,
    or None. Only a round one fills the circle of its diameter, though: a rille
    or a scarp is taken to run straight, the way its label does, and a sea or a
    mountain range to be sure of its ground only towards the middle. And the
    very middle of a crater is the crater's, whatever small thing lies there.
    """
    from moonrtx.shared_types import GeometryType
    best = _feature_around(features, lat, lon, 0.1)
    if best is not None:
        return best
    for feature in features:
        radius = feature.angular_radius
        if (abs(feature.lat - lat) > radius or radius <= 0 or feature.diameter_km > NAMING_MAX_KM
                or best is not None and best.diameter_km <= feature.diameter_km):
            continue
        away = distance_deg(feature.lat, feature.lon, lat, lon)
        if away > radius:
            continue
        if feature.geometry_type is not GeometryType.CIRCULAR:
            km = away / radius * feature.diameter_km / 2
            if feature.geometry_type is GeometryType.LINEAR and feature.direction is not None:
                here, middle = direction(lat, lon), direction(feature.lat, feature.lon)
                north = direction(feature.lat + 90.0, feature.lon)
                bearing = math.atan2(here @ np.cross(north, middle), here @ north)
                aside = km * abs(math.sin(bearing - math.radians(feature.direction)))
                if aside > max(10.0, feature.diameter_km / 8):
                    continue
            elif km > max(50.0, feature.diameter_km / 4):
                continue
        best = feature
    return best


def name_at(features: list, lat: float, lon: float) -> str:
    """What to call a map of the place: the feature it is in, or its coordinates."""
    feature = feature_at(features, lat, lon)
    if feature is None:
        return default_name(lat, lon)
    share = distance_deg(lat, lon, feature.lat, feature.lon) / feature.angular_radius
    if share * feature.diameter_km / 2 <= NAMED_ALONE_KM:
        return feature.name
    return f"{feature.name} {default_name(lat, lon)}"


def _feature_around(features: list, lat: float, lon: float, within: float = 0.5):
    """
    The named crater, or other round feature, whose middle the place is in, that
    being so much of its radius: the one it is most nearly the centre of. None
    if there is none.
    """
    from moonrtx.shared_types import GeometryType
    best, best_share = None, within
    for feature in features:
        if (feature.geometry_type is not GeometryType.CIRCULAR
                or feature.diameter_km > POLE_FEATURE_MAX_KM or feature.angular_radius <= 0
                or abs(feature.lat - lat) > feature.angular_radius):
            continue
        share = distance_deg(lat, lon, feature.lat, feature.lon) / feature.angular_radius
        if share < best_share:
            best, best_share = feature, share
    return best


def choose_pole(heights: Heights, features: list, lat: float, lon: float,
                feature_radius_deg: float = 0.0) -> tuple:
    """
    Where to stand the map's pole: on the roughest ground near the place, but
    outside the feature it is in and clear of what is likely to be looked at.
    """
    import cv2
    inner = max(POLE_CLEARANCE_DEG, 1.2 * feature_radius_deg + 0.4)
    outer = inner + POLE_RING_DEG
    km_per_deg = math.radians(1.0) * heights.radius_m / 1000.0
    step = 0.5 / km_per_deg                                      # half a kilometre
    side = np.arange(-outer - 0.3, outer + 0.3, step)
    east, north = np.meshgrid(side, side[::-1])
    lats, lons = around(lat, lon, east, north)
    down, right = np.gradient(heights.meters(lats, lons), 500.0)
    slope = np.degrees(np.arctan(np.hypot(down, right))).astype(np.float32)
    patch = int(POLE_PATCH_KM / 0.5) | 1
    rough = cv2.blur(slope, (patch, patch))
    away = np.hypot(east, north)
    # Within the Kaguya heights as well, the ground around the pole being what
    # is shown best
    rough[(away < inner) | (away > outer)
          | (np.abs(lats) > sampling.TILE_LAT_LIMIT - POLE_LAT_MARGIN_DEG)] = -1.0
    from moonrtx.shared_types import GeometryType
    clear = rough.copy()
    for feature in features:
        if (feature.geometry_type is GeometryType.CIRCULAR
                and POLE_AVOID_KM <= feature.diameter_km <= POLE_FEATURE_MAX_KM
                and distance_deg(lat, lon, feature.lat, feature.lon)
                < outer + feature.angular_radius):
            middle, here = direction(feature.lat, feature.lon), direction(lats, lons)
            clear[np.tensordot(middle, here, 1) > math.cos(math.radians(feature.angular_radius))] = -1.0
    if clear.max() > 0:                 # there may be nothing but craters
        rough = clear
    at = np.unravel_index(rough.argmax(), rough.shape)
    return round(float(lats[at]), 2), round(float(lons[at]), 2)


def tiles_for(pole_lat: float, pole_lon: float, width: int, radius_m: float) -> dict:
    """The tiles a map with this pole takes heights from, and the reductions of each."""
    needed = {}
    bearing = np.radians(np.arange(0.0, 360.0, 0.1))
    for away in np.arange(0.0, sampling.KAGUYA_REACH_DEG + 0.1, 0.1):
        lat, lon = around(pole_lat, pole_lon, away * np.sin(bearing), away * np.cos(bearing))
        inside = np.abs(lat) < sampling.TILE_LAT_LIMIT
        # A step either side as well, for the rows a band is made of
        levels = {sampling.tile_level(sampling.across_spacing_m(max(away + d, 0.0), width, radius_m))
                  for d in (-0.2, 0.0, 0.2)}
        for index in np.unique(sampling.tile_index(lat[inside], lon[inside])):
            needed.setdefault(int(index), set()).update(levels)
    return {index: tuple(sorted(needed[index])) for index in sorted(needed)}


def plan_map(heights: Heights, features: list, lat: float, lon: float, size_gib: int,
             name: Optional[str] = None) -> MapPlan:
    """Work out a map for a place, or say in a LocalMapError why there can be none."""
    if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
        raise LocalMapError("Latitude must be between -90 and 90 degrees and longitude "
                            "between -180 and 180.")
    if abs(lat) >= sampling.TILE_LAT_LIMIT:
        raise LocalMapError(f"Kaguya's heights end at {sampling.TILE_LAT_LIMIT:.0f}° north and "
                            f"south, so a map there would show nothing more.")
    if size_gib not in MAP_SIZES_GIB:
        raise LocalMapError("Map size must be one of: "
                            + ", ".join(map(str, MAP_SIZES_GIB)) + " GB.")
    feature = _feature_around(features, lat, lon)
    pole = choose_pole(heights, features, lat, lon, feature.angular_radius if feature else 0.0)
    if not name:
        name = name_at(features, lat, lon)
    width = size_gib * COLUMNS_PER_GIB
    return MapPlan(name, lat, lon, pole[0], pole[1], size_gib, heights.radius_m,
                   tiles_for(pole[0], pole[1], width, heights.radius_m))


def missing_tiles(plan: MapPlan) -> list:
    return [index for index in plan.tiles if not os.path.isfile(tile_path(index))]


def _unpacked_bytes(plan: MapPlan) -> int:
    samples = sampling.TILE_SHAPE[0] * sampling.TILE_SHAPE[1]
    return sum(samples * (2 if level == 1 else 4) // level ** 2
               for levels in plan.tiles.values() for level in levels)


def disk_needed(plan: MapPlan) -> tuple:
    """Bytes the map and its new downloads keep, and what the work takes on top meanwhile."""
    return (plan.size_gib * GIB + len(missing_tiles(plan)) * TILE_DOWNLOAD_MB * 1024 ** 2,
            _unpacked_bytes(plan))


def _kaguya_reach_km(radius_m: float) -> float:
    return math.radians(sampling.KAGUYA_REACH_DEG - sampling.KAGUYA_FADE_DEG) * radius_m / 1000


def describe(plan: MapPlan) -> list:
    """What the plan means for the user, a line to each thing."""
    to_fetch = len(missing_tiles(plan))
    kept, meanwhile = disk_needed(plan)
    return [
        f"Place: {plan.name}, {place_text(plan.lat, plan.lon)}",
        f"Map's pole: {place_text(plan.pole_lat, plan.pole_lon)}, "
        f"{plan.pole_distance_km:.0f} km from the place",
        f"Heights {plan.row_spacing_m:.0f} m apart or closer: within {plan.fine_radius_km:.0f} km of the pole",
        f"SLDEM2015 heights: within {_kaguya_reach_km(plan.radius_m):.0f} km of the pole",
        f"Tiles: {len(plan.tiles)}, "
        + (f"{to_fetch} to download, about {to_fetch * TILE_DOWNLOAD_MB:,} MB" if to_fetch
           else "all downloaded before"),
        f"Disk space: {kept / GIB:.1f} GB, and {meanwhile / GIB:.1f} GB more while it is made",
    ]


def _download_tiles(todo: list, progress: Progress, cancelled: threading.Event, kind: str = ""):
    """Download these tiles, each taking the place of its file, if it has one, once it is whole."""
    from moonrtx.main import _download_whole, _fetch_resuming
    if not todo:
        return
    os.makedirs(tiles_folder(), exist_ok=True)
    done, total = {}, {}

    def fetch(index: int):
        def report(have: int, size: int):
            if cancelled.is_set():
                raise Cancelled()       # what has come is kept for another time
            done[index] = have
            total[index] = size if size > 0 else TILE_DOWNLOAD_MB * 1024 ** 2
            whole = sum(total.values()) + (len(todo) - len(total)) * TILE_DOWNLOAD_MB * 1024 ** 2
            have = sum(done.values())
            progress(f"Downloading {len(todo)} {kind}tile{'s' if len(todo) > 1 else ''}: "
                     f"{have / 1024 ** 2:,.0f} of {whole / 1024 ** 2:,.0f} MB", have / whole)
        url = TILES_URL.format(sampling.tile_name(index))
        _download_whole(tile_path(index), lambda part: _fetch_resuming(url, part, report),
                        keep_part=True)

    with ThreadPoolExecutor(DOWNLOADS) as pool:
        results = [pool.submit(fetch, index) for index in todo]
        try:
            # In short waits, so that Ctrl+C is heard, which then stops the
            # downloads rather than waiting for them
            while wait(results, timeout=0.5).not_done:
                pass
        except BaseException:
            cancelled.set()
            raise
        failed = [r.exception() for r in results if r.exception() is not None]
    if cancelled.is_set():
        raise Cancelled()
    if failed:
        raise LocalMapError(f"Downloading the {kind}Kaguya tiles failed: {failed[0]}\n"
                            "What came is kept; try again to continue from there.")


def _run(pool, work, jobs: list, text: str, progress: Progress, cancelled: threading.Event,
         total: int, count=lambda result: 1) -> list:
    """
    Have the pool do the jobs, saying how far it is, and stop it when the user
    does. Returns what the jobs did, in the order they were finished.
    """
    # The pool puts a new process in the place of one that died, but never does
    # the job that one had, and would be waited for forever. None of them ends
    # by itself before the work does
    workers = active_children()
    done, results = 0, []
    progress(text, 0.0)
    waiting = pool.imap_unordered(work, jobs)
    for _ in jobs:
        while True:
            if cancelled.is_set():
                pool.terminate()
                raise Cancelled()
            try:
                result = waiting.next(timeout=0.5)
                break
            except PoolTimeout:
                if any(worker.exitcode is not None for worker in workers):
                    _abandon(pool)
                    raise LocalMapError("One of the processes making the map was ended, most likely "
                                        "because the computer ran out of memory.\n"
                                        "Close other programs and try again.")
        results.append(result)
        done += count(result)
        progress(text, done / total)
    return results


def _abandon(pool):
    """
    Stop a pool one of whose processes died. That one may have held a lock the
    pool's own way of stopping waits for, so it is not waited for long.
    """
    stopping = threading.Thread(target=pool.terminate, daemon=True)
    stopping.start()
    stopping.join(3.0)
    left = active_children()
    for worker in left:
        worker.terminate()
    for worker in left:
        worker.join(3.0)


def _unpack_tiles(plan: MapPlan, work: str, progress: Progress, cancelled: threading.Event):
    """Unpack the plan's tiles into the folder, downloading anew those found damaged."""
    cores = os.cpu_count() or 1
    todo, anew = sorted(plan.tiles), False
    while todo:
        jobs = [(tile_path(index), work, index, plan.tiles[index], max(1, cores // DECODERS))
                for index in todo]
        with SPAWN.Pool(min(DECODERS, len(jobs)), sampling.leave_ctrl_c) as pool:
            results = _run(pool, sampling.decode_tile, jobs, "Unpacking tiles", progress,
                           cancelled, len(jobs))
        damaged = {index: problem for index, problem in results if problem is not None}
        if damaged and anew:
            index, problem = next(iter(damaged.items()))
            raise LocalMapError(f"The tile {os.path.basename(tile_path(index))} cannot be read, though "
                                f"it was just downloaded again ({problem}).\n"
                                "The computer may be short of memory: close other programs and try again.")
        todo, anew = sorted(damaged), True
        # The damaged files stay until the new ones are here to replace them
        _download_tiles(todo, progress, cancelled, "damaged ")


def _raw_source(path: str) -> Optional[tuple]:
    """
    Where the samples of the full-size map start in its file and its shape, when
    they lie there plainly one after another, so it can be sampled in place
    rather than read whole. None when they do not, or it is not there.
    """
    from PIL import Image
    limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None       # only the header is read
    try:
        with Image.open(path) as image:
            tags, (width, height) = image.tag_v2, image.size
            starts, lengths = tags[273], tags[279]
            plain = (tags.get(259, 1) == 1 and tags[258] in (16, (16,)) and tags.prefix == b"II"
                     and sum(lengths) == height * width * 2
                     and all(starts[i] + lengths[i] == starts[i + 1]
                             for i in range(len(starts) - 1)))
        return (starts[0], (height, width)) if plain else None
    except Exception:
        return None
    finally:
        Image.MAX_IMAGE_PIXELS = limit


class _WorkFolder:
    """
    The unpacked tiles, gone again however the work ends. Those left by a program
    that was killed, and its unfinished map, are cleared by the next to start.
    A folder still in use is told by its lock file, which Windows will not delete
    while it is open.
    """

    def __init__(self):
        self.path = os.path.join(tiles_folder(), "work")
        self.lock = None

    def __enter__(self) -> str:
        lock = os.path.join(self.path, "in_use")
        if os.path.isdir(self.path):
            try:
                if os.path.exists(lock):
                    os.remove(lock)
            except OSError:
                raise LocalMapError("Another local map is being made. Wait for it to finish.")
            shutil.rmtree(self.path, ignore_errors=True)
        os.makedirs(self.path, exist_ok=True)
        self.lock = open(lock, "w")
        for name in os.listdir(data_folder()):
            if name.endswith(f".npy{PART}") and f"_SLDEM2015_{MAP_HEIGHT}x" in name:
                try:
                    os.remove(os.path.join(data_folder(), name))
                except OSError:
                    pass
        return self.path

    def __exit__(self, *_):
        self.lock.close()
        shutil.rmtree(self.path, ignore_errors=True)


def create_map(plan: MapPlan, heights: Heights, progress: Progress,
               cancelled: Optional[threading.Event] = None) -> str:
    """
    Make the planned map and return its path. progress(text, share_done) is told
    how each stage goes, from whichever thread is at it. Raises Cancelled once
    cancelled is set, and LocalMapError for whatever the user can do something
    about. The map appears under its name only once it is whole.
    """
    from moonrtx.data_loader import LDEM_METERS_PER_UNIT, TurnedMap, free_space
    cancelled = cancelled or threading.Event()
    folder = data_folder()
    path = os.path.join(folder, plan.file_name)
    _check_replaceable(path)

    cores = os.cpu_count() or 1
    part = path + PART
    # Held from the start, so that of two programs making maps at once the
    # second is told before it downloads anything, and touches nothing
    with _WorkFolder() as work:
        kept, meanwhile = disk_needed(plan)
        free = free_space(path)
        if free < (kept + meanwhile) * 1.02:
            raise LocalMapError(f"Not enough disk space: {(kept + meanwhile) / GIB:.1f} GB needed, "
                                f"{free / GIB:.1f} GB free.")

        _download_tiles(missing_tiles(plan), progress, cancelled)
        try:
            _unpack_tiles(plan, work, progress, cancelled)
            progress("Joining tiles", 0.0)
            sampling.join_tiles(work, plan.tiles)

            turned = TurnedMap(part, heights.path, heights.downscale,
                               plan.pole_lat, plan.pole_lon, heights.radius_scale)
            north, zero_lon = turned.axes()
            raw = _raw_source(heights.path)
            job = sampling.MapJob(
                out=part, height=MAP_HEIGHT, width=plan.width, radius_m=heights.radius_m,
                radius_scale=heights.radius_scale,
                axes=(north, zero_lon, np.cross(north, zero_lon)),
                lola=f"{heights.path}.ds{heights.downscale}.npy",
                lola_full=heights.path if raw else None,
                lola_full_offset=raw[0] if raw else 0, lola_full_shape=raw[1] if raw else (0, 0),
                lola_meters_per_unit=LDEM_METERS_PER_UNIT, tiles_folder=work)
            out = np.lib.format.open_memmap(part, mode="w+", dtype=np.float32,
                                            shape=(MAP_HEIGHT, plan.width))
            out.flush()
            del out
            # Fewer rows at a time to a wider map, so a band takes as much memory
            rows = max(8, min(64, 64 * 24576 // plan.width))
            bands = [(r, min(r + rows, MAP_HEIGHT)) for r in range(0, MAP_HEIGHT, rows)]
            with SPAWN.Pool(max(1, min(MAX_WORKERS, cores - 2)), sampling.start_worker, (job,)) as pool:
                _run(pool, sampling.make_band, bands, "Making the map", progress, cancelled,
                     MAP_HEIGHT, count=lambda n: n)

            progress("Finishing", 0.0)
            _finish(part, heights)
            meta = {"name": plan.name, "lat": plan.lat, "lon": plan.lon,
                    "pole_lat": plan.pole_lat, "pole_lon": plan.pole_lon,
                    "radius_scale": heights.radius_scale,
                    "source": "SLDEM2015 (LOLA and Kaguya) around the pole, LOLA beyond",
                    "heights": os.path.basename(heights.path),
                    "heights_downscale": heights.downscale}
            with open(part + ".json", "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=1)
            os.replace(part, path)
            os.replace(part + ".json", os.path.splitext(path)[0] + ".json")
        except OSError as e:
            raise LocalMapError(f"The map could not be written: {e}") from e
        except MemoryError as e:
            raise LocalMapError("The computer ran out of memory. Close other programs and try again.") from e
        finally:
            for leftover in (part, part + ".json"):
                try:
                    os.remove(leftover)
                except OSError:
                    pass
    progress("Finished", 1.0)
    return path


def _check_replaceable(path: str):
    """
    See that a map to be made anew can take the place of the one there, now
    rather than after minutes of work: Windows will not replace an open file.
    """
    if not os.path.isfile(path):
        return
    aside = path + ".old"
    try:
        os.replace(path, aside)
        os.replace(aside, path)
    except OSError:
        raise LocalMapError(f"{os.path.basename(path)} is in use. Close MoonRTX and try again.")


def _finish(part: str, heights: Heights):
    """
    Make the first row and the last the same, and look the map over.

    The texture wraps from its first row to its last, which lies at the opposite
    end of the Moon: left as they were, the height there would show at the pole
    as a spike or a pit.
    """
    out = np.load(part, mmap_mode="r+")
    out[0] = out[-1] = out[0].astype(np.float64).mean()
    lowest = float(heights.factors[::16, ::16].min()) - 0.002
    for row in range(0, MAP_HEIGHT, 4096):
        band = out[row:row + 4096, ::4]
        # A not-a-number fails both ways round
        if not (band.min() > lowest and band.max() <= 1.0):
            raise LocalMapError(f"The map came out wrong near row {row}, so it was not kept.")
    out.flush()


def map_exists(plan: MapPlan) -> bool:
    return os.path.isfile(os.path.join(data_folder(), plan.file_name))


def finished_maps(radius_m: float) -> list:
    """
    The local maps in the data folder, whatever they are named. Only the small
    .json files are read; how wide a map is, is told by the size of its file.
    """
    found = []
    folder = data_folder()
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return found
    for name in names:
        if not name.endswith(".json"):
            continue
        stem = os.path.join(folder, name[:-len(".json")])
        try:
            size, made = os.path.getsize(stem + ".npy"), os.path.getmtime(stem + ".npy")
            with open(stem + ".json", encoding="utf-8") as f:
                meta = json.load(f)
            # The downscaled ordinary maps have a .json too, but no pole in it
            pole_lat, pole_lon = float(meta["pole_lat"]), float(meta["pole_lon"])
            found.append(FinishedMap(
                stem + ".npy", str(meta.get("name") or os.path.basename(stem)),
                float(meta.get("lat", pole_lat)), float(meta.get("lon", pole_lon)),
                pole_lat, pole_lon, size // (4 * MAP_HEIGHT), radius_m, made))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return found


def map_covering(maps: list, lat: float, lon: float) -> Optional[FinishedMap]:
    """The map that has the place deepest within its finest detail, or None."""
    def room_km(made: FinishedMap) -> float:
        away = math.radians(distance_deg(lat, lon, made.pole_lat, made.pole_lon))
        return made.fine_radius_km - away * made.radius_m / 1000.0
    best = max(maps, key=room_km, default=None)
    return best if best is not None and room_km(best) >= 0 else None


def describe_finished(made: FinishedMap) -> list:
    """What there is to say of a finished map, a line to each thing."""
    return [
        f"Existing map {finished_text(made)}",
        f"Map's pole: {place_text(made.pole_lat, made.pole_lon)}",
        f"Heights {math.pi * made.radius_m / MAP_HEIGHT:.0f} m apart or closer: "
        f"within {made.fine_radius_km:.0f} km of the pole",
        f"SLDEM2015 heights: within {_kaguya_reach_km(made.radius_m):.0f} km of the pole",
    ]


def finished_text(made: FinishedMap) -> str:
    """A finished map in a few words: Archimedes, 6 GB, made 2026-12-28."""
    return f"{made.name}, {made.size_gib:g} GB, made {time.strftime('%Y-%m-%d', time.localtime(made.made))}"

