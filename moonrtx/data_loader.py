import json
import math
import os
import re
import shutil
import cv2
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import NamedTuple, Optional

import numpy as np
from PIL import Image

from moonrtx.shared_types import GeometryType, MapTooLargeError, MoonFeature

from plotoptix.utils import read_image

# Processed-array disk caches: reading the 7.9 GB elevation TIFF and block-mean
# downscaling it takes about a minute on every start, while np.load of the
# ready-made float32 result takes seconds. A cache is valid when the sidecar
# JSON matches the source file size and the processing parameters;
# any read or write problem silently falls back to the regular path, so a
# broken cache can only cost time, never correctness. Bump the version when
# the processing itself changes.
_CACHE_VERSION = 1


def free_space(filepath: str) -> int:
    """
    Free bytes on the drive that will hold this file.

    Asked of the file's own folder rather than of the working directory: the
    maps live beside the program and a map named on the command line can be
    anywhere at all, while the app is started from wherever the user happens to
    be - on Windows, often another drive entirely. The folder does not have to
    exist yet, a download creating it later, so the question goes to the nearest
    parent that does.

    Parameters
    ----------
    filepath : str
        Path the file will have

    Returns
    -------
    int
        Bytes free where it would go
    """
    folder = os.path.dirname(os.path.abspath(filepath))
    while not os.path.isdir(folder):
        parent = os.path.dirname(folder)
        if parent == folder:                # a drive that is not there at all
            break
        folder = parent
    try:
        return shutil.disk_usage(folder).free
    except OSError:
        return 0        # nowhere to write at all, which the caller reports as no room


def _cache_fingerprint(filepath: str, **params) -> dict:
    """
    What a cache has to match before it is used: the processing parameters
    always, and the source file's size whenever the source is still there to
    compare against. A source deleted to reclaim its several gigabytes - the
    cache being a small fraction of it - leaves nothing to check against, so
    what was cached from it is then taken on trust rather than discarded.

    Size only, deliberately: modification time also changes when the very same
    bytes arrive again - a re-download of a deleted source, a restore from
    backup, a copy to another machine - and keying on it threw away good caches
    in exactly the case this app invites, deleting a source and fetching it back
    later. What it would have caught in exchange is an edit that leaves the byte
    count identical, which for these multi-gigabyte survey products is not a
    thing that happens. Bump _CACHE_VERSION for changes in the processing.
    """
    fingerprint = {"version": _CACHE_VERSION, **params}
    if os.path.isfile(filepath):
        fingerprint["source_size"] = os.path.getsize(filepath)
    return fingerprint


def _cache_meta(cache_base: str, fingerprint: dict) -> Optional[dict]:
    """
    The sidecar metadata of a cache that matches the fingerprint and has its
    array beside it, or None. Reads only the small JSON, so it answers whether
    a cache is usable without loading the hundreds of megabytes it describes.
    """
    try:
        with open(cache_base + ".json", "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        return None
    if not all(meta.get(k) == v for k, v in fingerprint.items()):
        return None
    return meta if os.path.isfile(cache_base + ".npy") else None


def _load_cache(cache_base: str, fingerprint: dict,
                mmap_mode: Optional[str] = None) -> tuple[Optional[np.ndarray], dict]:
    """
    The cached array and its metadata, or (None, {}) to fall back to reading the
    source. Running out of memory is not such a case and is left to propagate:
    the source is bigger than the cache, so re-reading it could only fail again,
    more slowly and with a less useful message.

    mmap_mode : str, optional
        Passed to np.load. "r" leaves the array in its file and pages it in as
        it is read, which is how the elevation map is used (see
        load_elevation_data).
    """
    meta = _cache_meta(cache_base, fingerprint)
    if meta is None:
        return None, {}
    try:
        return np.load(cache_base + ".npy", mmap_mode=mmap_mode), meta
    except MemoryError:
        raise
    except Exception:
        return None, {}


def downscale_cache_available(filepath: str, downscale: int) -> bool:
    """
    Whether the downscaled form of an elevation or color map is already on disk,
    in which case the source file is not needed at all and need not be
    downloaded to replace one that has been deleted (see main.check_elevation_file
    and main.check_color_file).

    Parameters
    ----------
    filepath : str
        Path the source TIFF would have; the cache sits beside it
    downscale : int
        The factor the cache must have been made with

    Returns
    -------
    bool
        True when that cache is present and usable
    """
    return _cache_meta(f"{filepath}.ds{downscale}",
                       _cache_fingerprint(filepath, downscale=downscale)) is not None


def starmap_cache_available(filepath: str, target_width: int, min_source_size: int = 0) -> bool:
    """
    Whether the star map processed for this screen is already on disk, in which
    case the source is not needed and need not be downloaded again to stand
    unused beside it (see main.get_starmap_file).

    Parameters
    ----------
    filepath : str
        Path the source TIFF would have; the cache sits beside it
    target_width : int
        The width the cache must have been made for, which depends on the
        screen (display.starmap_target_width)
    min_source_size : int
        Bytes the source it was made from must have had, so that a cache made
        from something that was no star map is not used

    Returns
    -------
    bool
        True when that cache is present and usable
    """
    meta = _cache_meta(f"{filepath}.w{target_width}",
                       _cache_fingerprint(filepath, target_width=target_width))
    return meta is not None and meta.get("source_size", min_source_size) >= min_source_size


def _forget_cache(cache_base: str):
    """
    Take a cache's .json away before its .npy is written.

    The .json is what says a cache is finished: it is written last, and a cache
    is only used when it is there and matches. But one left from an earlier
    build matches just as well, and the full-size elevation map's .npy is made
    at its whole length before the first row goes into it. Stopped part way -
    or its .npy deleted to reclaim the space, then rebuilt and stopped - a build
    left a file of the right size, zeros wherever it had not reached, beside a
    .json that vouched for it, and the next start loaded that as the map. With
    the .json gone first, a build that does not finish leaves nothing that
    passes for a cache.
    """
    try:
        os.remove(cache_base + ".json")
    except FileNotFoundError:
        pass


def _save_cache(cache_base: str, array: np.ndarray, meta: dict):
    try:
        _forget_cache(cache_base)
    except Exception as e:
        # The cache already there is left as it is, whole and still usable
        print(f"Warning: could not write cache {cache_base}.npy: {e}")
        return
    try:
        np.save(cache_base + ".npy", array)
        with open(cache_base + ".json", "w", encoding="utf-8") as f:
            json.dump(meta, f)
        print(f"  Cached to {cache_base}.npy for faster next start")
    except Exception as e:
        print(f"Warning: could not write cache {cache_base}.npy: {e}")
        # What was written is never used without its .json, and it can be a
        # gigabyte - usually on a disk that has just run out of room - so it
        # goes rather than staying behind to take up space for nothing
        for leftover in (cache_base + ".npy", cache_base + ".json"):
            try:
                os.remove(leftover)
            except OSError:
                pass

def _is_out_of_memory(e: BaseException) -> bool:
    """
    Whether a failure is a failed allocation.

    Numpy raises MemoryError, but OpenCV does not let one through: it allocates
    inside its own decoder and resizer and raises StsNoMem instead. Its other
    errors say the image could not be decoded, which is not a size problem.
    """
    if isinstance(e, MemoryError):
        return True
    return isinstance(e, cv2.error) and getattr(e, "code", None) == cv2.Error.StsNoMem


@contextmanager
def _fits_in_memory(what: str, remedy: str):
    """
    Turn running out of system RAM while preparing a map into an error that
    names the map and the parameter to change.

    Numpy's own message says how much it wanted and for what shape, which is
    worth keeping, but on its own it surfaces as a bare traceback from whatever
    line happened to allocate last.

    Parameters
    ----------
    what : str
        Name of the map, for the message
    remedy : str
        What the user can change to make it fit
    """
    try:
        yield
    except (MemoryError, cv2.error) as e:
        if not _is_out_of_memory(e):
            raise
        raise MapTooLargeError(
            f"Not enough memory to prepare {what}: {e}\n{remedy}") from e


# The sphere the Moon's surface is measured against: the radius the LOLA
# products give their heights relative to, and the one a feature's size on the
# ground is turned into an angle on.
MOON_REFERENCE_RADIUS_M = 1_737_400.0
# Kilometres of surface to a degree of arc there, which is what turns a crater's
# diameter into the angular size the labels and the status bar work in
KM_PER_DEGREE = math.radians(1.0) * MOON_REFERENCE_RADIUS_M / 1000.0

# How much of the light the picture is shown with, ahead of the tone curve
TONEMAP_EXPOSURE = 0.9


def parse_label_color(text: str) -> tuple[float, float, float]:
    """
    A label colour written as #RRGGBB, as it is to be seen on the screen, in the
    linear light the renderer works in: what the exposure and the tone curve turn
    back into it at the default gamma. The brightest shades, above 243 of 255,
    are out of the exposure's reach and come out as 243.
    """
    if not re.fullmatch(r"#[0-9A-Fa-f]{6}", text):
        raise ValueError(f"label color {text!r} is not of the form #RRGGBB")
    shown = (int(text[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
    linear = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in shown)
    return tuple(min(c / TONEMAP_EXPOSURE, 1.0) for c in linear)


def load_moon_features(filepath: str) -> list:
    """
    Load Moon features from a CSV file.
    
    Parameters
    ----------
    filepath : str
        Path to CSV file with columns: name, latitude, longitude, angular_size,
        standard_label, spot_label, status_bar, optional feature_id,
        optional www address, optional geometry type, optional direction,
        optional label color.
        Separator is ':'
        
    Returns
    -------
    list
        List of MoonFeature entries parsed from the CSV file.
    """
    moon_features = []
    if not os.path.isfile(filepath):
        print(f"Warning: Moon features file {filepath} was not found. Features not loaded.")
        return moon_features
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split(':')
                if len(parts) >= 7:
                    name = parts[0].strip()
                    # Handle Unicode minus sign (−) and regular minus (-)
                    lat_str = parts[1].strip().replace('−', '-')
                    lon_str = parts[2].strip().replace('−', '-')
                    diameter_km_str = parts[3].strip()
                    standard_label = parts[4].strip().lower() == 'true'
                    spot_label = parts[5].strip().lower() == 'true'
                    status_bar = parts[6].strip().lower() == 'true'
                    feature_id_str = parts[7].strip() if len(parts) >= 8 else ''
                    www_address_str = parts[8].strip() if len(parts) >= 9 else ''
                    geometry_type = GeometryType.from_string(parts[9]) if len(parts) >= 10 else GeometryType.CIRCULAR
                    direction_str = parts[10].strip() if len(parts) >= 11 else ''
                    label_color_str = parts[11].strip() if len(parts) >= 12 else ''
                    try:
                        diameter_km = float(diameter_km_str)
                        moon_feature = MoonFeature(
                            name=name,
                            lat=float(lat_str),
                            lon=float(lon_str),
                            angular_radius=(diameter_km / 2) / KM_PER_DEGREE,
                            diameter_km=diameter_km,
                            standard_label=standard_label,
                            spot_label=spot_label,
                            status_bar=status_bar,
                            feature_id=feature_id_str or None,
                            www_address=www_address_str or None,
                            geometry_type=geometry_type,
                            direction=float(direction_str) % 180.0 if direction_str else None,
                            label_color=parse_label_color(label_color_str) if label_color_str else None,
                        )
                        moon_features.append(moon_feature)
                    except ValueError as e:
                        print(f"Warning: Could not load Moon feature named {name}: {e}")
                        continue
    except Exception as e:
        print(f"Warning: Could not load Moon features file: {e}")
    
    return moon_features

# LOLA LDEM products store elevation as signed 16-bit integers, 0.5 m per unit,
# relative to the reference Moon radius above.
LDEM_METERS_PER_UNIT = 0.5
_ELEVATION_SAMPLE_BYTES = 2

ELEVATION_DOWNSCALE_REMEDY = "Raise --downscale (Elevation downscale in the launcher)."

# The largest downscale a refusal suggests: by 16 a sample of the default map
# stands for nearly 2 km, and the list would otherwise run into the hundreds
_DOWNSCALE_SUGGEST_MAX = 16


def _downscale_message(height: int, width: int, downscale: int) -> Optional[str]:
    """
    Why a downscale cannot be used on a map of this size, or None when it can.

    The map is averaged down in whole downscale x downscale blocks, so the factor
    has to go into its height and its width exactly: one that does not leaves
    rows or columns over with no block to fall into.
    """
    if height % downscale == 0 and width % downscale == 0:
        return None
    common = math.gcd(height, width)
    usable = [d for d in range(1, _DOWNSCALE_SUGGEST_MAX + 1) if common % d == 0]
    return (f"Elevation downscale {downscale} does not divide the elevation map "
            f"({width} x {height}) into whole blocks.\n"
            f"Use one of: {', '.join(map(str, usable))}.")


def _format_message(filepath: str, bits: int) -> Optional[str]:
    """
    Why a map with samples of this many bits cannot be read as heights, or None
    when it can. A LOLA LDEM stores them as signed 16-bit numbers, and anything
    else reinterpreted as those does not fail - it silently comes out twice or
    half as wide, a surface of noise.
    """
    if bits == 8 * _ELEVATION_SAMPLE_BYTES:
        return None
    return (f"The elevation map {os.path.basename(filepath)} has {bits}-bit samples, "
            f"but it is read as a LOLA LDEM, whose heights are signed 16-bit numbers.\n"
            f"Choose an LDEM product, such as the default map.")


def _elevation_header(filepath: str) -> Optional[tuple[int, int, Optional[int]]]:
    """
    The map's height, width and bits per sample, read from its TIFF header alone
    - milliseconds, where reading the map itself takes about a minute - or None
    when the header cannot be read. The bits are None when the header does not
    say.

    Pillow refuses to open anything past its decompression-bomb limit, which the
    4.2 gigapixel LDEM is far beyond. The limit guards against decoding, and only
    the header is read here, so it is lifted for this one call and put back.
    The bits come from the TIFF tag rather than from Pillow's mode, which calls
    signed 16-bit samples and 32-bit ones by the same name.
    """
    limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None
    try:
        with Image.open(filepath) as image:
            width, height = image.size
            bits = getattr(image, "tag_v2", {}).get(258)      # BitsPerSample
        if isinstance(bits, tuple):
            bits = bits[0] if bits else None
        return height, width, bits
    except Exception:
        return None
    finally:
        Image.MAX_IMAGE_PIXELS = limit


def elevation_map_problem(filepath: str, downscale: int,
                          expected_shape: Optional[tuple[int, int]] = None) -> Optional[str]:
    """
    Why this elevation map cannot be used at this downscale, or None.

    Asked before the renderer starts, so a map that cannot be read as heights,
    or a factor that cannot divide it, is reported at once rather than after the
    minute it takes to read it. A map not on disk is judged by expected_shape
    where the caller knows it - the default one's size is fixed - and otherwise
    passed, for the load to find out.

    A map already cached at this downscale is fine without looking: it was read
    and divided once, and its source may not be there any more.
    """
    if is_turned_map(filepath):
        return _turned_map_problem(filepath, downscale)
    if downscale_cache_available(filepath, downscale):
        return None
    if os.path.isfile(filepath):
        header = _elevation_header(filepath)
        if header is None:
            return None
        height, width, bits = header
        if bits is not None:
            problem = _format_message(filepath, bits)
            if problem is not None:
                return problem
    elif expected_shape is not None:
        height, width = expected_shape
    else:
        return None
    return _downscale_message(height, width, downscale)


# Rows converted at a time when the full-size map is built (see
# _build_full_size_cache), as for the color texture: large enough that the
# per-band overhead is lost in the work, small enough to stay out of the way.
_ELEVATION_BLOCK_ROWS = 1024


def _build_full_size_cache(elev_src: np.ndarray, scale: float,
                           cache_base: str, fingerprint: dict) -> Optional[tuple[np.ndarray, float]]:
    """
    Write the undownscaled map to its cache a band of rows at a time and hand it
    back memory-mapped, rather than built in RAM.

    Written this way for memory: at downscale 1 the float32 map is twice the
    size of the source - about 16 GB against 8 GB for the 46080 x 92160 LDEM -
    and holding both at once needs some 24 GB of RAM, which puts the map out of
    reach of machines that could otherwise render it. Here only the source and
    one band are ever resident, and the renderer reads the rest from the file as
    it uploads it.

    Returns None when the file cannot be written - no room for it, or nowhere to
    put it - for the caller to fall back to building the map in memory.
    """
    height, width = elev_src.shape
    path = cache_base + ".npy"
    needed = height * width * 4
    # Asked before anything is written: open_memmap only reserves the space
    # lazily on some file systems, so without this the failure would arrive a
    # band at a time, after minutes of work
    free = free_space(path)
    if free < needed * 1.02:
        print(f"Not enough disk space for {path} "
              f"({needed / (1024**3):.2f} GB needed, {free / (1024**3):.2f} GB free)")
        return None

    print(f"  Building {path} ({needed / (1024**3):.2f} GB on disk), "
          f"{_ELEVATION_BLOCK_ROWS} rows at a time")
    try:
        _forget_cache(cache_base)
        elevation = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                              shape=(height, width))
    except Exception as e:
        print(f"Warning: could not write {path}: {e}")
        return None

    low, peak = np.inf, -np.inf
    for y in range(0, height, _ELEVATION_BLOCK_ROWS):
        band = elevation[y:y + _ELEVATION_BLOCK_ROWS]
        band[:] = elev_src[y:y + _ELEVATION_BLOCK_ROWS].astype(np.float32)
        band *= scale
        band += 1.0
        low = min(low, float(band.min()))
        peak = max(peak, float(band.max()))

    print(f"  Dimensions: {elevation.shape}")
    print("  Relief range: {:.0f} m to {:+.0f} m relative to the 1737.4 km reference radius".format(
        (low - 1.0) * MOON_REFERENCE_RADIUS_M, (peak - 1.0) * MOON_REFERENCE_RADIUS_M))

    # Keep the surface inside the bounding sphere: highest peak = exactly 1.0
    radius_scale = peak
    for y in range(0, height, _ELEVATION_BLOCK_ROWS):
        elevation[y:y + _ELEVATION_BLOCK_ROWS] /= radius_scale
    elevation.flush()
    del elevation                       # reopened read-only below

    try:
        with open(cache_base + ".json", "w", encoding="utf-8") as f:
            json.dump({**fingerprint, "radius_scale": radius_scale}, f)
        print(f"  Cached to {path} for faster next start")
    except Exception as e:
        # The map is built and usable; only the next start pays, rebuilding it
        print(f"Warning: could not write {cache_base}.json: {e}")

    return np.load(path, mmap_mode="r"), radius_scale


def load_elevation_data(filepath: str, downscale: int) -> tuple[np.ndarray, float]:
    """
    Load and process the Moon elevation data (LOLA LDEM TIFF).

    Parameters
    ----------
    filepath : str
        Path to the elevation TIFF file
    downscale : int
        Downscale factor (2-3 recommended for most GPUs)

    Returns
    -------
    tuple[np.ndarray, float]
        Elevation as displacement factors using the physical LDEM value scale of
        0.5 m per unit, so the relief amplitude is exact, and the radius scale
        needed to convert the factors back to physical elevation. The factors are
        normalized so that the highest peak is exactly 1.0: the displaced surface
        must not extend beyond the geometry bounding sphere, otherwise ray
        intersection tests miss the terrain (light leaks onto the night side).
    """
    print(f"Loading elevation data from {filepath}...")

    # Disk cache of the processed result, left in its file and paged in as it is
    # read, at every downscale. The undownscaled map has to be: at ~16 GB it is
    # bigger than the RAM of machines that can still render it (see
    # _build_full_size_cache). The others need not be, but are for the same
    # reason in smaller measure. After the upload to the GPU all the renderer
    # reads of the map is a height here and a small area there, while a copy
    # loaded whole stayed in RAM for the session: at downscale 2 the process
    # held 8.8 GB, against 4.8 GB with the map left in its file, the start just
    # as quick - the paging in moves from np.load to the upload.
    cache_base = f"{filepath}.ds{downscale}"
    fingerprint = _cache_fingerprint(filepath, downscale=downscale)
    with _fits_in_memory("the elevation map", ELEVATION_DOWNSCALE_REMEDY):
        elevation, meta = _load_cache(cache_base, fingerprint, "r")
    if elevation is not None:
        print(f"  Loaded from cache: {cache_base}.npy, dimensions {elevation.shape}")
        return elevation, float(meta["radius_scale"])

    if not os.path.isfile(filepath):
        raise FileNotFoundError(
            f"Elevation file not found: {filepath}, and no cache of it downscaled by "
            f"{downscale} beside it. Restore the file, or start with a downscale one "
            f"has already been cached for.")

    with _fits_in_memory("the elevation map", ELEVATION_DOWNSCALE_REMEDY):
        elev_src = read_image(filepath)

        if elev_src is None:
            raise ValueError(f"Failed to read elevation file: {filepath}")

        print(f"  Original dimensions: {elev_src.shape}")
        print(f"  Size: {elev_src.nbytes / (1024**3):.2f} GB")

        # Refused before the renderer starts where the header says so (see
        # elevation_map_problem); checked again on the samples themselves, as
        # reinterpreting anything but 16-bit ones would not fail - it would
        # silently make the map twice or half as wide
        message = _format_message(filepath, elev_src.dtype.itemsize * 8)
        if message is not None:
            raise ValueError(message)

        # Reinterpret as signed 16-bit - read_image hands an LDEM back unsigned -
        # and convert to displacement factor of the radius
        elev_src.dtype = np.int16
        scale = LDEM_METERS_PER_UNIT / MOON_REFERENCE_RADIUS_M

        if downscale == 1:
            built = _build_full_size_cache(elev_src, scale, cache_base, fingerprint)
            if built is not None:
                return built            # already scaled and normalized, on disk
            elevation = elev_src.astype(np.float32)
        else:
            message = _downscale_message(elev_src.shape[0], elev_src.shape[1], downscale)
            if message is not None:
                raise ValueError(message)
            # Downscale by averaging
            h = elev_src.shape[0] // downscale
            w = elev_src.shape[1] // downscale
            elevation = elev_src.reshape(1, h, downscale, w, downscale).mean(
                4, dtype=np.float32).mean(2, dtype=np.float32).reshape(h, w)

        # Scaled in place, not a copy
        elevation *= scale            

    # Release source memory
    elev_src = None

    elevation += 1.0

    print(f"  Downscaled dimensions: {elevation.shape}")
    print(f"  Downscaled size: {elevation.nbytes / (1024**3):.2f} GB")
    print("  Relief range: {:.0f} m to {:+.0f} m relative to the 1737.4 km reference radius".format(
        (elevation.min() - 1.0) * MOON_REFERENCE_RADIUS_M,
        (elevation.max() - 1.0) * MOON_REFERENCE_RADIUS_M))

    # Keep the surface inside the bounding sphere: highest peak = exactly 1.0
    radius_scale = float(elevation.max())
    elevation /= radius_scale

    if downscale > 1:
        _save_cache(cache_base, elevation, {**fingerprint, "radius_scale": radius_scale})
        # Taken back from the file just written, so the first run holds no more
        # than the later ones; kept as built if it could not be written
        cached, _ = _load_cache(cache_base, fingerprint, "r")
        if cached is not None:
            elevation = cached

    return elevation, radius_scale


class TurnedMap(NamedTuple):
    """
    A ready-made elevation map whose pole stands at a place of interest.

    PlotOptiX stretches one height map over the whole Moon, so a piece of a
    finer map cannot be laid on its own area. But a map's samples crowd together
    towards its pole, and the map can be turned to have its pole anywhere: with
    the pole beside Archimedes the ground around it is drawn from samples as
    fine as the Kaguya survey's, and the rest of the Moon is still there. The
    color map goes over the same surface, so it is turned the same way as it is
    loaded (see _turn_color).

    Only the picture is drawn from it. Everything that looks a height up by its
    latitude and longitude reads the ordinary map named in `heights`.
    """
    elevation: str              # .npy of displacement factors, as load_elevation_data makes them
    heights: str                # the ordinary elevation map heights are read from
    heights_downscale: int
    pole_lat: float
    pole_lon: float
    radius_scale: float

    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Unit vectors, in the Moon's own frame, to the map's pole and to its zero
        longitude, which lies due south of the pole. In that frame +Z is the
        Moon's north, -Y its zero longitude and +X its east.
        """
        def direction(lat, lon):
            lat, lon = math.radians(lat), math.radians(lon)
            return np.array([math.cos(lat) * math.sin(lon),
                             -math.cos(lat) * math.cos(lon),
                             math.sin(lat)])
        return (direction(self.pole_lat, self.pole_lon),
                direction(self.pole_lat - 90.0, self.pole_lon))


def is_turned_map(filepath: str) -> bool:
    """Whether this elevation file is a TurnedMap: an .npy, where a survey map is a TIFF."""
    return filepath.lower().endswith(".npy")


def read_turned_map(filepath: str) -> TurnedMap:
    """
    Describe a turned map from the .json beside it, without reading the map.
    The files it names are in the same folder. Raises OSError, ValueError or
    KeyError when that .json is not there or does not describe one.
    """
    folder = os.path.dirname(os.path.abspath(filepath))
    with open(os.path.splitext(filepath)[0] + ".json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return TurnedMap(elevation=filepath,
                     heights=os.path.join(folder, meta["heights"]),
                     heights_downscale=int(meta["heights_downscale"]),
                     pole_lat=float(meta["pole_lat"]),
                     pole_lon=float(meta["pole_lon"]),
                     radius_scale=float(meta["radius_scale"]))


def _turned_map_problem(filepath: str, downscale: int) -> Optional[str]:
    """Why a turned map cannot be used, or None (see elevation_map_problem)."""
    name = os.path.basename(filepath)
    if not os.path.isfile(filepath):
        return f"Elevation file not found: {filepath}"
    try:
        turned = read_turned_map(filepath)
    except (OSError, ValueError, KeyError, TypeError) as e:
        return (f"{name} cannot be used as an elevation map: the .json file that "
                f"should describe it is missing or not complete ({e!r}).")
    if downscale != 1:
        return f"{name} is a ready-made map, used as it is.\nSet Elevation downscale (--downscale) to 1."
    if not (os.path.isfile(turned.heights)
            or downscale_cache_available(turned.heights, turned.heights_downscale)):
        return (f"{name} needs the ordinary elevation map to read heights from, "
                f"which was not found: {turned.heights}")
    return None


# Color map downscale factors OpenCV can decode straight to, so the full-size
# image is never allocated. Anything else would mean decoding in full first,
# which is exactly what the factor is there to avoid.
COLOR_DOWNSCALE_FACTORS = (1, 2, 4, 8)

COLOR_DOWNSCALE_REMEDY = "Raise --color-downscale (Color downscale in the launcher)."

_REDUCED_COLOR_FLAGS = {
    2: cv2.IMREAD_REDUCED_COLOR_2,
    4: cv2.IMREAD_REDUCED_COLOR_4,
    8: cv2.IMREAD_REDUCED_COLOR_8,
}


def _cv2_imread(filepath: str, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """
    cv2.imread, for any path.

    OpenCV on Windows opens files through the narrow-character API, so a path
    with a letter outside ASCII - a user folder such as C:\\Users\\Łukasz - comes
    back as None, the map unread though it is right there. Such a path is read
    by Python instead and decoded from memory, which takes the same flags,
    reduced decoding included. That holds the whole compressed file in memory on
    top of the picture, so it is kept to the paths that need it: an ASCII one
    goes the usual way.
    """
    if filepath.isascii():
        return cv2.imread(filepath, flags)
    try:
        encoded = np.fromfile(filepath, dtype=np.uint8)
    except OSError:                 # MemoryError is left to the caller's handling
        return None
    return cv2.imdecode(encoded, flags)

# Albedo range the 0-255 source is mapped onto: dark maria at 0.2, brightest
# highlands at 0.95.
COLOR_ALBEDO_MIN = 0.2
COLOR_ALBEDO_RANGE = 0.75

# Color and star maps are published sRGB-encoded, and the renderer works in
# linear light, so their bytes have to be raised to this before they mean
# anything physical. It is a property of the files, not a setting: it stays 2.2
# whatever gamma the viewer asks for. Tying it to that gamma instead - which is
# what this did until now - made a low --gamma flatten the surface into
# something metallic and lift every faint star, on top of the tone curve it was
# meant to change, and left the gamma keys ([ and ]) unable to reach the same picture, since
# they can only move the tone curve.
SRGB_GAMMA = 2.2

# Rows converted at a time. Large enough that the per-block overhead is lost in
# the noise, small enough that the temporary each channel lookup produces stays
# a few tens of megabytes rather than a copy of the whole image.
_COLOR_BLOCK_ROWS = 1024


def _albedo_lut() -> np.ndarray:
    """
    The whole color pipeline as a 256-entry table.

    Every step - albedo mapping, the sRGB decoding into linear light, and the
    scale back to bytes - is the same function of one 8-bit source value, and
    cv2.imread always hands back 8-bit channels. So the table gives bit-for-bit
    what running the arithmetic over the whole image gave, at 256 elements
    instead of billions (verified equal on the 10k default map and on 374-1062
    Mpx 8- and 16-bit maps).
    """
    lut = np.arange(256, dtype=np.float32)
    lut = COLOR_ALBEDO_MIN + (COLOR_ALBEDO_RANGE / 255) * lut
    lut = np.power(lut, SRGB_GAMMA, dtype=np.float32)
    lut *= 255
    return lut.astype(np.uint8)


def load_color_data(filepath: str, downscale: int = 1,
                    turned: Optional[TurnedMap] = None) -> np.ndarray:
    """
    Load and process the Moon color/albedo data.

    Parameters
    ----------
    filepath : str
        Path to the color TIFF file
    downscale : int
        Decode the map at 1/downscale of its size, one of COLOR_DOWNSCALE_FACTORS.
        Peak memory falls with the square of it, which is what makes maps beyond
        a few hundred megapixels loadable at all.
    turned : TurnedMap, optional
        The elevation map it is to go with, when that is a turned one

    Returns
    -------
    np.ndarray
        Processed color data ready for texturing, RGBA bytes
    """
    print(f"Loading color data from {filepath}...")

    # Disk cache of the decoded, downscaled image (skipped at downscale 1, where
    # it would be larger than the compressed source for little gain). It keeps the
    # decoded source bytes rather than the finished texture, so a source deleted
    # to reclaim its gigabytes stays deleted.
    cache_base = f"{filepath}.ds{downscale}"
    fingerprint = None
    if downscale > 1:
        fingerprint = _cache_fingerprint(filepath, downscale=downscale)
        with _fits_in_memory("the color map", COLOR_DOWNSCALE_REMEDY):
            color_src, _ = _load_cache(cache_base, fingerprint)
        if color_src is not None:
            print(f"  Loaded from cache: {cache_base}.npy, dimensions {color_src.shape}")
            return _moon_texture(color_src if turned is None else _turn_color(color_src, turned))

    if not os.path.isfile(filepath):
        raise FileNotFoundError(
            f"Color file not found: {filepath}, and no cache of it downscaled by "
            f"{downscale} beside it. Restore the file, or start with a color downscale "
            f"one has already been cached for.")

    with _fits_in_memory("the color map", COLOR_DOWNSCALE_REMEDY):
        color_src = _cv2_imread(filepath, _REDUCED_COLOR_FLAGS.get(downscale, cv2.IMREAD_COLOR))

    if color_src is None:
        raise ValueError(f"Failed to read color file: {filepath}")

    print(f"  Dimensions: {color_src.shape}"
          + (f" (decoded at 1/{downscale})" if downscale > 1 else ""))

    if fingerprint is not None:
        _save_cache(cache_base, color_src, fingerprint)

    return _moon_texture(color_src if turned is None else _turn_color(color_src, turned))


# The most a color map turned to go with a TurnedMap may take on the GPU. The
# elevation map alone is 6 GB of an 8 GB card, and at this size the 27360 x 13680
# color map still fits beside it, the star map and the desktop. It is kept
# as tall as it was, which is what holds its detail around the pole, and
# narrowed instead: samples along the rows are closest together there.
_TURNED_COLOR_MAX_BYTES = 450 * 1024**2
_TURNED_COLOR_BLOCK_ROWS = 128
_TURNED_COLOR_THREADS = 8
# cv2.remap takes neither a source nor a result with a side past 16 signed bits
_REMAP_MAX_SIDE = 32766


def _turn_color(color_src: np.ndarray, turned: TurnedMap) -> np.ndarray:
    """
    The decoded color map laid out as the turned elevation map is, so the two
    fall on the same ground: rows run from the turned map's pole, columns round it.
    """
    height, width = color_src.shape[:2]
    if max(height, width) > _REMAP_MAX_SIDE:
        raise MapTooLargeError(
            f"The color map ({width} x {height}) is too large to use with a ready-made "
            f"elevation map.\n{COLOR_DOWNSCALE_REMEDY}")
    out_w = min(height, _TURNED_COLOR_MAX_BYTES // (4 * height))
    print(f"  Turning it to the elevation map's pole: ({height}, {out_w})")
    out = np.empty((height, out_w, 3), dtype=np.uint8)
    north, zero_lon = turned.axes()
    east = np.cross(north, zero_lon)

    def turn(top: int):
        rows = np.arange(top, min(top + _TURNED_COLOR_BLOCK_ROWS, height))
        lat = np.pi / 2 - (rows + 0.5) * np.pi / height
        # Away from the pole a sample spans several of the source's: averaged
        # over them, or fine bright spots would come and go
        across = np.cos(lat).max() * width / out_w
        k = min(max(1, math.ceil(across)), _REMAP_MAX_SIDE // out_w)
        lon = -np.pi + (np.arange(out_w * k) + 0.5) * 2 * np.pi / (out_w * k)
        up, out_from_axis = np.sin(lat)[:, None], np.cos(lat)[:, None]
        x, y, z = (up * north[i] + out_from_axis * (np.cos(lon) * zero_lon[i] + np.sin(lon) * east[i])
                   for i in range(3))
        row = (0.5 - np.arcsin(np.clip(z, -1.0, 1.0)) / np.pi) * height - 0.5
        col = (np.arctan2(x, -y) / (2 * np.pi) + 0.5) * width - 0.5
        band = cv2.remap(color_src, col.astype(np.float32),
                         np.clip(row, 0, height - 1).astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        if k > 1:
            band = cv2.resize(band, (out_w, len(rows)), interpolation=cv2.INTER_AREA)
        out[rows[0]:rows[-1] + 1] = band

    with _fits_in_memory("the color map", COLOR_DOWNSCALE_REMEDY):
        with ThreadPoolExecutor(_TURNED_COLOR_THREADS) as pool:
            list(pool.map(turn, range(0, height, _TURNED_COLOR_BLOCK_ROWS)))
    # The texture wraps from its first row to its last, which lies at the
    # opposite end of the Moon: made the same, nothing of it shows at the pole
    out[0] = out[-1] = out[0].mean(axis=0)
    return out


def _moon_texture(color_src: np.ndarray) -> np.ndarray:
    """
    Turn the decoded BGR bytes into the RGBA texture, a band of rows at a time.

    Written this way for memory: the straightforward whole-image form went
    through several float32 copies of three and four channels, peaking at about
    ten times the size of the finished texture and putting large color maps out
    of reach. Here only the source and the result are ever live.
    """
    lut = _albedo_lut()
    height, width = color_src.shape[:2]
    with _fits_in_memory("the color map texture", COLOR_DOWNSCALE_REMEDY):
        color_data = np.empty((height, width, 4), dtype=np.uint8)

    for y in range(0, height, _COLOR_BLOCK_ROWS):
        block = color_src[y:y + _COLOR_BLOCK_ROWS]
        texture = color_data[y:y + _COLOR_BLOCK_ROWS]
        texture[..., 0] = lut[block[..., 2]]    # source is BGR, texture is RGBA
        texture[..., 1] = lut[block[..., 1]]
        texture[..., 2] = lut[block[..., 0]]
        texture[..., 3] = 255                   # opaque

    print(f"  Texture size: {color_data.nbytes / (1024**3):.2f} GB")

    return color_data


def load_starmap(filepath: str, target_width: int) -> Optional[np.ndarray]:
    """
    Load and process the star map for background.
    
    Parameters
    ----------
    filepath : str
        Path to the star map TIFF file
    target_width : int
        Target width for downscaling (to save memory)
        
    Returns
    -------
    np.ndarray or None
        Processed star map, or None if file not found
    """
    # Disk cache of the processed result, keyed by the target width
    # (screen-dependent), so the 16k source is decoded and resized only once.
    # Tried before the source is looked for, so that a source deleted to reclaim
    # its megabytes keeps the sky it was cached into (see _cache_fingerprint).
    cache_base = f"{filepath}.w{target_width}"
    fingerprint = _cache_fingerprint(filepath, target_width=target_width)
    try:
        star_map, _ = _load_cache(cache_base, fingerprint)
        if star_map is not None:
            print(f"Loaded star map from cache: {cache_base}.npy, dimensions {star_map.shape}")
            return star_map

        print(f"Loading star map from {filepath}...")
        star_src = _cv2_imread(filepath)
        if star_src is None:
            print(f"Failed to read star map: {filepath}")
            return None
        
        # Downscale first, while the map is still bytes, and only then convert
        # it: a float32 copy of the whole 16k map is four times the decoded
        # bytes - some 3 GB - and this is the peak that decides whether the sky
        # can be prepared at all. Shrinking first leaves the float copy the size
        # of the result instead. Interpolating in bytes rounds the values it
        # makes up to 8 bits, which the sky it comes from is anyway, and the
        # overshoot cubic interpolation produces is clamped by OpenCV where it
        # used to be clipped afterwards.
        if target_width < star_src.shape[1]:
            target_height = int(star_src.shape[0] * target_width / star_src.shape[1])
            star_src = cv2.resize(star_src, (target_width, target_height),
                                  interpolation=cv2.INTER_CUBIC)

        # Convert BGR to RGB and normalize
        star_map = star_src[..., ::-1].astype(np.float32)
        star_map *= 1 / 255
    except (MemoryError, cv2.error) as e:
        if not _is_out_of_memory(e):
            raise
        # Background decoration only: a starless sky beats not starting at all
        print(f"Not enough memory to prepare the star map: {e}".rstrip())
        print("Starting without the star map.")
        return None

    print(f"  Dimensions: {star_map.shape}")

    _save_cache(cache_base, star_map, fingerprint)

    return star_map