import math
import unicodedata

import numpy as np
from typing import Callable, NamedTuple, Optional

from moonrtx.shared_types import GeometryType, MoonFeature, MoonLabel


LABEL_CHAR_SCALE = 0.12
PIN_DIGIT_SCALE = 0.2
GRID_DIGIT_SCALE = 0.125
# Between a feature's rim and the tip of its spot label's arrow, as a share of
# the lettering's height
SPOT_LABEL_GAP = 0.2
# From a linear feature to the middle of the lettering written along it, as a
# share of the lettering's height: half of it, and a gap. Written on the line
# itself the name would hide the rille or the scarp it names
ALONG_LABEL_SIDE = 0.9

# How far lettering floats above the ground, as a share of the Moon's radius.
# The strokes are tubes up to 0.012 thick (GRID_LABEL_RADIUS), so the centre line
# is lifted by about that much and the tube rests on the surface instead of
# sinking into it. Any higher and the lettering parallaxes against the ground
# when the view is tilted or Ctrl+arrow turns the globe.
LABEL_LIFT = 0.0015

# A glyph is laid out in the tangent plane of the sphere, its own x axis running
# east and its own z axis running north, so the lettering follows the graticule.
# Which way round it is written is decided by two mirrors, and the mirrors depend
# on where the glyph sits: the graticule converges towards the poles and turns
# with the Moon, so east and north do not point the same way on screen for every
# label. A FlipsAt callable answers, for one (lat, lon), how the glyph there has
# to be mirrored: (flip_horizontal, flip_vertical). Lettering given a direction
# of its own to run in, instead of east, is asked about with that direction.
FlipsAt = Callable[..., tuple[bool, bool]]


def no_flips(lat: float, lon: float, direction: Optional[float] = None) -> tuple[bool, bool]:
    """Default glyph mirroring - none - for callers with no view to orient to."""
    return False, False


def merge_segments_to_graph(polylines: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """
    Merge polylines (arrays of consecutive points, 2-point segments included)
    into a single vertex array and edge index array for one PlotOptiX graph
    geometry, replacing one geometry object per line/segment.

    Returns
    -------
    tuple
        (pos, edges): vertices with shape (n, 3) and edge index doublets
        with shape (m, 2)
    """
    pos = np.concatenate(polylines, axis=0)
    edges = []
    offset = 0
    for line in polylines:
        idx = np.arange(offset, offset + line.shape[0], dtype=np.int32)
        edges.append(np.column_stack((idx[:-1], idx[1:])))
        offset += line.shape[0]
    return pos, np.concatenate(edges, axis=0)


class MoonGrid(NamedTuple):
    lat_lines: list[np.ndarray]
    lon_lines: list[np.ndarray]
    lat_labels: list[list[np.ndarray]]
    lat_label_values: list[int]
    lon_labels: list[list[np.ndarray]]
    lon_label_values: list[int]
    N: list[np.ndarray]


def _strokes(*polylines: list[tuple[float, float]]) -> list[tuple]:
    """Turn polylines (lists of consecutive points) into 2-point segments."""
    return [(p1, p2) for line in polylines for p1, p2 in zip(line[:-1], line[1:])]


# Letter shapes normalized to scale=1 (w=0.3, h=0.5). Scaled on access in create_digit_segments.
# Round letters use chamfered corners instead of square ones, so they read as curves.
_LETTER_SEGMENTS_NORMALIZED: dict[str, list[tuple]] = {
    'A': _strokes([(-0.3, -0.5), (0.0, 0.5), (0.3, -0.5)],
                  [(-0.18, -0.2), (0.18, -0.2)]),
    # Upper bowl slightly narrower than the lower one, as in a typeset B
    'B': _strokes([(-0.3, -0.5), (-0.3, 0.5), (0.12, 0.5), (0.27, 0.38), (0.27, 0.12), (0.12, 0.0), (-0.3, 0.0)],
                  [(-0.3, -0.5), (0.15, -0.5), (0.3, -0.38), (0.3, -0.12), (0.15, 0.0), (0.12, 0.0)]),
    'C': _strokes([(0.3, 0.32), (0.12, 0.5), (-0.12, 0.5), (-0.3, 0.3), (-0.3, -0.3),
                   (-0.12, -0.5), (0.12, -0.5), (0.3, -0.32)]),
    'D': _strokes([(-0.3, -0.5), (-0.3, 0.5), (0.12, 0.5), (0.3, 0.32), (0.3, -0.32), (0.12, -0.5), (-0.3, -0.5)]),
    'E': _strokes([(0.3, 0.5), (-0.3, 0.5), (-0.3, -0.5), (0.3, -0.5)],
                  [(-0.3, 0.0), (0.15, 0.0)]),
    'F': _strokes([(0.3, 0.5), (-0.3, 0.5), (-0.3, -0.5)],
                  [(-0.3, 0.0), (0.15, 0.0)]),
    'G': _strokes([(0.3, 0.32), (0.12, 0.5), (-0.12, 0.5), (-0.3, 0.3), (-0.3, -0.3),
                   (-0.12, -0.5), (0.12, -0.5), (0.3, -0.32), (0.3, -0.02), (0.02, -0.02)]),
    'H': _strokes([(-0.3, -0.5), (-0.3, 0.5)],
                  [(0.3, -0.5), (0.3, 0.5)],
                  [(-0.3, 0.0), (0.3, 0.0)]),
    'I': _strokes([(-0.15, 0.5), (0.15, 0.5)],
                  [(0.0, 0.5), (0.0, -0.5)],
                  [(-0.15, -0.5), (0.15, -0.5)]),
    'J': _strokes([(0.2, 0.5), (0.2, -0.3), (0.05, -0.5), (-0.15, -0.5), (-0.28, -0.3)]),
    'K': _strokes([(-0.3, -0.5), (-0.3, 0.5)],
                  [(0.3, 0.5), (-0.3, -0.05), (0.3, -0.5)]),
    'L': _strokes([(-0.3, 0.5), (-0.3, -0.5), (0.3, -0.5)]),
    'M': _strokes([(-0.3, -0.5), (-0.3, 0.5), (0.0, -0.05), (0.3, 0.5), (0.3, -0.5)]),
    'O': _strokes([(-0.3, 0.3), (-0.12, 0.5), (0.12, 0.5), (0.3, 0.3), (0.3, -0.3),
                   (0.12, -0.5), (-0.12, -0.5), (-0.3, -0.3), (-0.3, 0.3)]),
    'P': _strokes([(-0.3, -0.5), (-0.3, 0.5), (0.12, 0.5), (0.28, 0.35), (0.28, 0.1), (0.12, -0.05), (-0.3, -0.05)]),
    'Q': _strokes([(-0.3, 0.3), (-0.12, 0.5), (0.12, 0.5), (0.3, 0.3), (0.3, -0.3),
                   (0.12, -0.5), (-0.12, -0.5), (-0.3, -0.3), (-0.3, 0.3)],
                  [(0.05, -0.2), (0.3, -0.5)]),
    'R': _strokes([(-0.3, -0.5), (-0.3, 0.5), (0.12, 0.5), (0.28, 0.35), (0.28, 0.1), (0.12, -0.05), (-0.3, -0.05)],
                  [(0.0, -0.05), (0.3, -0.5)]),
    'S': _strokes([(0.3, 0.33), (0.15, 0.5), (-0.12, 0.5), (-0.3, 0.33), (-0.3, 0.15), (-0.12, 0.0),
                   (0.12, 0.0), (0.3, -0.15), (0.3, -0.33), (0.12, -0.5), (-0.15, -0.5), (-0.3, -0.33)]),
    'T': _strokes([(-0.3, 0.5), (0.3, 0.5)],
                  [(0.0, 0.5), (0.0, -0.5)]),
    'U': _strokes([(-0.3, 0.5), (-0.3, -0.3), (-0.12, -0.5), (0.12, -0.5), (0.3, -0.3), (0.3, 0.5)]),
    'V': _strokes([(-0.3, 0.5), (0.0, -0.5), (0.3, 0.5)]),
    'W': _strokes([(-0.3, 0.5), (-0.15, -0.5), (0.0, 0.1), (0.15, -0.5), (0.3, 0.5)]),
    'X': _strokes([(-0.3, 0.5), (0.3, -0.5)],
                  [(-0.3, -0.5), (0.3, 0.5)]),
    'Y': _strokes([(-0.3, 0.5), (0.0, 0.0), (0.3, 0.5)],
                  [(0.0, 0.0), (0.0, -0.5)]),
    'Z': _strokes([(-0.3, 0.5), (0.3, 0.5), (-0.3, -0.5), (0.3, -0.5)]),
    ' ': [],
    "'": _strokes([(0.0, 0.5), (0.0, 0.25)]),
    '>': _strokes([(-0.3, 0.2), (0.3, 0.0), (-0.3, -0.2)]),
    '<': _strokes([(0.3, 0.2), (-0.3, 0.0), (0.3, -0.2)]),
}

# Digits and the minus sign, in the same box and style as the letters (w=0.3, h=0.5).
_LETTER_SEGMENTS_NORMALIZED.update({
    '0': _strokes([(-0.3, 0.3), (-0.12, 0.5), (0.12, 0.5), (0.3, 0.3), (0.3, -0.3),
                   (0.12, -0.5), (-0.12, -0.5), (-0.3, -0.3), (-0.3, 0.3)]),
    # Flag and a short base, so it is not mistaken for a stray bar
    '1': _strokes([(-0.15, 0.3), (0.05, 0.5), (0.05, -0.5)],
                  [(-0.2, -0.5), (0.2, -0.5)]),
    '2': _strokes([(-0.3, 0.3), (-0.12, 0.5), (0.12, 0.5), (0.3, 0.3), (0.3, 0.1),
                   (-0.3, -0.5), (0.3, -0.5)]),
    '3': _strokes([(-0.3, 0.35), (-0.12, 0.5), (0.12, 0.5), (0.3, 0.33), (0.3, 0.15),
                   (0.12, 0.0), (-0.1, 0.0)],
                  [(0.12, 0.0), (0.3, -0.15), (0.3, -0.33), (0.12, -0.5),
                   (-0.12, -0.5), (-0.3, -0.35)]),
    '4': _strokes([(0.15, -0.5), (0.15, 0.5), (-0.3, -0.2), (0.3, -0.2)]),
    '5': _strokes([(0.3, 0.5), (-0.3, 0.5), (-0.3, 0.05), (0.1, 0.1), (0.3, -0.08),
                   (0.3, -0.33), (0.12, -0.5), (-0.12, -0.5), (-0.3, -0.35)]),
    '6': _strokes([(0.28, 0.4), (0.1, 0.5), (-0.12, 0.5), (-0.3, 0.3), (-0.3, -0.3),
                   (-0.12, -0.5), (0.12, -0.5), (0.3, -0.3), (0.3, -0.08),
                   (0.12, 0.1), (-0.12, 0.1), (-0.3, -0.08)]),
    '7': _strokes([(-0.3, 0.5), (0.3, 0.5), (-0.05, -0.5)]),
    # Upper loop slightly narrower than the lower one
    '8': _strokes([(-0.25, 0.33), (-0.1, 0.5), (0.1, 0.5), (0.25, 0.33), (0.25, 0.17),
                   (0.1, 0.0), (-0.1, 0.0), (-0.25, 0.17), (-0.25, 0.33)],
                  [(-0.1, 0.0), (-0.3, -0.15), (-0.3, -0.35), (-0.12, -0.5),
                   (0.12, -0.5), (0.3, -0.35), (0.3, -0.15), (0.1, 0.0)]),
    '9': _strokes([(-0.28, -0.4), (-0.1, -0.5), (0.12, -0.5), (0.3, -0.3), (0.3, 0.3),
                   (0.12, 0.5), (-0.12, 0.5), (-0.3, 0.3), (-0.3, 0.08),
                   (-0.12, -0.1), (0.12, -0.1), (0.3, 0.08)]),
    '-': _strokes([(-0.3, 0.0), (0.3, 0.0)]),
})


def create_digit_segments(digit: str, scale: float = 0.1) -> list:
    """
    Create line segments for a letter, digit or sign.

    Returns list of (start, end) tuples in local 2D coordinates,
    where the glyph is centered at origin, width ~0.6*scale, height ~1.0*scale.
    """
    w = 0.3 * scale  # half width
    h = 0.5 * scale  # half height

    # A letter with an accent - the Ö of Zöllner, the É of Gyldén - has no
    # strokes of its own here, and was drawn as a gap; it is drawn as the letter
    # under the accent instead, the name otherwise reading "Z LLNER"
    if digit not in _LETTER_SEGMENTS_NORMALIZED and digit != 'N':
        plain = "".join(c for c in unicodedata.normalize("NFKD", digit)
                        if not unicodedata.combining(c))
        if len(plain) == 1:
            digit = plain

    # Handle letter N specially (diagonal stroke)
    if digit == 'N':
        return [
            ((-w, -h), (-w, h)),   # left vertical
            ((-w, h), (w, -h)),    # diagonal
            ((w, -h), (w, h)),     # right vertical
        ]

    segs = _LETTER_SEGMENTS_NORMALIZED.get(digit)
    if segs is None:
        return []
    return [((x1 * scale, y1 * scale), (x2 * scale, y2 * scale)) for (x1, y1), (x2, y2) in segs]


def create_single_digit_on_sphere(digit: int,
                                   lat: float, lon: float,
                                   moon_radius: float,
                                   offset: float = 0.0,
                                   digit_scale: float = PIN_DIGIT_SCALE,
                                   flip_horizontal: bool = False,
                                   flip_vertical: bool = False) -> list:
    """
    Create 3D line segments for a single digit (1-9) positioned on the Moon sphere.

    Parameters
    ----------
    digit : int
        The digit to display (1-9)
    lat, lon : float
        Selenographic coordinates in degrees
    moon_radius : float
        Radius of the Moon
    offset : float
        Height above surface (fraction of radius)
    digit_scale : float
        Size of digit
    flip_horizontal : bool
        If True, mirror digit horizontally
    flip_vertical : bool
        If True, mirror digit vertically

    Returns
    -------
    list
        List of numpy arrays, each containing points for one line segment
    """
    r = moon_radius * (1 + offset + LABEL_LIFT)  # Slightly above grid lines

    # Calculate offsets to position the left-bottom corner at the given lat/lon
    # In create_digit_segments: w = 0.3 * scale (half width), h = 0.5 * scale (half height)
    # Digit ranges from -w to +w horizontally and -h to +h vertically
    # To put left-bottom corner at origin, shift by +w (right) and +h (up)
    w = 0.3 * digit_scale  # half width
    h = 0.5 * digit_scale  # half height

    lon_scale = (r * math.cos(math.radians(lat))) if abs(lat) < 89 else None

    all_segments = []
    digit_segs = create_digit_segments(str(digit), digit_scale)

    for (p1_local, p2_local) in digit_segs:
        points_3d = []
        for p_local in [p1_local, p2_local]:
            lx, lz = p_local

            # Apply flips in local 2D space before positioning
            if flip_horizontal:
                lx = -lx  # Mirror around center
            if flip_vertical:
                lz = -lz  # Mirror around center

            # Shift so left-bottom corner is at origin (or right-bottom if flipped)
            lx += w
            lz += h

            lat_offset = math.degrees(lz / r)
            lon_offset = math.degrees(lx / lon_scale) if lon_scale is not None else 0.0

            new_lat = lat + lat_offset
            new_lon = lon + lon_offset

            lat_rad = math.radians(new_lat)
            lon_rad = math.radians(new_lon)
            cos_new_lat = math.cos(lat_rad)

            x = r * cos_new_lat * math.sin(lon_rad)
            y = -r * cos_new_lat * math.cos(lon_rad)
            z = r * math.sin(lat_rad)

            points_3d.append([x, y, z])

        all_segments.append(np.array(points_3d))

    return all_segments


def create_number_on_sphere(number: int,
                            lat: float, lon: float,
                            moon_radius: float,
                            offset: float,
                            digit_scale: float = 0.3,
                            spacing: float = 0.25,
                            flip_horizontal: bool = False,
                            flip_vertical: bool = False) -> list:
    """
    Create 3D line segments for a number positioned on the Moon sphere.

    Parameters
    ----------
    number : int
        The number to display (can be negative)
    lat, lon : float
        Selenographic coordinates in degrees
    moon_radius : float
        Radius of the Moon
    offset : float
        Height above surface (fraction of radius)
    digit_scale : float
        Size of digits
    spacing : float
        Spacing between digits (as fraction of scale)
    flip_horizontal : bool
        If True, flip digits horizontally (mirror left-right)
    flip_vertical : bool
        If True, flip digits vertically (upside down)

    Returns
    -------
    list
        List of numpy arrays, each containing points for one line segment
    """
    r = moon_radius * (1 + offset + LABEL_LIFT)  # Slightly above grid lines

    num_str = str(number)
    num_digits = len(num_str)
    total_width = num_digits * digit_scale * (1 + spacing) - digit_scale * spacing

    lon_scale = (r * math.cos(math.radians(lat))) if abs(lat) < 89 else None

    all_segments = []

    # Position for each digit
    # If horizontally flipped, reverse the digit order
    digit_indices = range(num_digits)
    if flip_horizontal:
        digit_indices = list(reversed(digit_indices))

    for i, digit_idx in enumerate(digit_indices):
        digit = num_str[digit_idx]
        # Local x offset for this digit (centered)
        local_x = -total_width/2 + i * digit_scale * (1 + spacing) + digit_scale * 0.5

        # Get segments for this digit
        digit_segs = create_digit_segments(digit, digit_scale)

        for (p1_local, p2_local) in digit_segs:
            # Transform local 2D to 3D on sphere surface
            # Local coordinates: x = along latitude, z = up (along meridian)
            points_3d = []
            for p_local in [p1_local, p2_local]:
                lx, lz = p_local

                # Apply flipping to the digit shape in local 2D coords
                if flip_horizontal:
                    lx = -lx
                if flip_vertical:
                    lz = -lz

                lx += local_x  # Apply digit offset

                # Convert local offset to lat/lon offset
                # Approximate: at this latitude, 1 unit of local x = some degrees of longitude
                # and 1 unit of local z = some degrees of latitude
                lat_offset = math.degrees(lz / r)
                lon_offset = math.degrees(lx / lon_scale) if lon_scale is not None else 0.0

                new_lat = lat + lat_offset
                new_lon = lon + lon_offset

                # Convert to 3D
                lat_rad = math.radians(new_lat)
                lon_rad = math.radians(new_lon)
                cos_new_lat = math.cos(lat_rad)

                x = r * cos_new_lat * math.sin(lon_rad)
                y = -r * cos_new_lat * math.cos(lon_rad)
                z = r * math.sin(lat_rad)

                points_3d.append([x, y, z])

            all_segments.append(np.array(points_3d))

    return all_segments


def create_text_on_sphere(text: str,
                          lat: float, lon: float,
                          moon_radius: float,
                          offset: float,
                          char_scale: float = 0.15,
                          spacing: float = 0.15,
                          flip_horizontal: bool = False,
                          flip_vertical: bool = False) -> list:
    """
    Create 3D line segments for text positioned on the Moon sphere.
    Text starts horizontally at the given lon (not centered).

    Parameters
    ----------
    flip_horizontal : bool
        If True, mirror text horizontally (for NSEW, SNEW orientations)
    flip_vertical : bool
        If True, mirror text vertically (for SNEW, SNWE orientations)
    """
    r = moon_radius * (1 + offset + LABEL_LIFT)
    all_segments = []

    char_width = char_scale * (1 + spacing)
    lon_scale = (r * math.cos(math.radians(lat))) if abs(lat) < 89 else None

    # Get text to process (reverse if flipping horizontally)
    display_text = text.upper()
    if flip_horizontal:
        display_text = display_text[::-1]

    for i, char in enumerate(display_text):
        # Local x offset: text starts at lon and grows eastward
        local_x = i * char_width

        char_segs = create_digit_segments(char, char_scale)

        for seg in char_segs:
            if len(seg) != 2:
                continue

            p1_local, p2_local = seg
            points_3d = []

            for p_local in (p1_local, p2_local):
                lx, lz = p_local

                # Apply flips in local 2D space before projection
                # Characters are centered at origin, so mirror by negation
                if flip_horizontal:
                    lx = -lx
                if flip_vertical:
                    lz = -lz

                lx += local_x

                # Convert local offsets to lat/lon offsets
                lat_offset = math.degrees(lz / r)
                lon_offset = math.degrees(lx / lon_scale) if lon_scale is not None else 0.0

                new_lat = lat + lat_offset
                new_lon = lon + lon_offset

                lat_rad = math.radians(new_lat)
                lon_rad = math.radians(new_lon)
                cos_new_lat = math.cos(lat_rad)

                x = r * cos_new_lat * math.sin(lon_rad)
                y = -r * cos_new_lat * math.cos(lon_rad)
                z = r * math.sin(lat_rad)

                points_3d.append([x, y, z])

            all_segments.append(np.array(points_3d))

    return all_segments


def create_centered_text_on_sphere(text: str,
                                   lat: float, lon: float,
                                   moon_radius: float,
                                   offset: float,
                                   char_scale: float = 0.15,
                                   spacing: float = 0.15,
                                   flip_horizontal: bool = False,
                                   flip_vertical: bool = False) -> list:
    """
    Create 3D line segments for text positioned on the Moon sphere.

    Parameters
    ----------
    text : str
        The text to display
    lat, lon : float
        Selenographic coordinates in degrees (center position of text)
    moon_radius : float
        Radius of the Moon
    offset : float
        Height above surface (fraction of radius)
    char_scale : float
        Size of characters
    spacing : float
        Spacing between characters (as fraction of scale)
    flip_horizontal : bool
        If True, mirror text horizontally (for NSEW, SNEW orientations)
    flip_vertical : bool
        If True, mirror text vertically (for SNEW, SNWE orientations)

    Returns
    -------
    list
        List of numpy arrays, each containing points for one line segment
    """
    r = moon_radius * (1 + offset + LABEL_LIFT)  # Slightly above grid lines

    all_segments = []

    # Calculate total width for centering
    char_width = char_scale * (1 + spacing)
    lon_scale = (r * math.cos(math.radians(lat))) if abs(lat) < 89 else None

    # Get text to process (reverse if flipping horizontally)
    display_text = text.upper()
    if flip_horizontal:
        display_text = display_text[::-1]

    num_chars = len(display_text)
    total_width = num_chars * char_width - char_scale * spacing  # subtract last spacing

    for i, char in enumerate(display_text):
        # Local x offset for this character (centered around origin)
        local_x = i * char_width - total_width / 2 + char_width / 2

        # Get segments for this character
        char_segs = create_digit_segments(char, char_scale)

        for seg in char_segs:
            if len(seg) != 2:
                continue
            p1_local, p2_local = seg
            # Transform local 2D to 3D on sphere surface
            # Local coordinates: x = along latitude (positive = east), z = up (along meridian)
            points_3d = []
            for p_local in [p1_local, p2_local]:
                lx, lz = p_local

                # Apply flips in local 2D space before projection
                # Characters are centered at origin, so mirror by negation
                if flip_horizontal:
                    lx = -lx
                if flip_vertical:
                    lz = -lz

                lx += local_x  # Apply character offset (already centered)

                # Convert local offset to lat/lon offset
                lat_offset = math.degrees(lz / r)
                lon_offset = math.degrees(lx / lon_scale) if lon_scale is not None else 0.0

                new_lat = lat + lat_offset
                new_lon = lon + lon_offset

                # Convert to 3D
                lat_rad = math.radians(new_lat)
                lon_rad = math.radians(new_lon)
                cos_new_lat = math.cos(lat_rad)

                x = r * cos_new_lat * math.sin(lon_rad)
                y = -r * cos_new_lat * math.cos(lon_rad)
                z = r * math.sin(lat_rad)

                points_3d.append([x, y, z])

            all_segments.append(np.array(points_3d))

    return all_segments


def lay_along(segments: list[np.ndarray], feature: MoonFeature) -> list[np.ndarray]:
    """
    Lay lettering over a feature whose label is given a direction.

    The lettering is written round the point where the equator meets the zero
    meridian, where east, north and up are the axes themselves; that point is put
    on the feature, and east turned to the feature's direction. So no name is
    distorted by the converging meridians, whichever way it runs.
    """
    lat, lon, course = (math.radians(a) for a in (feature.lat, feature.lon, feature.direction))
    out = np.array([math.cos(lat) * math.sin(lon), -math.cos(lat) * math.cos(lon), math.sin(lat)])
    east = np.array([math.cos(lon), math.sin(lon), 0.0])
    north = np.cross(out, east)
    along = math.sin(course) * east + math.cos(course) * north
    laid = np.stack((along, -out, np.cross(out, along)))    # where x, y and z go
    return [segment @ laid for segment in segments]


def create_directed_standard_label(feature: MoonFeature, moon_radius: float, offset: float,
                                   flips_at: FlipsAt, scale: float) -> MoonLabel:
    """
    The standard label of a feature given a direction: written that way, centred
    on the feature - or, for a linear one, just clear of it on its northern side
    (the western one where it runs due north).
    """
    char_scale = LABEL_CHAR_SCALE * scale
    flip_horizontal, flip_vertical = flips_at(feature.lat, feature.lon, feature.direction)
    aside = ALONG_LABEL_SIDE * char_scale if feature.geometry_type is GeometryType.LINEAR else 0.0
    segments = create_centered_text_on_sphere(
        text=feature.name,
        lat=math.degrees(aside / (moon_radius * (1 + offset + LABEL_LIFT))),
        lon=0.0,
        moon_radius=moon_radius,
        offset=offset,
        char_scale=char_scale,
        spacing=0.1 * scale,
        flip_horizontal=flip_horizontal,
        flip_vertical=flip_vertical
    )
    return MoonLabel(segments=lay_along(segments, feature), anchor_point=(feature.lat, feature.lon))


def create_standard_labels(standard_label_features: list[MoonFeature], moon_radius: float = 10.0, offset: float = 0.0,
                           flips_at: FlipsAt = no_flips,
                           scale: float = 1.0) -> list[MoonLabel]:
    """
    Create standard labels

    The label is centered at the feature's (latitude, longitude) position, and
    runs in the feature's direction where it is given one, east where not.

    Parameters
    ----------
    standard_label_features : list[MoonFeature]
        List of standard label features
    moon_radius : float
        Radius of the Moon sphere
    offset : float
        Height offset above surface
    flips_at : FlipsAt
        How to mirror the glyphs of a label at a given (lat, lon)
    scale : float
        Lettering size against the usual one, for reading the names at a
        magnification the usual size would write them across the screen at

    Returns
    -------
    list
        List of MoonLabel objects.
    """
    standard_labels = []

    for standard_label_feature in standard_label_features:

        if standard_label_feature.direction is not None:
            standard_labels.append(create_directed_standard_label(
                standard_label_feature, moon_radius, offset, flips_at, scale))
            continue

        label_text = standard_label_feature.name
        label_lat = standard_label_feature.lat
        label_lon = standard_label_feature.lon
        flip_horizontal, flip_vertical = flips_at(label_lat, label_lon)
        standard_label_segments = create_centered_text_on_sphere(
            text=label_text,
            lat=label_lat,
            lon=label_lon,
            moon_radius=moon_radius,
            offset=offset,
            char_scale=LABEL_CHAR_SCALE * scale,
            spacing=0.1 * scale,
            flip_horizontal=flip_horizontal,
            flip_vertical=flip_vertical
        )
        standard_label = MoonLabel(segments=standard_label_segments, anchor_point=(label_lat, label_lon))
        standard_labels.append(standard_label)

    return standard_labels


def create_spot_labels(spot_label_features: list[MoonFeature], moon_radius: float = 10.0, offset: float = 0.0,
                       flips_at: FlipsAt = no_flips,
                       scale: float = 1.0) -> list[MoonLabel]:
    """
    Create spot labels

    The label runs in the feature's direction where it is given one, east where
    not. A linear feature given a direction is named along it as a standard label
    is, without an arrow: written clear of it, the name leaves it in sight as it is.

    Parameters
    ----------
    spot_label_features : list[MoonFeature]
        List of spot label features
    moon_radius : float
        Radius of the Moon sphere
    offset : float
        Height offset above surface
    flips_at : FlipsAt
        How to mirror the glyphs of a label at a given (lat, lon)
    scale : float
        Lettering size against the usual one (see create_standard_labels)

    Returns
    -------
    list[MoonLabel]
        List of MoonLabel objects.
    """
    spot_labels = []

    for spot_label_feature in spot_label_features:

        direction = spot_label_feature.direction
        if direction is not None and spot_label_feature.geometry_type is GeometryType.LINEAR:
            spot_labels.append(create_directed_standard_label(
                spot_label_feature, moon_radius, offset, flips_at, scale))
            continue

        if direction is None:
            flip_horizontal, flip_vertical = flips_at(spot_label_feature.lat, spot_label_feature.lon)
            centre_lat, centre_lon = spot_label_feature.lat, spot_label_feature.lon
        else:
            # Written as if the feature lay where the equator meets the zero
            # meridian, and laid over it from there (see lay_along)
            flip_horizontal, flip_vertical = flips_at(
                spot_label_feature.lat, spot_label_feature.lon, direction)
            centre_lat, centre_lon = 0.0, 0.0

        # The label is written eastward from a point east of the feature, so on
        # screen the feature sits off one end of the text: off the left where
        # east runs right, off the right where the glyphs are mirrored and east
        # runs left. The arrow goes on that end and points outward at it. Note
        # that mirroring does not turn the arrow round - it cancels against the
        # mirrored view, which is what keeps the text readable - so the arrow
        # that points right has to be written as one.
        if flip_horizontal:
            label_text = spot_label_feature.name + " >"
        else:
            label_text = "< " + spot_label_feature.name
        label_lat = centre_lat

        char_scale = LABEL_CHAR_SCALE * scale
        text_radius = moon_radius * (1 + offset + LABEL_LIFT)    # as the text is written
        half_glyph = math.degrees(0.3 * char_scale / text_radius)
        gap = math.degrees(SPOT_LABEL_GAP * char_scale / text_radius)
        cos_lat = max(math.cos(math.radians(label_lat)), 0.02)

        if spot_label_feature.geometry_type is GeometryType.CIRCULAR:
            # The tip of the arrow is set just east of the feature's rim: the rim is
            # the feature's angular radius from its centre, the arrow's tip half a
            # glyph west of where the text starts (the glyph is centred there), and
            # between them a gap that goes with the lettering - the same gap beside a
            # quarter-size arrow would read as a miss. All three are lengths across
            # the ground, turned into longitude at the label's latitude as the text
            # itself is written (see create_text_on_sphere). Placed at two angular
            # radii from the centre instead, the arrow stood a full radius out from a
            # large crater on the equator and on top of a small feature or a crater
            # far north or south.
            rim = spot_label_feature.angular_radius
            label_lon = centre_lon + (rim + gap + half_glyph) / cos_lat
        else:
            # No rim to clear: the same gap and half glyph, measured from the
            # feature's centre instead of from its rim.
            label_lon = centre_lon + (gap + half_glyph) / cos_lat

        spot_label_segments = create_text_on_sphere(
            label_text,
            lat=label_lat,
            lon=label_lon,
            moon_radius=moon_radius,
            offset=offset,
            char_scale=LABEL_CHAR_SCALE * scale,
            spacing=0.1 * scale,
            flip_horizontal=flip_horizontal,
            flip_vertical=flip_vertical
        )
        if direction is not None:
            spot_label_segments = lay_along(spot_label_segments, spot_label_feature)
            label_lat, label_lon = spot_label_feature.lat, spot_label_feature.lon
        spot_label = MoonLabel(segments=spot_label_segments, anchor_point=(label_lat, label_lon))
        spot_labels.append(spot_label)

    return spot_labels


def create_grid_labels_for_orientation(
        moon_radius: float,
        lat_step: float,
        lon_step: float,
        offset: float,
        flips_at: FlipsAt = no_flips,
        scale: float = 1.0,
) -> tuple[list[list[np.ndarray]], list[int], list[list[np.ndarray]], list[int]]:
    """
    Create grid labels (lat and lon numbers) with specified orientation.

    Used to regenerate labels when view orientation changes (F5-F8 keys).

    Parameters
    ----------
    moon_radius : float
        Radius of the Moon sphere
    lat_step : float
        Spacing between latitude lines in degrees
    lon_step : float
        Spacing between longitude lines in degrees
    offset : float
        Offset above surface (fraction of radius)
    flips_at : FlipsAt
        How to mirror the digits of a number at a given (lat, lon)
    scale : float
        Number size against the usual one (see create_standard_labels)

    Returns
    -------
    tuple
        (lat_labels, lat_label_values, lon_labels, lon_label_values)
    """
    # Create labels for latitude lines
    #
    # A number is centred on the place it is given, so the gap between it and its
    # own line is that place less half the height of the digits - and the digits
    # shrink with the lettering while a fixed place would not, leaving the smaller
    # numbers stranded. The step off the line is taken with them; where the number
    # sits along the line is not, that being a position rather than a gap.
    lat_labels = []
    lat_label_values = []
    label_longitudes = [0, 90, 180, -90]
    for label_lon in label_longitudes:
        for lat in np.arange(-60, 61, lat_step):
            number_lat, number_lon = lat + 1 * scale, label_lon + lat_step/2 - 1
            flip_horizontal, flip_vertical = flips_at(number_lat, number_lon)
            segments = create_number_on_sphere(
                int(lat), lat=number_lat, lon=number_lon,
                moon_radius=moon_radius, offset=offset,
                digit_scale=GRID_DIGIT_SCALE * scale,
                flip_horizontal=flip_horizontal,
                flip_vertical=flip_vertical
            )
            lat_labels.append(segments)
            lat_label_values.append(int(lat))

    # Create labels for longitude lines
    lon_labels = []
    lon_label_values = []
    for lon in np.arange(0, 360, lon_step):
        display_lon = lon if lon <= 180 else lon - 360
        # The two degrees a negative number is given against the one a positive
        # gets is the width of its minus sign, so it goes with the digits too
        lon_offset = (2 if display_lon < 0 else 1) * scale
        number_lat, number_lon = lat_step/2 - 1, display_lon + lon_offset
        flip_horizontal, flip_vertical = flips_at(number_lat, number_lon)
        segments = create_number_on_sphere(
            int(display_lon), lat=number_lat, lon=number_lon,
            moon_radius=moon_radius, offset=offset,
            digit_scale=GRID_DIGIT_SCALE * scale,
            flip_horizontal=flip_horizontal,
            flip_vertical=flip_vertical
        )
        lon_labels.append(segments)
        lon_label_values.append(int(display_lon))

    return lat_labels, lat_label_values, lon_labels, lon_label_values


def create_moon_grid(moon_radius: float = 10.0,
                     lat_step: float = 15.0,
                     lon_step: float = 15.0,
                     points_per_line: int = 100,
                     offset: float = 0.02,
                     flips_at: FlipsAt = no_flips,
                     scale: float = 1.0) -> MoonGrid:
    """
    Create selenographic coordinate grid lines for the Moon.

    Generates latitude and longitude lines as 3D points on a sphere
    slightly above the Moon's surface (to avoid z-fighting).

    Parameters
    ----------
    moon_radius : float
        Radius of the Moon sphere
    lat_step : float
        Spacing between latitude lines in degrees
    lon_step : float
        Spacing between longitude lines in degrees
    points_per_line : int
        Number of points per line (more = smoother)
    offset : float
        Offset above surface (fraction of radius)
    flips_at : FlipsAt
        How to mirror the digits of a number at a given (lat, lon)
    scale : float
        Size of the numbers against the usual one. The N over the pole keeps
        its size whatever the numbers do: it stands for the globe rather than
        for the ground under it, and is wanted at every magnification.

    Returns
    -------
    MoonGrid
        MoonGrid tuple containing lists of point arrays
    """
    r = moon_radius * (1 + offset)  # Slightly above surface

    lat_lines = []
    lon_lines = []

    # Latitude lines (circles at constant latitude)
    # From -60° to +60° (skip poles where circles become very small)
    for lat in np.arange(-60, 61, lat_step):
        lat_rad = np.radians(lat)
        z = r * np.sin(lat_rad)
        r_circle = r * np.cos(lat_rad)

        lons_rad = np.radians(np.linspace(0, 360, points_per_line, endpoint=True))
        xs = r_circle * np.sin(lons_rad)   # lon=0 faces -Y
        ys = -r_circle * np.cos(lons_rad)  # -Y is toward camera
        lat_lines.append(np.column_stack([xs, ys, np.full(points_per_line, z)]))

    # Longitude lines (great circles at constant longitude)
    for lon in np.arange(0, 360, lon_step):
        lon_rad = float(np.radians(lon))
        sin_lon = math.sin(lon_rad)
        cos_lon = math.cos(lon_rad)

        lats_rad = np.radians(np.linspace(-90, 90, points_per_line))
        cos_lats = np.cos(lats_rad)
        sin_lats = np.sin(lats_rad)

        xs = r * cos_lats * sin_lon
        ys = -r * cos_lats * cos_lon  # -Y is toward camera
        lon_lines.append(np.column_stack([xs, ys, r * sin_lats]))

    lat_labels, lat_label_values, lon_labels, lon_label_values = create_grid_labels_for_orientation(
        moon_radius=moon_radius,
        lat_step=lat_step,
        lon_step=lon_step,
        offset=offset,
        flips_at=flips_at,
        scale=scale,
    )

    # Create north pole label "N" - vertically oriented above the pole
    # The "N" will be positioned above the north pole, standing upright
    # facing the camera (which looks along +Y toward the Moon)
    n_scale = 0.50 * moon_radius / 10.0
    north_pole_label = create_digit_segments('N', scale=n_scale)

    # The "N" is drawn in the body XZ plane, so its own right and up axes are
    # body +X and +Z - which are exactly east and north at the body's (0, 0)
    n_flip_horizontal, n_flip_vertical = flips_at(0.0, 0.0)

    # Position the "N" above the north pole
    # The letter will be in the XZ plane (facing -Y toward camera)
    # with its center at (0, y_offset, z_base) where z_base is above the pole
    r_label = moon_radius * (1 + offset + 0.005)
    z_base = r_label + n_scale * 0.6  # Position base of "N" just above the pole
    y_offset = -0.01  # Slight offset toward camera so it's visible

    N = []
    for (p1_local, p2_local) in north_pole_label:
        points_3d = []
        for lx, lz in [p1_local, p2_local]:
            # lx is horizontal (maps to X in 3D)
            # lz is vertical in the letter (maps to Z in 3D, going up)
            if n_flip_horizontal:
                lx = -lx
            if n_flip_vertical:
                lz = -lz
            x = lx
            y = y_offset
            z = z_base + lz
            points_3d.append([x, y, z])
        N.append(np.array(points_3d))

    return MoonGrid(
        lat_lines=lat_lines,
        lon_lines=lon_lines,
        lat_labels=lat_labels,
        lat_label_values=lat_label_values,
        lon_labels=lon_labels,
        lon_label_values=lon_label_values,
        N=N
    )
