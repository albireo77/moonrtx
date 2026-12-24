"""
A photograph of the Moon laid over the rendered one: reading it, telling when it
was taken, finding what it shows, and drawing it again as any view sees it.

The photo is tied to the ground rather than to the picture on the screen. What
is found once is how the photo's pixels lie on the Moon as the observer saw it
at the moment it was taken (PlacedPhoto): from there every pixel of any later
view - zoomed, moved, at another hour - is followed to the ground it shows and
from the ground to the photo. So the photo keeps its place while the view and
the clock move under it, and nothing has to be matched twice.

Two things make that exact enough to compare shadows by. The Moon is taken as
the ground it is, every place at its own height: the maria lie some 3 km below
the globe the heights are counted from, and a view turned to another side of
the Moon shows them shifted by as much. And the photo is seen from the observer's true
distance, some 220 Moon radii, while the render's camera stands at about 30
(see MoonRenderer.CAMERA_DISTANCE) and shows the globe a few percent differently
from its middle to its limb. All that is then left to find is how the photo was
framed - its scale, its turn, its place, whether it is mirrored - and that is an
affine map, the field of a photo of the Moon being far too narrow for more.

How closely the framing is found depends on the view it is found in: from the
whole disk, or by a few clicks, it is off by kilometres, which show as soon as
the view is zoomed in. So it is found twice, the second time from the relief lit
and drawn just as the photo has it, whatever the view (see refine).

Points on the Moon are in its own body frame throughout, in units of its
reference radius. There is nothing of Tk or of the renderer here.
"""

import os
import re
from datetime import datetime, timedelta
from typing import Callable, NamedTuple, Optional

import cv2
import numpy as np
from PIL import Image

from moonrtx.data_loader import MOON_REFERENCE_RADIUS_M

MOON_RADIUS_KM = MOON_REFERENCE_RADIUS_M / 1000.0

# The longest side a photo is kept at: a mosaic may be far larger, which no
# window shows, and drawing it over the view would only take longer
PHOTO_MAX_SIDE = 6000

# The longest side the photo and the view are matched at. Past this there is
# more detail to compare, not more to be sure by
MATCH_MAX_SIDE = 2400
MATCH_FEATURES = 8000
# How much better the best counterpart of a detail has to be than the second
MATCH_RATIO = 0.8
# How far a matched detail may lie from where the others put it, in pixels of
# the photo or of the view, whichever are the larger on the ground
MATCH_TOLERANCE_PX = 3.0
# The fewest details that have to agree. Eight photos tried against 50 places
# they do not show found nothing even with 4 asked for; the right place gave
# from 16, seen on the whole disk, to several hundred
MATCH_MIN_AGREEING = 15
# How far from a plain turning and scaling the framing may be: the sides of a
# square on the Moon, as the photo has them, one to the other. A little is real
# - refraction flattens a low Moon - and more is a wrong match
MATCH_MAX_STRETCH = 1.12

# The longest side the relief is drawn at for the closer fit (see refine), and how
# far that may move the photo's corners, as a share of its longest side: a rough
# place is not further off than this, and a fit that says so is a wrong one
REFINE_MAX_SIDE = 1600
REFINE_MAX_MOVE = 0.25
# A view no coarser than this many times the photo - or the relief, where that is
# the coarser - fits it at least as closely by itself, having the shadows and
# the colours of the ground as well
REFINE_COARSER_VIEW = 1.5

# No ground stands higher than this, in Moon radii: the highest is 10.8 km up
HIGHEST_GROUND = 1.007
# Rounds of following a line of sight to the ground at the height found there
GROUND_ROUNDS = 3

# The fewest places to be pointed out by hand: two would fix the framing but not
# whether the photo is mirrored
HAND_MIN_POINTS = 3

# The photo is drawn over a view by following every pixel of a grid this coarse
# to the ground, and what lies between is filled in: the ground runs smoothly
# from one to the next, and a large window would otherwise take a second
OVERLAY_GRID_PX = 4
# How far a place may be from where a smooth globe would have it, seen from
# another side: the lowest ground is 9 km down, the highest 11 up
OVERLAY_MARGIN_KM = 30.0


# ---- the file ----

def read_photo(path: str) -> np.ndarray:
    """
    The photo as an RGB array of bytes, no side over PHOTO_MAX_SIDE. Raises
    ValueError for a file that is not a picture that can be read, OSError for
    one that cannot be opened.
    """
    # Read here and decoded from memory: OpenCV opens a file by a name it cannot
    # always spell. IMREAD_COLOR turns the picture upright as its EXIF says
    data = np.fromfile(path, dtype=np.uint8)
    picture = None
    if data.size:
        try:
            picture = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH)
        except cv2.error:
            pass
    if picture is None:
        raise ValueError("not a picture that can be read")

    longest = max(picture.shape[:2])
    if longest > PHOTO_MAX_SIDE:
        shrink = PHOTO_MAX_SIDE / longest
        picture = cv2.resize(picture, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    if picture.dtype != np.uint8:
        # Sixteen bits, or floating point: from black to its own brightest, as
        # not every program fills the range
        top = float(picture.max())
        picture = np.clip(picture.astype(np.float32) * (255.0 / top if top > 0 else 0.0),
                          0, 255).astype(np.uint8)
    return cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)


# 2026-12-21-2107_5: the date, the hour and minute, and the tenth of the minute.
# WinJUPOS's way of naming a picture, which the capture and stacking programs
# took over, and always in Universal Time; some write seconds instead of tenths
_STAMPED_NAME = re.compile(
    r"(?<!\d)(\d{4})-(\d\d)-(\d\d)[-_](\d\d)(\d\d)(\d\d)?(?:_(\d))?(?!\d)")

_EXIF_IFD = 0x8769
_EXIF_TAKEN = 0x9003


def photo_time(path: str) -> Optional[tuple]:
    """
    When the photo was taken, as far as the file tells: (moment, universal), a
    datetime without a zone and whether it is Universal Time - or, not, the
    camera's own clock. None when the file does not say.
    """
    match = _STAMPED_NAME.search(os.path.basename(path))
    if match is not None:
        year, month, day, hour, minute, second, tenth = match.groups()
        try:
            moment = datetime(int(year), int(month), int(day), int(hour), int(minute),
                              int(second or 0))
        except ValueError:
            pass
        else:
            if tenth and not second:
                moment += timedelta(seconds=6 * int(tenth))
            return moment, True
    try:
        with Image.open(path) as picture:
            taken = picture.getexif().get_ifd(_EXIF_IFD).get(_EXIF_TAKEN)
        return datetime.strptime(str(taken).strip("\0 "), "%Y:%m:%d %H:%M:%S"), False
    except Exception:           # no EXIF, not that field, or not a date in it
        return None


# ---- the view, and the Moon in it ----

# How far from the Moon's centre the ground is under each of these points, an
# (n, 3) array: n distances, in Moon radii
Relief = Callable[[np.ndarray], np.ndarray]


def _ground_seen(eye: np.ndarray, sight: np.ndarray, relief: Optional[Relief]) -> tuple:
    """
    The ground each line of sight from the eye meets, and whether it meets any.
    One that passes the Moon by gives the point where it is closest to its
    centre - which at the limb is the same place, so the sky round the Moon
    carries on from it. sight is an (n, 3) array of unit vectors; without a
    relief the Moon is a smooth globe.
    """
    nearest = -(sight @ eye)
    beside = eye @ eye - nearest ** 2           # squared distance from the centre
    radius = 1.0
    for rounds_left in range(GROUND_ROUNDS if relief else 0, -1, -1):
        inside = radius ** 2 - beside
        ground = eye + (nearest - np.sqrt(np.maximum(inside, 0.0)))[:, None] * sight
        if rounds_left:
            radius = relief(ground)
    return ground, inside > 0.0


class View(NamedTuple):
    """
    The render's camera, with what it takes to follow a pixel to the ground.
    Pixels are those of the rendered picture, before any view orientation
    turns it for the window.
    """
    eye: np.ndarray             # in the body frame, in Moon radii
    right: np.ndarray           # unit vectors, in the body frame
    up: np.ndarray
    forward: np.ndarray
    tan_right: float            # of half the field, across and up
    tan_up: float
    width: int
    height: int

    def ground(self, pixels: np.ndarray, relief: Optional[Relief]) -> np.ndarray:
        """The points of the Moon at these pixels, an (n, 2) array (see _ground_seen)."""
        x = (2.0 * (pixels[:, 0] + 0.5) / self.width - 1.0) * self.tan_right
        y = (1.0 - 2.0 * (pixels[:, 1] + 0.5) / self.height) * self.tan_up
        sight = self.forward + x[:, None] * self.right + y[:, None] * self.up
        sight /= np.linalg.norm(sight, axis=1)[:, None]
        return _ground_seen(self.eye, sight, relief)[0]

    def km_per_pixel(self) -> float:
        """How much ground a pixel at the middle of the view covers."""
        return (np.linalg.norm(self.eye) - 1.0) * 2.0 * self.tan_up / self.height * MOON_RADIUS_KM


class Sight(NamedTuple):
    """The Moon as the observer saw it when the photo was taken."""
    eye: np.ndarray             # where the observer was: body frame, Moon radii
    right: np.ndarray
    up: np.ndarray
    sun: np.ndarray             # the direction of the Sun, a unit vector

    @classmethod
    def of(cls, moon_rotation: np.ndarray, distance_km: float, sun: np.ndarray) -> "Sight":
        """
        From the ephemeris of the moment: the observer is in the scene's -Y
        direction, up is its Z. The Sun's direction is in the body frame.
        """
        to_body = np.asarray(moon_rotation, dtype=float).T
        return cls(to_body @ np.array([0.0, -distance_km / MOON_RADIUS_KM, 0.0]),
                   to_body @ np.array([1.0, 0.0, 0.0]),
                   to_body @ np.array([0.0, 0.0, 1.0]),
                   np.asarray(sun, dtype=float))

    def on_plane(self, ground: np.ndarray) -> np.ndarray:
        """
        Where these points of the Moon were seen, as an (n, 2) array: across
        and up from the middle of the disk, in kilometres at the Moon's
        distance.
        """
        distance = np.linalg.norm(self.eye)
        nearer = distance / (distance - ground @ (self.eye / distance))
        return np.column_stack((ground @ self.right, ground @ self.up)) \
            * nearer[:, None] * MOON_RADIUS_KM

    def ground(self, plane: np.ndarray, relief: Relief) -> tuple:
        """
        The other way about: the points of the Moon seen at these places of the
        plane, and whether there is any ground there (see _ground_seen).
        """
        sight = (plane[:, :1] * self.right + plane[:, 1:] * self.up) / MOON_RADIUS_KM - self.eye
        sight /= np.linalg.norm(sight, axis=1)[:, None]
        return _ground_seen(self.eye, sight, relief)

    def in_sight(self, ground: np.ndarray) -> np.ndarray:
        """
        Which of these points were on the side of the Moon that was seen - those
        of the sky round it (see View.ground) among them.
        """
        distance = np.linalg.norm(self.eye)
        on_globe = np.linalg.norm(ground, axis=1) < HIGHEST_GROUND
        # The slack is half a degree at the limb, so that no gap opens between
        # it and the sky
        return ~on_globe | (ground @ (self.eye / distance) > 1.0 / distance - 0.01)


class PlacedPhoto:
    """A photo and how it lies on the Moon."""

    def __init__(self, picture: np.ndarray, sight: Sight, framing: np.ndarray):
        """
        framing is the 2 x 3 affine map from the plane the Moon was seen on
        (Sight.on_plane) to the photo's pixels.
        """
        self.picture = picture
        self.sight = sight
        self.framing = framing
        self._shrunk = {1: picture}

    @property
    def pixels_per_km(self) -> float:
        return float(np.sqrt(abs(np.linalg.det(self.framing[:, :2]))))

    @property
    def mirrored(self) -> bool:
        # The plane counts upwards and the photo's rows downwards, which turns a
        # photo the right way round into a map of negative determinant
        return bool(np.linalg.det(self.framing[:, :2]) > 0.0)

    def pixels(self, ground: np.ndarray) -> np.ndarray:
        """Where in the photo these points of the Moon are, as an (n, 2) array."""
        return self.sight.on_plane(ground) @ self.framing[:, :2].T + self.framing[:, 2]

    def over(self, view: View, relief: Relief) -> np.ndarray:
        """
        The photo as the view sees it: an RGBA array of the view's size, clear
        where the photo shows nothing of what is there.
        """
        rows = max(2, -(-view.height // OVERLAY_GRID_PX))
        columns = max(2, -(-view.width // OVERLAY_GRID_PX))
        # At the middles of the grid's cells, which is where cv2.resize takes
        # the values it is given to be
        xs = (np.arange(columns) + 0.5) * view.width / columns - 0.5
        ys = (np.arange(rows) + 0.5) * view.height / rows - 0.5
        pixels = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
        ground = view.ground(pixels, None)
        at = self.pixels(ground)
        # The heights are looked up only where the photo may be: over the whole
        # Moon that is most of the work, and nearly all of it for nothing
        margin = OVERLAY_MARGIN_KM * self.pixels_per_km
        near = ((at > -margin) & (at < np.array(self.picture.shape[1::-1]) + margin)).all(axis=1)
        if near.any():
            ground[near] = view.ground(pixels[near], relief)
            at[near] = self.pixels(ground[near])
        seen = self.sight.in_sight(ground)

        # A photo much finer than the view is shrunk first: picking single
        # pixels out of it would turn its detail to grain
        finer = view.km_per_pixel() * self.pixels_per_km
        shrink = 1
        while shrink * 2 <= finer:
            shrink *= 2
        picture = self._shrunk.get(shrink)
        if picture is None:
            height, width = self.picture.shape[:2]
            picture = cv2.resize(self.picture, (max(1, width // shrink), max(1, height // shrink)),
                                 interpolation=cv2.INTER_AREA)
            self._shrunk[shrink] = picture
        full = np.array([self.picture.shape[1], self.picture.shape[0]], dtype=float)
        size = np.array([picture.shape[1], picture.shape[0]], dtype=float)
        at = (at + 0.5) * size / full - 0.5

        grid = cv2.resize(at.reshape(rows, columns, 2).astype(np.float32),
                          (view.width, view.height), interpolation=cv2.INTER_LINEAR)
        drawn = cv2.remap(picture, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        inside = ((grid[..., 0] >= -0.5) & (grid[..., 0] <= size[0] - 0.5)
                  & (grid[..., 1] >= -0.5) & (grid[..., 1] <= size[1] - 0.5))
        if not seen.all():
            inside &= cv2.resize(seen.reshape(rows, columns).astype(np.uint8),
                                 (view.width, view.height), interpolation=cv2.INTER_NEAREST) > 0
        return np.dstack((drawn, np.where(inside, 255, 0).astype(np.uint8)))


# ---- finding how the photo lies ----

class Registration(NamedTuple):
    """What register found."""
    photo: PlacedPhoto
    agreeing: int               # how many details of the two pictures agree
    error_km: float             # by how much they do, root mean square


def _details(picture: np.ndarray) -> tuple:
    """
    The details of a picture to know it again by: where they are, as an (n, 2)
    array of its pixels, and what each looks like.
    """
    grey = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY)
    shrink = min(1.0, MATCH_MAX_SIDE / max(grey.shape))
    if shrink < 1.0:
        grey = cv2.resize(grey, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    # The contrast evened out over the picture: the ground at the terminator is
    # nearly black in one and not in the other, and holds the best detail
    grey = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(12, 10)).apply(grey)
    points, looks = cv2.SIFT_create(MATCH_FEATURES, contrastThreshold=0.01).detectAndCompute(grey, None)
    at = np.array([p.pt for p in points], dtype=float).reshape(-1, 2)
    return (at + 0.5) / shrink - 0.5, looks


def _counterparts(looks: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Which detail of one picture is which of the other, as (n, 2) indices."""
    # A tree search rather than one of all against all, which is several
    # seconds for two pictures full of craters
    matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 64})
    pairs = [(best.queryIdx, best.trainIdx)
             for best, second in (m for m in matcher.knnMatch(looks, others, k=2) if len(m) == 2)
             if best.distance < MATCH_RATIO * second.distance]
    return np.array(pairs, dtype=int).reshape(-1, 2)


def register(picture: np.ndarray, rendered: np.ndarray, view: View,
             sight: Sight, relief: Relief) -> Optional[Registration]:
    """
    Find how a photo lies on the Moon by the details it shares with the
    rendered picture of a view, both RGB; None when too few of them agree.

    The view has to show the photo's ground at the photo's moment, not much
    smaller or larger than the photo has it. Either picture may be turned any
    way, and the photo mirrored.
    """
    view_at, view_looks = _details(rendered)
    if view_looks is None or len(view_at) < MATCH_MIN_AGREEING:
        return None

    best = None
    for mirrored in (False, True):
        # What a detail looks like can be told turned, but not mirrored
        photo_at, photo_looks = _details(picture[:, ::-1] if mirrored else picture)
        if photo_looks is None or len(photo_at) < MATCH_MIN_AGREEING:
            return None
        if mirrored:
            photo_at[:, 0] = picture.shape[1] - 1 - photo_at[:, 0]
        pairs = _counterparts(photo_looks, view_looks)
        if len(pairs) < MATCH_MIN_AGREEING:
            continue
        seen_at = sight.on_plane(view.ground(view_at[pairs[:, 1]], relief))
        found = _framing_of(seen_at, photo_at[pairs[:, 0]], view.km_per_pixel(), mirrored)
        if found is not None and (best is None or found[1] > best[1]):
            best = found
    if best is None:
        return None
    framing, agreeing, error_km = best
    return Registration(PlacedPhoto(picture, sight, framing), agreeing, error_km)


def refine(photo: PlacedPhoto, relief: Relief, detail_km: float) -> Optional[Registration]:
    """
    Fit a photo closer that is roughly in its place, however it came there; None
    when too few details agree for that.

    The relief is drawn lit by the Sun of the photo's moment and framed as the
    photo is so far, and the two are matched. So what is compared is alike in
    scale and turn whatever view the photo was placed in. Without the colours of
    the ground there is little to go by under a high Sun. detail_km is how fine
    the relief is, there being no use in drawing it finer.
    """
    height, width = photo.picture.shape[:2]
    shrink = min(1.0, REFINE_MAX_SIDE / max(height, width), 1.0 / (photo.pixels_per_km * detail_km))
    size = max(2, round(width * shrink)), max(2, round(height * shrink))
    scale = np.array([width / size[0], height / size[1]])
    to_plane = cv2.invertAffineTransform(photo.framing)

    def plane_at(pixels):
        """Where on the plane the Moon is seen on these pixels of the drawing are."""
        return ((pixels + 0.5) * scale - 0.5) @ to_plane[:, :2].T + to_plane[:, 2]

    drawn = _relief_lit(plane_at, size, photo.sight, relief)
    drawn_at, drawn_looks = _details(drawn)
    photo_at, photo_looks = _details(cv2.resize(photo.picture, size, interpolation=cv2.INTER_AREA))
    if min(len(drawn_at), len(photo_at)) < MATCH_MIN_AGREEING:
        return None
    pairs = _counterparts(photo_looks, drawn_looks)
    if len(pairs) < MATCH_MIN_AGREEING:
        return None
    found = _framing_of(plane_at(drawn_at[pairs[:, 1]]), (photo_at[pairs[:, 0]] + 0.5) * scale - 0.5,
                        1.0 / (photo.pixels_per_km * shrink), photo.mirrored)
    if found is None:
        return None
    framing, agreeing, error_km = found

    corners = np.array([[0, 0], [width, 0], [0, height], [width, height]], dtype=float)
    moved = (corners @ to_plane[:, :2].T + to_plane[:, 2]) @ framing[:, :2].T + framing[:, 2] - corners
    if np.linalg.norm(moved, axis=1).max() > REFINE_MAX_MOVE * max(height, width):
        return None
    return Registration(PlacedPhoto(photo.picture, photo.sight, framing), agreeing, error_km)


def worth_refining(photo: PlacedPhoto, view: View, detail_km: float) -> bool:
    """Whether a photo found in this view may be fitted closer by its relief."""
    return view.km_per_pixel() > REFINE_COARSER_VIEW * max(1.0 / photo.pixels_per_km, detail_km)


def _relief_lit(plane_at: Callable, size: tuple, sight: Sight, relief: Relief) -> np.ndarray:
    """
    The ground as sight has it, bright where it faces the Sun, as an RGB array
    of this width and height; plane_at tells where on the plane a pixel is.
    Shadows are not cast: it is matched as closely without them.
    """
    width, height = size
    pixels = np.stack(np.meshgrid(np.arange(width), np.arange(height)), axis=-1)
    ground, met = sight.ground(plane_at(pixels.reshape(-1, 2).astype(float)), relief)
    ground = ground.reshape(height, width, 3)
    facing = np.cross(np.gradient(ground, axis=1), np.gradient(ground, axis=0))
    # Outwards, whichever way round the photo has the Moon
    outwards = np.sign((facing * ground).sum(axis=2))
    light = np.maximum(facing @ sight.sun * outwards, 0.0)
    light /= np.maximum(np.linalg.norm(facing, axis=2), 1e-30)
    light *= met.reshape(height, width)
    full = float(np.percentile(light, 90)) or 1.0
    grey = (np.clip(0.6 * light / full, 0.0, 1.0) ** (1 / 2.2) * 255.0).astype(np.uint8)
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2RGB)


def _framing_of(plane: np.ndarray, pixels: np.ndarray, view_km: float,
                mirrored: bool) -> Optional[tuple]:
    """
    The framing most of these pairs agree on, how many do and how closely in
    kilometres; None when they are too few, or agree on something no photo is.
    """
    # Found the other way about, from the photo to the plane, so that the
    # tolerance is one on the ground - set by the view first, the photo's own
    # scale not being known yet, and then by the coarser of the two
    tolerance = MATCH_TOLERANCE_PX * view_km
    for _ in range(2):
        found, agree = cv2.estimateAffine2D(pixels, plane, method=cv2.RANSAC,
                                            ransacReprojThreshold=tolerance,
                                            maxIters=20000, confidence=0.999)
        if found is None:
            return None
        stretch = np.linalg.svd(found[:, :2], compute_uv=False)
        if stretch[1] <= 0.0 or stretch[0] / stretch[1] > MATCH_MAX_STRETCH:
            return None
        tolerance = MATCH_TOLERANCE_PX * max(view_km, float(np.sqrt(stretch[0] * stretch[1])))
    if (np.linalg.det(found[:, :2]) > 0.0) != mirrored:
        return None

    agree = agree.ravel() > 0
    # Counted by place: the same bright peak found at several sizes is one
    agreeing = len(np.unique(np.round(pixels[agree]).astype(int), axis=0))
    if agreeing < MATCH_MIN_AGREEING:
        return None
    off = pixels[agree] @ found[:, :2].T + found[:, 2] - plane[agree]
    return cv2.invertAffineTransform(found), agreeing, float(np.sqrt((off ** 2).sum(axis=1).mean()))


def place_by_hand(picture: np.ndarray, pixels: np.ndarray, ground: np.ndarray,
                  sight: Sight) -> Optional[tuple]:
    """
    How the photo lies, from places pointed out in it and on the Moon: the
    placed photo and by how much the places disagree, in kilometres. None for
    too few of them, or all at one spot.

    Only turned, scaled, moved and, if they fit better so, mirrored: a few
    clicks are not exact enough to tell more.
    """
    if len(pixels) < HAND_MIN_POINTS:
        return None
    plane = sight.on_plane(np.asarray(ground, dtype=float))
    # As complex numbers a turning and scaling is a multiplication, and the
    # photo's downward rows are undone by taking them as negative
    seen = plane[:, 0] + 1j * plane[:, 1]
    pixels = np.asarray(pixels, dtype=float)
    shot = pixels[:, 0] - 1j * pixels[:, 1]
    best = None
    for mirrored in (False, True):
        source = np.conj(seen) if mirrored else seen
        spread = source - source.mean()
        size = float((np.abs(spread) ** 2).sum())
        if size < 1e-6:
            return None
        turn = (np.conj(spread) * (shot - shot.mean())).sum() / size
        if abs(turn) < 1e-9:
            return None
        shift = shot.mean() - turn * source.mean()
        error_km = float(np.sqrt((np.abs(turn * source + shift - shot) ** 2).mean()) / abs(turn))
        if best is None or error_km < best[1]:
            flip = -1.0 if mirrored else 1.0
            framing = np.array([[turn.real, -flip * turn.imag, shift.real],
                                [-turn.imag, -flip * turn.real, -shift.imag]])
            best = framing, error_km
    return PlacedPhoto(picture, sight, best[0]), best[1]
