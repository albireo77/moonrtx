import math
from datetime import datetime, timedelta, timezone

import numpy as np
from skyfield import almanac
from skyfield.api import wgs84
from skyfield.positionlib import ICRF
from skyfield.framelib import ecliptic_frame, true_equator_and_equinox_of_date
from skyfield.trigonometry import position_angle_of

from moonrtx.skyfield_utils import (
    SKYFIELD_MOON_FRAME_END_UTC,
    SKYFIELD_MOON_FRAME_START_UTC,
    skyfield_ephemeris,
    skyfield_moon_frame,
    skyfield_timescale,
)
from moonrtx.shared_types import ClairObscurEvent, MoonEphemeris, Observer, VisibilityChart
from moonrtx.data_loader import MOON_REFERENCE_RADIUS_M

RENDERER_TO_SKYFIELD_BODY_MATRIX = np.array(
    [[0.0, -1.0, 0.0],
     [1.0, 0.0, 0.0],
     [0.0, 0.0, 1.0]],
    dtype=float,
)


def init(observer: Observer):
    global _observer, _observer_lat, _observer_site, _earth, _moon, _sun, _moon_frame, _timescale
    global _ephemeris, _moon_phases_fn, _lunation_bounds
    ephemeris = skyfield_ephemeris()
    _ephemeris = ephemeris
    _moon_frame = skyfield_moon_frame()
    _timescale = skyfield_timescale()
    _earth = ephemeris["earth"]
    _moon = ephemeris["moon"]
    _sun = ephemeris["sun"]
    _observer_site = wgs84.latlon(
        latitude_degrees=observer.lat,
        longitude_degrees=observer.lon,
        elevation_m=observer.elevation_m
    )
    _observer = _earth + _observer_site
    _observer_lat = observer.lat
    _moon_phases_fn = almanac.moon_phases(ephemeris)
    _lunation_bounds = None


def _moon_age_days(time) -> float:
    """
    Time since the previous new moon, in days.

    The true age, not the mean-rate estimate from elongation, which can differ
    by more than half a day. The new moons bracketing the current lunation
    are found with an almanac search and cached, so repeated calls during
    time animation cost only a comparison until the date leaves the cached lunation.
    """
    global _lunation_bounds
    tt = time.tt
    if _lunation_bounds is None or not (_lunation_bounds[0] <= tt < _lunation_bounds[1]):
        t0 = _timescale.tt_jd(tt - 31.0)
        t1 = _timescale.tt_jd(tt + 31.0)
        times, phases = almanac.find_discrete(t0, t1, _moon_phases_fn)
        new_moons = times.tt[phases == 0]   # phase index 0 = new moon
        prev = new_moons[new_moons <= tt].max()
        upcoming = new_moons[new_moons > tt]
        nxt = upcoming.min() if upcoming.size else prev + 29.53
        _lunation_bounds = (float(prev), float(nxt))
    return tt - _lunation_bounds[0]


def _validate_supported_datetime(dt_local: datetime) -> datetime:
    dt_utc = dt_local.astimezone(timezone.utc)
    if dt_utc < SKYFIELD_MOON_FRAME_START_UTC or dt_utc > SKYFIELD_MOON_FRAME_END_UTC:
        raise ValueError(
            "Moon ephemeris supports dates from "
            f"{SKYFIELD_MOON_FRAME_START_UTC.isoformat()} through "
            f"{SKYFIELD_MOON_FRAME_END_UTC.isoformat()} with the bundled Skyfield kernels; "
            f"received {dt_utc.isoformat()}."
        )
    return dt_utc


def _wrap_signed_degrees(angle_deg: float) -> float:
    return (angle_deg + 180.0) % 360.0 - 180.0


def _colongitude_from_subsolar_longitude(subsolar_lon_deg: float) -> float:
    return (90.0 - _wrap_signed_degrees(subsolar_lon_deg)) % 360.0


def _normalize_np(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def _parallactic_angle_deg(hour_angle_deg: float, dec_deg: float, lat_deg: float) -> float:
    hour_angle_rad = math.radians(hour_angle_deg)
    dec_rad = math.radians(dec_deg)
    lat_rad = math.radians(lat_deg)
    return math.degrees(math.atan2(
        math.sin(hour_angle_rad),
        math.tan(lat_rad) * math.cos(dec_rad) - math.sin(dec_rad) * math.cos(hour_angle_rad),
    ))


def _latlon_from_icrf(pos_au: np.ndarray, R_icrf_to_body: np.ndarray) -> tuple[float, float]:
    """Convert an ICRF position vector (AU) to body-frame (lat_deg, lon_deg)."""
    body_vec = R_icrf_to_body @ pos_au
    r = np.linalg.norm(body_vec)
    return (
        math.degrees(math.asin(body_vec[2] / r)),
        math.degrees(math.atan2(body_vec[1], body_vec[0])),
    )


def _rotation_matrix(
    R_moon: np.ndarray,
    R_equator: np.ndarray,
    moon_ra_deg: float,
    moon_dec_deg: float,
    q_deg: float,
) -> np.ndarray:
    ra_rad = math.radians(moon_ra_deg)
    dec_rad = math.radians(moon_dec_deg)
    sin_ra, cos_ra = math.sin(ra_rad), math.cos(ra_rad)
    sin_dec, cos_dec = math.sin(dec_rad), math.cos(dec_rad)

    moon_sight_date = np.array([cos_dec * cos_ra, cos_dec * sin_ra, sin_dec], dtype=float)
    east_cel = np.array([-sin_ra, cos_ra, 0.0], dtype=float)
    north_cel = np.array([-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec], dtype=float)

    q_rad = math.radians(q_deg)
    up_view = _normalize_np(math.sin(q_rad) * east_cel + math.cos(q_rad) * north_cel)
    right_view = _normalize_np(np.cross(moon_sight_date, up_view))
    view_basis = np.vstack([right_view, moon_sight_date, up_view])

    body_to_date = R_equator @ R_moon.T
    rotation_matrix = view_basis @ body_to_date @ RENDERER_TO_SKYFIELD_BODY_MATRIX
    return rotation_matrix


def _phase_name(moon: ICRF, sun: ICRF) -> str:

    moon_ecl_lon = moon.frame_latlon(ecliptic_frame)[1]
    sun_ecl_lon = sun.frame_latlon(ecliptic_frame)[1]
    delta = (moon_ecl_lon.degrees - sun_ecl_lon.degrees) % 360.0
    
    if (delta < 0.5) or (delta > 359.5):
        return "New Moon"
    elif delta < 89.5:
        return "Waxing Crescent"
    elif delta < 90.5:
        return "First Quarter"
    elif delta < 179.5:
        return "Waxing Gibbous"
    elif delta < 180.5:
        return "Full Moon"
    elif delta < 269.5:
        return "Waning Gibbous"
    elif delta < 270.5:
        return "Last Quarter"
    else:
        return "Waning Crescent"


def _body_altitude_at_feature(sub_lat_deg: np.ndarray, sub_lon_deg: np.ndarray,
                              lat_deg: float, lon_deg: float) -> np.ndarray:
    """
    Altitude of a body above the local lunar horizon at a selenographic
    location: 90 degrees minus the angular distance to the body's sub-point
    (spherical law of cosines). Vectorized over the sub-point arrays.

    With the subsolar point this is the Sun's altitude, which sets shadow
    length. With the sub-Earth point (that is, the libration) it measures how
    far inside the limb the feature lies, and equally how much it is
    foreshortened - the feature is compressed by cos of the angular distance,
    i.e. by sin of this altitude, across the line of sight.
    """
    b0 = np.radians(sub_lat_deg)
    l0 = np.radians(sub_lon_deg)
    b = math.radians(lat_deg)
    l = math.radians(lon_deg)
    sin_alt = np.sin(b0) * math.sin(b) + np.cos(b0) * math.cos(b) * np.cos(l - l0)
    return np.degrees(np.arcsin(np.clip(sin_alt, -1.0, 1.0)))


def _observer_altitude_at_feature(sub_lat_deg: np.ndarray, sub_lon_deg: np.ndarray,
                                  distance_km: np.ndarray,
                                  lat_deg: float, lon_deg: float) -> np.ndarray:
    """
    Altitude of the observer above the local lunar horizon at a selenographic
    location - as _body_altitude_at_feature with the sub-observer point, but
    seen from the location itself rather than from the Moon's centre.

    The Sun is far enough away for the two to agree; the observer is not. Seen
    from a point on the surface, the observer stands lower than the angle to
    the sub-observer point says - by up to R/d, about a quarter of a degree - so
    a feature goes out of sight a little short of ninety degrees from that
    point: at arccos(R/d), where the edge of the visible part is drawn
    (SubPointsMixin._visible_limb_graph). 0 here is on that edge, and the
    centre of the disk is still 90.
    """
    # cos of the angle from the sub-observer point, which is sin of the altitude
    # as the Moon's centre has it
    cos_angle = np.sin(np.radians(_body_altitude_at_feature(
        sub_lat_deg, sub_lon_deg, lat_deg, lon_deg)))
    ratio = MOON_REFERENCE_RADIUS_M / 1000.0 / np.asarray(distance_km)
    # The observer seen from the surface point: the component of the line to it
    # along the local vertical, over its length, both divided through by d
    sin_alt = (cos_angle - ratio) / np.sqrt(1.0 + ratio ** 2 - 2.0 * ratio * cos_angle)
    return np.degrees(np.arcsin(np.clip(sin_alt, -1.0, 1.0)))


def _scan_times(start_local: datetime, days: float, step_minutes: int) -> tuple:
    """
    Sample times for a planner scan, as a list of UTC datetimes and the
    matching Skyfield time array (clamped to the bundled kernel range).
    """
    start_utc = _validate_supported_datetime(start_local)
    end_utc = min(start_utc + timedelta(days=days), SKYFIELD_MOON_FRAME_END_UTC)
    n = max(int((end_utc - start_utc).total_seconds() // (step_minutes * 60)), 0)
    dts = [start_utc + timedelta(minutes=step_minutes * i) for i in range(n + 1)]
    return dts, _timescale.from_datetimes(dts)


def _sub_point(target, t, moon_at) -> tuple:
    """
    Selenographic latitude/longitude of the point where `target` stands
    overhead, vectorized over the time array. Geometric positions are enough:
    light-time shifts the sub-point by arcseconds, far below the hour-level
    resolution of a planner scan.
    """
    vec = (target.at(t) - moon_at).position.au
    body_vec = np.einsum('ijn,jn->in', _moon_frame.rotation_at(t), vec)
    r = np.linalg.norm(body_vec, axis=0)
    return (np.degrees(np.arcsin(body_vec[2] / r)),
            np.degrees(np.arctan2(body_vec[1], body_vec[0])))


def subsolar_track(start_local: datetime, days: float, step_minutes: int) -> tuple:
    """
    Where the Sun stands overhead on the Moon from start_local on, every
    step_minutes for that many days (cut short at the end of the bundled
    kernels): one vectorized Skyfield evaluation for the lot.

    Returns
    -------
    tuple
        (hours, lat, lon) arrays: hours since start_local, and the subsolar
        point's selenographic latitude and longitude in degrees, in the frame
        MoonEphemeris.subsolar_lat / subsolar_lon use
    """
    dts, t = _scan_times(start_local, days, step_minutes)
    lat, lon = _sub_point(_sun, t, _moon.at(t))
    hours = np.arange(len(dts)) * step_minutes / 60.0
    return hours, lat, lon


def _split_windows(idx: np.ndarray) -> list:
    """Split indices of qualifying samples into runs of consecutive ones."""
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [idx.size - 1]))
    return [idx[s:e + 1] for s, e in zip(starts, ends)]


def sample_feature_series(start_local: datetime, days: float,
                          feature_lat: float, feature_lon: float,
                          step_minutes: int = 60) -> dict:
    """
    Sample a Moon feature's geometry over a span, one row per step: the same
    vectorized quantities find_terminator_windows and find_libration_windows
    compute before collapsing them into windows, handed back here in full for
    anything that wants the curve rather than just the stretches that qualify
    (see PlanningMixin.feature_graph_dialog).

    Parameters
    ----------
    start_local : datetime
        Timezone-aware start of the scan
    days : float
        Scan length in days, fractions allowed (clamped to the bundled kernel range)
    feature_lat, feature_lon : float
        Selenographic position of the feature in degrees
    step_minutes : int
        Sample spacing

    Returns
    -------
    dict
        "times": UTC datetimes, one per sample.
        "sun_alt": Sun altitude over the feature (degrees) - sets shadow
        length, negative while the feature is in lunar night.
        "earth_alt": the observer's altitude over the feature (degrees) - the
        libration figure of merit, 90 at the centre of the disk, negative
        once the feature is turned past the limb out of view (see
        _observer_altitude_at_feature).
        "moon_alt", "observer_sun_alt": Moon and Sun altitude at the
        observer's own site (degrees), for judging local visibility and sky
        darkness.
    """
    dts, t = _scan_times(start_local, days, step_minutes)

    observer_at = _observer.at(t)
    moon_at = _moon.at(t)
    moon_alt = observer_at.observe(_moon).apparent().altaz(temperature_C="standard")[0]
    sun_alt_obs = observer_at.observe(_sun).apparent().altaz(temperature_C="standard")[0]
    moon_alt = moon_alt.degrees
    sun_alt_obs = sun_alt_obs.degrees

    subsolar_lat, subsolar_lon = _sub_point(_sun, t, moon_at)
    sun_alt_f = _body_altitude_at_feature(subsolar_lat, subsolar_lon, feature_lat, feature_lon)

    # Sub-Earth point = the libration of the moment, seen from the observer
    # (topocentric, so the daily rocking of up to ~1 degree counts too), and
    # the observer's altitude over the feature taken from the feature itself,
    # so that 0 falls on the edge of the visible part as Y draws it
    libr_lat, libr_lon = _sub_point(_observer, t, moon_at)
    distance_km = (observer_at - moon_at).distance().km
    earth_alt = _observer_altitude_at_feature(libr_lat, libr_lon, distance_km,
                                              feature_lat, feature_lon)

    return {
        "times": dts,
        "sun_alt": sun_alt_f,
        "earth_alt": earth_alt,
        "moon_alt": moon_alt,
        "observer_sun_alt": sun_alt_obs,
        "libr_lat": libr_lat,
        "libr_lon": libr_lon,
    }


# How finely a window's edges are placed, once the coarse scan has found it.
# One minute is well past what an observer needs, and costs one evaluation per
# window: the ephemeris is worked out for a whole array at a time, so a couple
# of hours of minutes costs about what a single moment does.
_EDGE_STEP_MINUTES = 1

# Where the window scans' samples fall. A window shorter than a step is found
# only when a sample happens to land inside it, so the samples have to sit on a
# grid fixed to the clock - on the hour, for a step of an hour - rather than be
# counted from wherever a span begins. Counted from the start instead, the same
# window came and went with the minute a scan began at: with each turn of the
# graph's zoom, and with the minute the planner happened to be opened in.
_GRID_EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)


def _grid_start(start_utc: datetime, step_minutes: int) -> datetime:
    """The last moment on the clock-fixed grid of step_minutes at or before start_utc."""
    return start_utc - (start_utc - _GRID_EPOCH) % timedelta(minutes=step_minutes)


def _window_edges(probe, dts: list, seg: np.ndarray, span_end: datetime = None) -> tuple:
    """
    Where a window really begins and ends, rather than which samples caught it.

    The scan tests every step_minutes, so the edges of a window fall anywhere
    within one step of the first and last samples that qualified - and a spell
    of 45 minutes can meet a single hourly sample, which would record it as
    beginning and ending at that one moment. The step either side is looked at
    again here, at _EDGE_STEP_MINUTES, and the edges taken where the conditions
    really take hold and let go.

    An edge at either end of the scanned span stays where the span does: what
    lies outside it was never scanned, and a window running past it is reported
    as reaching the edge, not beyond.

    Parameters
    ----------
    probe : callable
        Asked for (times, ok) over an interval, at _EDGE_STEP_MINUTES: the same
        conditions the coarse scan applied, tested again more finely
    dts : list
        The coarse scan's sample times
    seg : np.ndarray
        Indices into dts of one run of qualifying samples
    span_end : datetime, optional
        Where the span asked for ends. The samples sit on a clock-fixed grid
        (see _GRID_EPOCH), so the last of them can fall up to a step short of
        it; a window still on at that sample is looked at again up to here,
        rather than being cut off at the sample

    Returns
    -------
    tuple
        (start, end) as UTC datetimes
    """
    first, last = int(seg[0]), int(seg[-1])

    def edge(outside: int, inside: int, leading: bool):
        """
        Where the conditions change in the step between a sample that failed
        and one that qualified. Only that step is looked at, not the window
        itself, whose middle the coarse scan has already settled: an evaluation
        costs a fixed six milliseconds and a fraction of one per sample, so two
        short looks beat one that spans hours of window between them.
        """
        if outside < 0:                             # the span starts here
            return dts[inside]
        if outside >= len(dts):
            # Past the last sample: up to where the span ends, which the grid
            # may fall short of, and no further
            if span_end is None or span_end <= dts[inside]:
                return dts[inside]
            from_utc, to_utc = dts[inside], span_end
        else:
            from_utc, to_utc = sorted((dts[outside], dts[inside]))
        times, ok = probe(from_utc, to_utc)
        if len(times) < 2:
            return dts[inside]
        # Walking in from the qualifying end, the edge is the last moment
        # before the conditions fail
        order = range(len(times) - 1, -1, -1) if leading else range(len(times))
        edge_at = None
        for i in order:
            if not ok[i]:
                break
            edge_at = times[i]
        return edge_at if edge_at is not None else dts[inside]

    return edge(first - 1, first, True), edge(last + 1, last, False)


def _find_windows(start_local: datetime, days: float, feature_lat: float, feature_lon: float,
                  step_minutes: int, condition, merit: str, refine_edges: bool,
                  max_results: int = None) -> tuple:
    """
    The search find_terminator_windows and find_libration_windows both make.
    They differ only in what they test, in which figure picks a window's best
    moment, and in the order they want the windows in; everything else is
    here, so the two cannot come to differ in it.

    The samples fall on the clock-fixed grid (see _GRID_EPOCH), from the grid
    point at or before the start and on as far as the span asked for reaches,
    and a run of consecutive qualifying samples makes a window. Its edges are
    then placed to the minute unless refine_edges is off (see _window_edges),
    and it is clipped back to the span asked for, the grid having begun up to a
    step before it: a window over by then is not reported, one still on starts
    where the span does, as it did when scans began there, and one refined down
    to no length at all is left out.

    Parameters
    ----------
    start_local, days, feature_lat, feature_lon, step_minutes, refine_edges
        As the finders take them
    condition : callable
        Given a series (see sample_feature_series), which of its samples
        qualify. Asked of the coarse scan and of the finer looks at the edges
        alike, so the two cannot come to test different things
    merit : str or callable
        The series key whose highest value within a window marks its best
        moment - or, for a figure the series does not carry, a callable
        working it out of the series
    max_results : int, optional
        Take the windows best-first by merit, and only until this many are
        found. Which windows are best is decided at their best moment, which no
        edge touches, so the ones past the cap are never refined - they would
        be the bulk of the work, a scan finding several times as many - and one
        dropped on the way does not cost a place. Without it the windows come
        in time order

    Returns
    -------
    tuple
        (series, found): the coarse samples, and one (start, end, best, best_at)
        per window. best is an index into series, whose figures there describe
        the window; best_at is its time, reported at the span's start when that
        sample falls just before it - the figures are then the sample's, less
        than a step away
    """
    start_utc = _validate_supported_datetime(start_local)
    grid_utc = _grid_start(start_utc, step_minutes)
    span_end = min(start_utc + timedelta(days=days), SKYFIELD_MOON_FRAME_END_UTC)
    series = sample_feature_series(grid_utc, days + (start_utc - grid_utc) / timedelta(days=1),
                                   feature_lat, feature_lon, step_minutes)
    dts = series["times"]
    figure = merit(series) if callable(merit) else series[merit]

    def probe(from_utc, to_utc):
        fine = sample_feature_series(from_utc, (to_utc - from_utc) / timedelta(days=1),
                                     feature_lat, feature_lon, _EDGE_STEP_MINUTES)
        return fine["times"], condition(fine)

    idx = np.flatnonzero(condition(series))
    if idx.size == 0:
        return series, []
    segments = _split_windows(idx)
    if max_results is not None:
        segments.sort(key=lambda s: figure[s[np.argmax(figure[s])]], reverse=True)

    found = []
    for seg in segments:
        if max_results is not None and len(found) == max_results:
            break
        if refine_edges:
            start, end = _window_edges(probe, dts, seg, span_end)
        else:
            start, end = dts[seg[0]], dts[seg[-1]]
        if end < start_utc:
            continue
        start = max(start, start_utc)
        if refine_edges and not end > start:
            continue
        best = seg[np.argmax(figure[seg])]
        found.append((start, end, best, max(dts[best], start_utc)))
    return series, found


def find_terminator_windows(start_local: datetime, days: float,
                            feature_lat: float, feature_lon: float,
                            step_minutes: int = 60,
                            sun_alt_max: float = 12.0,
                            moon_alt_min: float = 5.0,
                            observer_sun_alt_max: float = 90.0,
                            refine_edges: bool = True) -> list[dict]:
    """
    Find upcoming windows when a Moon feature can be observed near the
    terminator: the Sun is low over the feature (0..sun_alt_max degrees, so
    the terrain is lit with long shadows) while the Moon stands at least
    moon_alt_min degrees above the observer's horizon, and the feature itself
    is turned toward Earth. Without that last condition a far-side feature
    had windows too, lit at a low Sun and wholly out of sight.

    The scan is a single vectorized Skyfield evaluation over the whole range
    (a per-sample calculate_moon_ephemeris loop would take tens of seconds
    for a 60-day scan; this takes a fraction of one). Consecutive qualifying
    samples are merged into windows.

    Parameters
    ----------
    start_local : datetime
        Timezone-aware start of the scan
    days : float
        Scan length in days, fractions allowed (clamped to the bundled kernel
        range)
    feature_lat, feature_lon : float
        Selenographic position of the feature in degrees
    step_minutes : int
        Sample spacing for the scan itself. A window found is then looked at
        again around its ends, and its edges placed to the minute, so this
        settles which windows are found rather than how exactly they are
        timed (see _window_edges). The samples fall on a grid fixed to the
        clock - on the hour for 60 - wherever the span begins, so which
        windows are found does not change with the minute a scan starts at
        (see _GRID_EPOCH)
    sun_alt_max : float
        Highest Sun altitude over the feature still considered "near the
        terminator" (12 degrees is roughly a day past sunrise/before sunset)
    moon_alt_min : float
        Minimum Moon altitude at the observer site
    observer_sun_alt_max : float
        Highest Sun altitude at the observer site. -12 keeps a window to a dark
        sky, trimming it to the part after nautical twilight so that "best"
        falls in the dark too; the default sets no limit
    refine_edges : bool
        Place each window's edges to the minute, which costs an evaluation per
        edge (see _window_edges). Pass False where a step either way does not
        show - the graph draws a 60-day span about a pixel to the step - and
        the edges then stay at the samples that caught them, a window met by
        one sample keeping its zero length rather than being dropped

    Returns
    -------
    list[dict]
        One dict per window, sorted by time, with keys: "start", "end",
        "best" (UTC datetimes; "best" is the sample with the highest Moon
        altitude), "event" ("sunrise" or "sunset" there), "sun_alt" and "moon_alt"
        (degrees at "best"), "observer_sun_alt" (degrees at "best", for
        judging sky darkness).

        "start" and "end" are where the conditions take hold and let go, to
        the minute, not the first and last samples that caught them: a spell
        of 45 minutes can meet a single hourly sample, and would otherwise be
        reported as beginning and ending at that one moment (see
        _window_edges). A window reaching either end of the scanned span is
        reported as reaching it, what lies beyond never having been looked at.

        A window still of no length - a spell shorter than a minute, or one
        that only grazes the edge of the span - is left out: it would stand in
        the results as an opportunity of no length at all, and in a calendar
        as an entry ending where it began.
    """
    def condition(s):
        return ((s["sun_alt"] >= 0.0) & (s["sun_alt"] <= sun_alt_max)
                & (s["moon_alt"] >= moon_alt_min) & (s["earth_alt"] > 0.0)
                & (s["observer_sun_alt"] <= observer_sun_alt_max))

    # Best where the Moon stands highest; the windows in time order
    series, found = _find_windows(start_local, days, feature_lat, feature_lon, step_minutes,
                                  condition, "moon_alt", refine_edges)
    if not found:
        return []
    # Which way the Sun is going over the feature, and so which end of the
    # lunar day a window belongs to
    climbing = np.gradient(series["sun_alt"]) > 0
    return [{
        "start": start,
        "end": end,
        "best": best_at,
        "event": "sunrise" if climbing[best] else "sunset",
        "sun_alt": float(series["sun_alt"][best]),
        "moon_alt": float(series["moon_alt"][best]),
        "observer_sun_alt": float(series["observer_sun_alt"][best]),
    } for start, end, best, best_at in found]


def find_libration_windows(start_local: datetime, days: float,
                           feature_lat: float, feature_lon: float,
                           step_minutes: int = 60,
                           sun_alt_min: float = 3.0,
                           moon_alt_min: float = 5.0,
                           max_results: int = 20,
                           observer_sun_alt_max: float = 90.0,
                           refine_edges: bool = True) -> list[dict]:
    """
    Find upcoming windows when a Moon feature is best presented, that is when
    libration tilts it toward Earth. This is what decides whether a limb
    formation such as Mare Orientale shows any detail at all, or is not turned
    into view in the first place - for features near the middle of the disk
    libration hardly matters and the results are simply all similar.

    The figure of merit is the altitude of the Earth above the feature's own
    horizon: 90 degrees at the centre of the disk, 0 exactly on the limb (see
    _observer_altitude_at_feature). It doubles as the foreshortening angle, the
    feature being squashed by its sine across the line of sight.

    A window additionally requires the feature to be sunlit and the Moon to be
    up at the observer's site, so the listed times are actually observable.

    Parameters
    ----------
    start_local : datetime
        Timezone-aware start of the scan
    days : float
        Scan length in days, fractions allowed (clamped to the bundled kernel
        range)
    feature_lat, feature_lon : float
        Selenographic position of the feature in degrees
    step_minutes : int
        Sample spacing for the scan itself; the edges of a window found are
        placed to the minute afterwards, as in find_terminator_windows
    sun_alt_min : float
        Minimum Sun altitude over the feature, so it is lit rather than in
        night or in the deepest grazing shadow
    moon_alt_min : float
        Minimum Moon altitude at the observer site
    max_results : int
        Cap on the number of windows returned
    observer_sun_alt_max : float
        Highest Sun altitude at the observer site. -12 keeps a window to a dark
        sky, and the cap then takes the best of the dark ones; the default sets
        no limit
    refine_edges : bool
        Place each window's edges to the minute, as in find_terminator_windows

    Returns
    -------
    list[dict]
        One dict per window, best presented first, with keys: "start", "end",
        "best" (UTC datetimes; "best" is the sample where the feature is
        presented most favourably), "earth_alt" (degrees above the feature's
        horizon at "best" - the figure of merit), "libr_long" and "libr_lat"
        (topocentric libration there), "sun_alt" (Sun altitude over the
        feature), "moon_alt" and "observer_sun_alt" (degrees at "best").

        "start" and "end" are placed to the minute, and a window still of no
        length is left out, as in find_terminator_windows. max_results is
        applied after that, so the cap is spent on windows that last rather
        than on one of no length.
    """
    def condition(s):
        return ((s["earth_alt"] > 0.0) & (s["sun_alt"] >= sun_alt_min)
                & (s["moon_alt"] >= moon_alt_min)
                & (s["observer_sun_alt"] <= observer_sun_alt_max))

    # Best where the feature is presented most favourably; the windows best-first
    series, found = _find_windows(start_local, days, feature_lat, feature_lon, step_minutes,
                                  condition, "earth_alt", refine_edges, max_results)
    return [{
        "start": start,
        "end": end,
        "best": best_at,
        "earth_alt": float(series["earth_alt"][best]),
        "libr_long": _wrap_signed_degrees(float(series["libr_lon"][best])),
        "libr_lat": float(series["libr_lat"][best]),
        "sun_alt": float(series["sun_alt"][best]),
        "moon_alt": float(series["moon_alt"][best]),
        "observer_sun_alt": float(series["observer_sun_alt"][best]),
    } for start, end, best, best_at in found]


def lighting_at(when_local: datetime, feature_lat: float, feature_lon: float) -> dict:
    """
    How the Sun stands over a feature at a moment, and how the feature is
    turned toward the observer then - what find_same_lighting_windows looks
    for again.

    Returns
    -------
    dict
        "sun_alt" (degrees over the feature), "rising" (True while the Sun
        climbs there, towards local noon), "libr_lat" and "libr_lon" (the
        sub-observer point, the topocentric libration, in degrees)
    """
    # Two samples a minute apart: the first is the moment itself, and the
    # second says which way the Sun is going
    s = sample_feature_series(when_local, 1.0 / 1440, feature_lat, feature_lon, 1)
    if len(s["times"]) > 1:
        rising = s["sun_alt"][1] > s["sun_alt"][0]
    else:
        # The last minute the kernels cover has no minute after it, so the
        # minute before says which way the Sun is going instead
        before = sample_feature_series(when_local - timedelta(minutes=1), 1.0 / 1440,
                                       feature_lat, feature_lon, 1)
        rising = before["sun_alt"][1] > before["sun_alt"][0]
    return {"sun_alt": float(s["sun_alt"][0]),
            "rising": bool(rising),
            "libr_lat": float(s["libr_lat"][0]),
            "libr_lon": _wrap_signed_degrees(float(s["libr_lon"][0]))}


def _angle_between(lat1, lon1, lat2: float, lon2: float):
    """Degrees between two selenographic positions, the first possibly arrays."""
    b1, b2 = np.radians(lat1), math.radians(lat2)
    cos_angle = (np.sin(b1) * math.sin(b2)
                 + np.cos(b1) * math.cos(b2) * np.cos(np.radians(lon1) - math.radians(lon2)))
    return np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))


# A quarter of a lunation: the Sun comes back to an altitude over a feature on
# the same side of its noon only once a lunation, so anything sooner is the
# pass the search started in
SAME_LIGHTING_MIN_GAP = timedelta(days=7)


def find_same_lighting_windows(start_local: datetime, days: float,
                               feature_lat: float, feature_lon: float,
                               lighting: dict,
                               tolerance: float = 1.0,
                               step_minutes: int = 60,
                               moon_alt_min: float = 5.0,
                               observer_sun_alt_max: float = 90.0,
                               refine_edges: bool = True) -> list[dict]:
    """
    Find the coming times a feature is lit as it is in `lighting` (see
    lighting_at): the Sun standing at the same altitude over it, within
    `tolerance` degrees, and going the same way - so its shadows have the
    same length and fall the same way, to repeat an observation or to match
    an old photograph or drawing. The Sun's altitude over a feature comes
    back to the same value once a lunation on each side of local noon; only
    the side `lighting` is on is looked for.

    A window also needs the feature turned toward Earth and the Moon up at
    the observer's site, as the terminator windows do. How alike the view is
    beyond the lighting - the libration - is reported rather than required:
    "libr_delta" is how far the sub-observer point stands from where it stood
    in `lighting`, and the smaller it is, the more nearly the feature is seen
    from the same angle.

    Returns
    -------
    list[dict]
        One dict per window, in time order, with "start", "end" and "best"
        (UTC datetimes; "best" is where the Sun's altitude comes nearest the
        one looked for), "event" ("sunrise" or "sunset"), "sun_alt",
        "sun_delta" (its difference from the one looked for), "libr_delta",
        "moon_alt" and "observer_sun_alt" (degrees at "best"). Windows within
        SAME_LIGHTING_MIN_GAP of the scan's start are left out: they are the
        lighting of the moment itself, or the rest of the same pass after the
        Moon dipped under moon_alt_min - the same evening, not another date.
    """
    target, rising = lighting["sun_alt"], lighting["rising"]

    def condition(s):
        climbing = np.gradient(s["sun_alt"]) > 0
        return ((np.abs(s["sun_alt"] - target) <= tolerance) & (climbing == rising)
                & (s["earth_alt"] > 0.0) & (s["moon_alt"] >= moon_alt_min)
                & (s["observer_sun_alt"] <= observer_sun_alt_max))

    start_utc = _validate_supported_datetime(start_local)
    series, found = _find_windows(start_local, days, feature_lat, feature_lon, step_minutes,
                                  condition, lambda s: -np.abs(s["sun_alt"] - target),
                                  refine_edges)
    rate = np.gradient(series["sun_alt"])          # degrees per step, at each sample
    windows = []
    for start, end, best, best_at in found:
        if start - start_utc < SAME_LIGHTING_MIN_GAP:
            continue
        # The sample nearest the altitude looked for can be up to half a step
        # off it; the Sun climbs or sinks steadily over a step, so the moment
        # it reaches it is found from the rate there, and kept in the window
        if rate[best] != 0:
            shift = timedelta(minutes=step_minutes * float(target - series["sun_alt"][best]) / float(rate[best]))
            best_at = min(max(best_at + shift, start), end)
        there = sample_feature_series(best_at, 1.0 / 1440, feature_lat, feature_lon, 1)
        windows.append({
            "start": start,
            "end": end,
            "best": best_at,
            "event": "sunrise" if rising else "sunset",
            "sun_alt": float(there["sun_alt"][0]),
            "sun_delta": float(there["sun_alt"][0] - target),
            "libr_delta": float(_angle_between(there["libr_lat"][0], there["libr_lon"][0],
                                               lighting["libr_lat"], lighting["libr_lon"])),
            "moon_alt": float(there["moon_alt"][0]),
            "observer_sun_alt": float(there["observer_sun_alt"][0]),
        })
    return windows


# Clair-obscur ("light-dark") events: the shapes that appear for a few hours
# when the terminator lights only the high ground of a formation. Each window
# below is a Sun altitude range over the event's own point, which the Sun
# crosses at about 0.5 degrees per hour - so a window n degrees wide lasts
# roughly 2n hours. See ClairObscurEvent for why altitude and not colongitude.
#
# The Lunar X window is the one with a firm published trigger (colongitude
# 358.0-358.7), and this range reproduces it. The others are set from the
# geometry of the formation: a summit of height h catches the Sun while it is
# still arccos(R / (R + h)) below the local horizon, which is 4.8 degrees for
# the 6 km peaks of Montes Jura, hence the negative window of the Jewelled
# Handle. Tune them here if your own observations disagree.
CLAIR_OBSCUR_EVENTS = (
    ClairObscurEvent(
        "Lunar X", -25.9, 1.85, -0.3, 1.8, True,
        "The rims of La Caille, Blanchinus and Purbach lit into a bright X "
        "standing in the dark, a few hours before First Quarter."),
    ClairObscurEvent(
        "Lunar V", 14.5, 0.7, -0.3, 1.8, True,
        "A V of lit ridges near Ukert, formed within a couple of hours of the "
        "Lunar X and usually seen in the same session."),
    ClairObscurEvent(
        "Jewelled Handle", 44.1, -31.5, -4.8, -1.0, True,
        "The 6 km peaks of Montes Jura catching the Sun while the floor of "
        "Sinus Iridum is still in night, drawing a bright handle on the "
        "terminator."),
    ClairObscurEvent(
        "Eyes of Clavius", -58.4, -14.4, -0.5, 2.5, True,
        "Sunrise over Clavius, when the rims of the crater chain on its floor "
        "light up as a curving row of bright rings."),
    # The window is measured on renders of the ray at both ends of the Sun's
    # yearly swing in latitude, which agree to 0.1 degrees: below it the floor
    # is all but dark, above it over a quarter is lit and the ray is gone
    ClairObscurEvent(
        "Hesiodus ray", -29.42, -16.42, 1.0, 2.0, True,
        "Sunrise through the gap in the wall shared with Pitatus, laying a "
        "wedge of light across the dark floor of Hesiodus. Faint: raise the "
        "brightness (+)."),
    # Measured the same way: below it the floor is still almost black, above it
    # the spires have shrunk to a ragged edge
    ClairObscurEvent(
        "Plato spires", 51.62, -9.38, 1.5, 3.0, True,
        "Sunrise over Plato, the peaks of its eastern wall throwing long "
        "pointed shadows across the smooth floor. They shorten as you watch."),
    ClairObscurEvent(
        "Rupes Recta dark", -21.8, -7.8, 1.0, 8.0, True,
        "The Straight Wall casting its shadow after local sunrise, drawing a "
        "110 km dark line across Mare Nubium."),
    ClairObscurEvent(
        "Rupes Recta bright", -21.8, -7.8, 1.0, 8.0, False,
        "The same scarp around local sunset, its face now turned to the Sun "
        "and shining as a bright line instead."),
)


def find_clair_obscur_events(start_local: datetime, days: int,
                             step_minutes: int = 30,
                             moon_alt_min: float = 5.0,
                             events: tuple = CLAIR_OBSCUR_EVENTS) -> list[dict]:
    """
    Find upcoming clair-obscur events: the hours in which each pattern of
    CLAIR_OBSCUR_EVENTS stands, filtered to the ones the observer can actually
    see. These are timed by illumination alone, so a scan over Sun altitude at
    the event's point finds them, and they are short - typically two to
    fifteen hours out of a lunation.

    One vectorized Skyfield evaluation serves the scan for every event: the
    subsolar point and the observer's Moon and Sun altitudes are computed once
    for the whole range, and each event only costs a spherical-triangle
    evaluation on top of that (see _body_altitude_at_feature). The samples fall
    on the clock-fixed grid (see _GRID_EPOCH), and the edges of what they catch
    are then placed to the minute (see _window_edges), so the times listed do
    not move with the minute the scan starts at.

    Parameters
    ----------
    start_local : datetime
        Timezone-aware start of the scan
    days : int
        Scan length in days (clamped to the bundled kernel range)
    step_minutes : int
        Sample spacing for the scan itself; the times of an occurrence found
        are placed to the minute afterwards, as in find_terminator_windows
    moon_alt_min : float or None
        Minimum Moon altitude at the observer site for an occurrence to count
        as visible. Occurrences with no visible part are dropped - at 0 as at
        any other height, the Moon then having to be over the horizon. None
        keeps every occurrence regardless of the observer's sky, its visible
        part, if any, being the part with the Moon over the horizon.
    events : tuple of ClairObscurEvent
        Events to scan for, by default the whole catalogue

    Returns
    -------
    list[dict]
        One dict per occurrence, in time order, with keys: "event" and
        "description" (from the catalogue), "lat" and "lon" (where to look),
        "start", "end" (UTC datetimes bounding the pattern), "peak" (UTC, the
        minute the illumination is closest to the middle of the event's
        window), "visible_start" and "visible_end" (the part of it with the
        Moon up, None when there is none), "peak_visible" (whether the Moon is
        up at "peak" itself), "sun_alt" (Sun altitude over the event at
        "peak", the illumination that forms the pattern), "highest" (UTC,
        where the Moon stands highest during the pattern) and "moon_alt" and
        "observer_sun_alt" (degrees there, not at "peak", so they describe the
        best moment to go out and never contradict moon_alt_min).

        An occurrence of no length is left out, as in find_terminator_windows,
        and one under way as the span starts begins there.
    """
    start_utc = _validate_supported_datetime(start_local)
    span_end = min(start_utc + timedelta(days=days), SKYFIELD_MOON_FRAME_END_UTC)
    grid_utc = _grid_start(start_utc, step_minutes)
    dts, t = _scan_times(grid_utc, (span_end - grid_utc) / timedelta(days=1), step_minutes)

    def sky_at(t) -> tuple:
        """Altitudes of the Moon and the Sun at the observer's site."""
        observer_at = _observer.at(t)
        return tuple(observer_at.observe(body).apparent().altaz(temperature_C="standard")[0].degrees
                     for body in (_moon, _sun))

    moon_alt, sun_alt_obs = sky_at(t)
    subsolar_lat, subsolar_lon = _sub_point(_sun, t, _moon.at(t))

    # What "visible" is measured against: the height asked for, or the horizon
    # when every occurrence is kept
    keep_all = moon_alt_min is None
    moon_alt_min = 0.0 if keep_all else moon_alt_min

    occurrences = []
    for event in events:
        sun_alt = _body_altitude_at_feature(subsolar_lat, subsolar_lon, event.lat, event.lon)
        rate = np.gradient(sun_alt)                 # degrees per step, at each sample

        def lit(altitude):
            return (altitude >= event.sun_alt_min) & (altitude <= event.sun_alt_max)

        def pattern_probe(from_utc, to_utc):
            times, t = _scan_times(from_utc, (to_utc - from_utc) / timedelta(days=1),
                                   _EDGE_STEP_MINUTES)
            return times, lit(_body_altitude_at_feature(
                *_sub_point(_sun, t, _moon.at(t)), event.lat, event.lon))

        def moon_probe(from_utc, to_utc):
            times, t = _scan_times(from_utc, (to_utc - from_utc) / timedelta(days=1),
                                   _EDGE_STEP_MINUTES)
            return times, sky_at(t)[0] >= moon_alt_min

        # The Sun climbs over a given point for half a lunation and sinks for
        # the other half, so the same altitude window is met twice; only the
        # half this event belongs to counts
        idx = np.flatnonzero(lit(sun_alt) & ((rate > 0) == event.rising))
        if idx.size == 0:
            continue

        middle = 0.5 * (event.sun_alt_min + event.sun_alt_max)
        for seg in _split_windows(idx):
            # The illumination is reported at the peak, but the observer's sky
            # is reported where the Moon stands highest during the pattern:
            # that is the moment worth going out for, and it is the same test
            # the moon_alt_min filter applies - so a listed occurrence can
            # never show a Moon altitude below it, which the peak could
            visible = seg[moon_alt[seg] >= moon_alt_min]
            if not keep_all and visible.size == 0:
                continue
            start, end = _window_edges(pattern_probe, dts, seg, span_end)
            start = max(start, start_utc)
            if not end > start:
                continue

            # The Sun climbs or sinks steadily over a step, so the moment it
            # stands at the middle is found from the rate at the nearest sample
            near = seg[np.argmin(np.abs(sun_alt[seg] - middle))]
            shift = round(step_minutes * float(middle - sun_alt[near]) / float(rate[near]))
            peak = min(max(dts[near] + timedelta(minutes=shift), start), end)

            # The part with the Moon up, no longer than the pattern itself
            visible_start = visible_end = None
            if visible.size:
                up_from, up_to = _window_edges(moon_probe, dts, visible, span_end)
                if min(up_to, end) >= max(up_from, start):
                    visible_start, visible_end = max(up_from, start), min(up_to, end)
                elif not keep_all:          # it had set before the span began
                    continue

            # A Moon sinking or climbing throughout stands highest at an end of
            # the pattern, which falls between samples, so both ends are asked
            # along with the peak
            at = [start, end, peak]
            moon_there, sun_there = sky_at(_timescale.from_datetimes(at))
            best = seg[np.argmax(moon_alt[seg])]
            highest, moon_highest, sun_highest = max(
                [(max(dts[best], start), moon_alt[best], sun_alt_obs[best])]
                + list(zip(at[:2], moon_there, sun_there)), key=lambda sky: sky[1])
            occurrences.append({
                "event": event.name,
                "description": event.description,
                "lat": event.lat,
                "lon": event.lon,
                "start": start,
                "end": end,
                "peak": peak,
                "highest": highest,
                "visible_start": visible_start,
                "visible_end": visible_end,
                "peak_visible": bool(moon_there[2] >= moon_alt_min),
                "sun_alt": float(sun_alt[near] + rate[near] * ((peak - dts[near])
                                                               / timedelta(minutes=step_minutes))),
                "moon_alt": float(moon_highest),
                "observer_sun_alt": float(sun_highest),
            })

    occurrences.sort(key=lambda o: o["peak"])
    return occurrences


# Lunar eclipses. Skyfield finds them and their magnitudes (eclipselib, after
# the Explanatory Supplement, with Danjon's 1% enlargement of the shadow - the
# one EARTH_SHADOW_ENLARGEMENT in the renderer follows), but not the moments
# the Moon's limb crosses the edges of the shadow. Those are found here from
# the same geometry, on a minute's grid either side of the greatest eclipse,
# and placed between the two minutes that straddle each.
LUNAR_ECLIPSE_KINDS = ("Penumbral", "Partial", "Total")
_ECLIPSE_HALF_SPAN = timedelta(hours=4, minutes=30)   # longer than half of any eclipse
_ECLIPSE_SOLAR_RADIUS_KM = 696340.0                   # eclipselib's
_ECLIPSE_MOON_RADIUS_KM = 1737.1
_EARTH_EQUATORIAL_RADIUS_KM = 6378.1366


def _eclipse_geometry(t):
    """
    The separation of the Moon's centre from the shadow's axis, and the
    Moon's, the umbra's and the penumbra's angular radii, as eclipselib has
    them, vectorized over a time array: radians, seen from the Earth's centre.
    """
    earth_at = _earth.at(t)
    earth_to_sun = earth_at.observe(_sun).apparent().position.km
    moon_to_earth = -(_moon.at(t) - earth_at).position.km
    sun_km = np.linalg.norm(earth_to_sun, axis=0)
    moon_km = np.linalg.norm(moon_to_earth, axis=0)
    cos = np.sum(earth_to_sun * moon_to_earth, axis=0) / (sun_km * moon_km)
    separation = np.arccos(np.clip(cos, -1.0, 1.0))
    pi_1 = 1.01 * _EARTH_EQUATORIAL_RADIUS_KM / moon_km
    pi_s = _EARTH_EQUATORIAL_RADIUS_KM / sun_km
    s_s = _ECLIPSE_SOLAR_RADIUS_KM / sun_km
    moon = np.arcsin(_ECLIPSE_MOON_RADIUS_KM / moon_km)
    return separation, moon, pi_1 + pi_s - s_s, pi_1 + pi_s + s_s


def eclipse_at(when_local: datetime) -> dict:
    """
    The lunar eclipse in progress at a moment, or None when there is none:
    "kind" (one of LUNAR_ECLIPSE_KINDS) and "magnitude" - the share of the
    Moon's diameter in the umbra for a partial or total eclipse, in the
    penumbra for a penumbral one, as eclipse tables give it. Seen from the
    Earth's centre, as they are.
    """
    t = _timescale.from_datetime(_validate_supported_datetime(when_local))
    separation, moon, umbra, penumbra = (float(x) for x in _eclipse_geometry(t))
    if separation >= penumbra + moon:
        return None
    if separation <= umbra - moon:
        kind = "Total"
    elif separation < umbra + moon:
        kind = "Partial"
    else:
        kind = "Penumbral"
    edge = penumbra if kind == "Penumbral" else umbra
    return {"kind": kind, "magnitude": (edge + moon - separation) / (2 * moon)}


def _crossings(dts: list, values: np.ndarray) -> list:
    """The moments a sampled quantity changes sign, placed between the samples."""
    found = []
    for i in np.flatnonzero(np.sign(values[:-1]) != np.sign(values[1:])):
        share = values[i] / (values[i] - values[i + 1])
        found.append(dts[i] + (dts[i + 1] - dts[i]) * float(share))
    return found


def find_lunar_eclipses(start_local: datetime, days: float) -> list[dict]:
    """
    The lunar eclipses over a span, as the observer would watch them. One going
    on as the span opens is among them, to the end of its penumbral part.

    Parameters
    ----------
    start_local : datetime
        Timezone-aware start of the span
    days : float
        Its length (clamped to the bundled kernel range)

    Returns
    -------
    list[dict]
        One per eclipse, in time order: "greatest" (UTC), "kind" (one of
        LUNAR_ECLIPSE_KINDS), "umbral_magnitude" and "penumbral_magnitude"
        (the share of the Moon's diameter in each at greatest eclipse),
        "contacts" - "P1", "U1", "U2", "U3", "U4", "P4", UTC, the moments
        the Moon's limb crosses the edges of the penumbra and the umbra,
        None for those a lesser eclipse does not reach - "moon_alt" and
        "observer_sun_alt" (degrees at the observer's site at greatest),
        and "visible_start" and "visible_end": the part of the eclipse,
        from P1 to P4, with the Moon above the observer's horizon, both None
        when it is below it throughout.
    """
    from skyfield import eclipselib
    start_utc = _validate_supported_datetime(start_local)
    end_utc = min(start_utc + timedelta(days=days), SKYFIELD_MOON_FRAME_END_UTC)
    # They are found by their greatest, which one going on may have behind it
    times, kinds, details = eclipselib.lunar_eclipses(
        _timescale.from_datetime(start_utc - _ECLIPSE_HALF_SPAN),
        _timescale.from_datetime(end_utc), _ephemeris)

    eclipses = []
    for i, greatest in enumerate(times.utc_datetime()):
        steps = int(2 * _ECLIPSE_HALF_SPAN / timedelta(minutes=1)) + 1
        dts = [greatest - _ECLIPSE_HALF_SPAN + timedelta(minutes=k) for k in range(steps)]
        t = _timescale.from_datetimes(dts)
        separation, moon, umbra, penumbra = _eclipse_geometry(t)

        def pair(values):
            found = _crossings(dts, values)
            return (found[0], found[-1]) if len(found) >= 2 else (None, None)

        p1, p4 = pair(separation - (penumbra + moon))
        if (p4 or greatest) < start_utc:
            continue                 # over before the span opens
        u1, u4 = pair(separation - (umbra + moon))
        u2, u3 = pair(separation - (umbra - moon))

        observer_at = _observer.at(t)
        moon_alt = observer_at.observe(_moon).apparent().altaz()[0].degrees
        up = [dt for dt, alt in zip(dts, moon_alt)
              if alt > 0.0 and p1 is not None and p1 <= dt <= p4]
        at_greatest = _observer.at(_timescale.from_datetime(greatest))
        eclipses.append({
            "greatest": greatest,
            "kind": LUNAR_ECLIPSE_KINDS[int(kinds[i])],
            "umbral_magnitude": float(details["umbral_magnitude"][i]),
            "penumbral_magnitude": float(details["penumbral_magnitude"][i]),
            "contacts": {"P1": p1, "U1": u1, "U2": u2, "U3": u3, "U4": u4, "P4": p4},
            "moon_alt": float(at_greatest.observe(_moon).apparent().altaz(temperature_C="standard")[0].degrees),
            "observer_sun_alt": float(at_greatest.observe(_sun).apparent().altaz(temperature_C="standard")[0].degrees),
            "visible_start": up[0] if up else None,
            "visible_end": up[-1] if up else None,
        })
    return eclipses


# Solar eclipses. Skyfield has no finder for these, so the new moons are searched
# for here, and the Moon's shadow followed past the Earth at each: whether it
# meets the Earth at all, and whether as its dark core, which is a total eclipse
# somewhere, or as the cone beyond the core's tip, an annular one. What the
# observer sees is another matter, worked out from the Sun and Moon in that sky.
# The Sun and the Moon are the sizes the renderer draws them, so a listed
# eclipse and its picture are the same one.
SOLAR_ECLIPSE_KINDS = ("Partial", "Annular", "Hybrid", "Total")
_ECLIPSE_SUN_RADIUS_KM = 695700.0                     # MoonRenderer.SUN_RADIUS_KM
_ECLIPSE_MOON_LIMB_KM = MOON_REFERENCE_RADIUS_M / 1000.0
# The dark core is cast by a Moon a little smaller, the Sun still shining
# through the valleys on the limb; the size NASA's catalogue tells the total
# eclipses from the annular ones by
_ECLIPSE_MOON_VALLEYS_KM = 0.272281 * 6378.137
# How near the Earth's centre, in equatorial radii, a shadow cone has to pass to
# touch the Earth, flattened as it is (Meeus, Astronomical Algorithms, ch. 54)
_ECLIPSE_EARTH_REACH = 0.9972
# The Sun's centre when its upper limb is on the horizon, refraction allowed
# for, as the almanac has it for sunrise and sunset
_SUNRISE_DEGREES = -50.0 / 60.0


def _moon_shadow_geometry(t) -> tuple:
    """
    The Moon's shadow at the Earth, vectorized over a time array: how far its
    axis passes from the Earth's centre, the radius of the penumbra there, that
    of the umbra - below zero for the dark core, above it past the core's tip -
    and how much smaller the umbra's is for each radius nearer the Moon. All in
    the Earth's equatorial radii.
    """
    earth_at = _earth.at(t)
    sun = earth_at.observe(_sun).apparent().position.km
    moon = earth_at.observe(_moon).apparent().position.km
    along = moon - sun
    sun_to_moon = np.linalg.norm(along, axis=0)
    along = along / sun_to_moon
    past_moon = -np.sum(moon * along, axis=0)         # from the Moon on to the Earth
    axis = np.linalg.norm(moon + past_moon * along, axis=0)
    sin_penumbra = (_ECLIPSE_SUN_RADIUS_KM + _ECLIPSE_MOON_LIMB_KM) / sun_to_moon
    sin_umbra = (_ECLIPSE_SUN_RADIUS_KM - _ECLIPSE_MOON_VALLEYS_KM) / sun_to_moon
    penumbra = (past_moon * sin_penumbra + _ECLIPSE_MOON_LIMB_KM) / np.sqrt(1 - sin_penumbra ** 2)
    umbra = (past_moon * sin_umbra - _ECLIPSE_MOON_VALLEYS_KM) / np.sqrt(1 - sin_umbra ** 2)
    radius = _EARTH_EQUATORIAL_RADIUS_KM
    return axis / radius, penumbra / radius, umbra / radius, sin_umbra / np.sqrt(1 - sin_umbra ** 2)


def _solar_eclipse_kind(axis: np.ndarray, umbra: np.ndarray, taper: np.ndarray) -> str:
    """
    The most an eclipse comes to anywhere on the Earth (one of
    SOLAR_ECLIPSE_KINDS), from the shadow sampled all through it: hybrid when
    it is total along part of its track and annular along the rest.
    """
    i = int(np.argmin(axis))
    if axis[i] >= _ECLIPSE_EARTH_REACH:
        # The axis misses, but the edge of the core may yet graze a pole
        if axis[i] >= _ECLIPSE_EARTH_REACH + abs(umbra[i]):
            return "Partial"
        return "Total" if umbra[i] < 0.0 else "Annular"
    track = np.flatnonzero(axis < _ECLIPSE_EARTH_REACH)
    # Where the track begins and ends the ground is as far from the Moon as the
    # Earth's centre; in between it stands nearer, and the core is wider there
    ends = max(umbra[track[0]], umbra[track[-1]])
    nearer = np.sqrt(np.maximum(0.0, 1.0 - axis[track] ** 2))
    if ends < 0.0:
        return "Total"
    return "Hybrid" if np.min(umbra[track] - nearer * taper[track]) < 0.0 else "Annular"


def _sun_covered(t) -> tuple:
    """
    The Sun and the Moon in the observer's sky, vectorized over a time array:
    the separation of their centres, the Sun's radius and the Moon's, and the
    Sun's altitude without refraction. Radians, the altitude degrees.
    """
    observer_at = _observer.at(t)
    sun = observer_at.observe(_sun).apparent()
    moon = observer_at.observe(_moon).apparent()
    return (sun.separation_from(moon).radians,
            np.arcsin(_ECLIPSE_SUN_RADIUS_KM / sun.distance().km),
            np.arcsin(_ECLIPSE_MOON_LIMB_KM / moon.distance().km),
            sun.altaz()[0].degrees)


def _solar_kind_here(separation: float, sun: float, moon: float) -> str:
    """What an eclipse of the Sun is at a moment in the observer's sky, from the radii and separation."""
    if separation > abs(moon - sun):
        return "Partial"
    return "Total" if moon >= sun else "Annular"


def solar_eclipse_at(when_local: datetime) -> dict:
    """
    The solar eclipse the observer has in the sky at a moment, or None when
    there is none, or the Sun is down: "kind" ("Partial", "Annular" or "Total")
    and "magnitude" - the share of the Sun's diameter hidden - both as they are
    at that moment.
    """
    t = _timescale.from_datetime(_validate_supported_datetime(when_local))
    separation, sun, moon, sun_alt = (float(x) for x in _sun_covered(t))
    # A hair of leeway, for the finder to lead to the very moment of sunset
    if separation >= sun + moon or sun_alt < _SUNRISE_DEGREES - 0.01:
        return None
    return {"kind": _solar_kind_here(separation, sun, moon),
            "magnitude": (sun + moon - separation) / (2 * sun)}


def _covered_share(separation: float, sun: float, moon: float) -> float:
    """The share of the Sun's disk the Moon's hides, from their radii and separation."""
    if separation >= sun + moon:
        return 0.0
    if separation <= abs(sun - moon):
        return min(1.0, (moon / sun) ** 2)
    # Two circular segments, one of each disk, either side of the line through
    # the points where their edges cross
    at_sun = math.acos((separation ** 2 + sun ** 2 - moon ** 2) / (2 * separation * sun))
    at_moon = math.acos((separation ** 2 + moon ** 2 - sun ** 2) / (2 * separation * moon))
    area = (sun ** 2 * (at_sun - math.sin(2 * at_sun) / 2)
            + moon ** 2 * (at_moon - math.sin(2 * at_moon) / 2))
    return area / (math.pi * sun ** 2)


def _least(dts: list, values: np.ndarray) -> datetime:
    """The moment a sampled quantity is least, placed between the samples by a parabola."""
    i = int(np.argmin(values))
    if not 0 < i < len(dts) - 1:
        return dts[i]
    before, at, after = (float(v) for v in values[i - 1:i + 2])
    return dts[i] + (dts[i + 1] - dts[i]) * ((before - after) / (2 * (before - 2 * at + after)))


def _solar_eclipse_here(dts: list) -> dict:
    """
    What the observer sees of a solar eclipse that falls within these moments,
    a minute apart, or None when nothing of it: see find_solar_eclipses, "here".
    """
    separation, sun, moon, sun_alt = _sun_covered(_timescale.from_datetimes(dts))
    partial = _crossings(dts, separation - (sun + moon))
    if len(partial) < 2:
        return None
    c1, c4 = partial[0], partial[-1]

    # The square of the separation, for it goes as a parabola does where the
    # separation itself comes to a point
    deepest = _least(dts, separation ** 2)
    i = int(np.argmin(separation))
    c2 = c3 = None
    if separation[i] < 2 * abs(moon[i] - sun[i]) + 0.05 * sun[i]:
        # Totality may be over within a minute, so it is looked for by seconds
        close = [deepest + timedelta(seconds=2 * k) for k in range(-240, 241)]
        separation, sun, moon, _ = _sun_covered(_timescale.from_datetimes(close))
        central = _crossings(close, separation - np.abs(moon - sun))
        if len(central) >= 2:
            c2, c3 = central[0], central[-1]

    # The deepest of it there is to see: at its greatest if the Sun is up then,
    # and otherwise as the Sun rises or sets with the eclipse going on
    edges = [when for when in _crossings(dts, sun_alt - _SUNRISE_DEGREES) if c1 < when < c4]
    moments = [c1, deepest, c4] + edges
    separations, suns, moons, altitudes = _sun_covered(_timescale.from_datetimes(moments))
    depth = (suns + moons - separations) / (2 * suns)
    up = altitudes > _SUNRISE_DEGREES
    seen = [k for k in range(len(moments)) if k >= 3 or up[k]]
    if not seen:
        return None
    best = max(seen, key=lambda k: depth[k])
    separation, sun, moon = float(separations[best]), float(suns[best]), float(moons[best])
    return {
        "greatest": moments[best],
        "sun_up_at_greatest": best == 1,
        "kind": _solar_kind_here(separation, sun, moon),
        "magnitude": float(depth[best]),
        "covered": _covered_share(separation, sun, moon),
        "sun_alt": float(_observer.at(_timescale.from_datetime(moments[best])).observe(_sun)
                         .apparent().altaz(temperature_C="standard")[0].degrees),
        "contacts": {"C1": c1, "C2": c2, "C3": c3, "C4": c4},
        "visible_start": c1 if up[0] else min(edges),
        "visible_end": c4 if up[2] else max(edges),
    }


def find_solar_eclipses(start_local: datetime, days: float) -> list[dict]:
    """
    The solar eclipses over a span, anywhere on the Earth, and what the
    observer sees of each. One going on as the span opens is among them, until
    it is over in the observer's sky, or on the Earth if nothing is seen of it.

    Parameters
    ----------
    start_local : datetime
        Timezone-aware start of the span
    days : float
        Its length (clamped to the bundled kernel range)

    Returns
    -------
    list[dict]
        One per eclipse, in time order: "greatest" (UTC, when the axis of the
        Moon's shadow passes nearest the Earth's centre), "kind" (one of
        SOLAR_ECLIPSE_KINDS, the most it comes to anywhere), "start" and "end"
        (UTC, when it begins and ends on the Earth), and "here", None when
        nothing of it is seen from the observer's site, or otherwise: "greatest"
        (UTC, when most of the Sun is hidden while it is up),
        "sun_up_at_greatest" (False when it is deeper still with the Sun below
        the horizon), "kind" (what it comes to there, "Partial", "Annular" or
        "Total"), "magnitude" and "covered" (the share of the Sun's diameter and
        of its area hidden then), "sun_alt" (degrees, then),
        "contacts" - "C1" to "C4", UTC, the Moon's limb meeting the Sun's, C2
        and C3 None unless it is total or annular, and whether or not the Sun
        is up - and "visible_start" and "visible_end", the part from C1 to C4
        with the Sun up.
    """
    from skyfield import searchlib
    start_utc = _validate_supported_datetime(start_local)
    end_utc = min(start_utc + timedelta(days=days), SKYFIELD_MOON_FRAME_END_UTC)

    def apart(t):
        """The Moon's angle from the Sun, from the Earth's centre: least at new moon."""
        earth = _earth.at(t)
        return (_sun.at(t) - earth).separation_from(_moon.at(t) - earth).degrees
    apart.step_days = 4.0

    # To within a minute or so, the grid below placing the rest. Past both ends,
    # for an eclipse that only just reaches into the span
    new_moons, separations = searchlib.find_minima(
        _timescale.from_datetime(start_utc - _ECLIPSE_HALF_SPAN),
        _timescale.from_datetime(end_utc + _ECLIPSE_HALF_SPAN), apart, epsilon=1.0 / 1440)

    eclipses = []
    for new_moon, separation in zip(new_moons.utc_datetime(), separations):
        # No eclipse anywhere with the Moon over 1.6 degrees from the Sun
        if separation > 1.7:
            continue
        steps = int(2 * _ECLIPSE_HALF_SPAN / timedelta(minutes=1)) + 1
        dts = [new_moon - _ECLIPSE_HALF_SPAN + timedelta(minutes=k) for k in range(steps)]
        axis, penumbra, umbra, taper = _moon_shadow_geometry(_timescale.from_datetimes(dts))
        on_earth = _crossings(dts, axis - (_ECLIPSE_EARTH_REACH + penumbra))
        if len(on_earth) < 2 or on_earth[0] > end_utc:
            continue
        here = _solar_eclipse_here(dts)
        if (on_earth[-1] if here is None else here["visible_end"]) < start_utc:
            continue
        eclipses.append({
            "greatest": _least(dts, axis ** 2),
            "kind": _solar_eclipse_kind(axis, umbra, taper),
            "start": on_earth[0],
            "end": on_earth[-1],
            "here": here,
        })
    return eclipses



def _horizon_crossings(found: tuple) -> list[datetime]:
    """
    UTC times of the genuine horizon crossings in a find_risings/find_settings
    result. Skyfield returns one time per day either way, flagged False on the
    days the Moon only came near the horizon without reaching it.
    """
    times, crossed = found
    return [t.utc_datetime() for t, ok in zip(times, crossed) if ok]

NAUTICAL_TWILIGHT_DEGREES = -12.0


def _is_up(target, when_utc: datetime, horizon_degrees: float = None) -> bool:
    """
    Whether a body stands above the horizon at that moment, decided the way
    the almanac decides where it rises and sets.

    Which is not simply an altitude above zero: the almanac takes the body as
    risen once its upper limb clears the horizon, refraction allowed for, and
    it writes both of those into the depth the body's centre has to reach
    rather than into the altitude - a Moon of its own apparent size half a
    degree below the horizon is already up. The altitude is therefore taken
    without refraction of its own, which would otherwise be counted twice, and
    the depth comes from the almanac itself. A depth given here is used as it
    stands, as the almanac uses it for twilight.
    """
    position = _observer.at(_timescale.from_datetime(when_utc)).observe(target).apparent()
    altitude = float(position.altaz()[0].degrees)
    if horizon_degrees is None:
        horizon_degrees = math.degrees(
            almanac.build_horizon_function(target)(position.distance()))
    return altitude > horizon_degrees


def _up_intervals(target, start_utc: datetime, end_utc: datetime,
                  horizon_degrees: float = None) -> list:
    """
    The spells a body spends above a horizon between two moments, clipped to
    them. The default horizon is the one an almanac uses, the body's upper limb
    touching it with refraction allowed for; giving a depth instead measures
    against that many degrees below it, as twilight is measured.
    """
    start = _timescale.from_datetime(start_utc)
    end = _timescale.from_datetime(end_utc)
    risings = _horizon_crossings(
        almanac.find_risings(_observer, target, start, end, horizon_degrees))
    settings = _horizon_crossings(
        almanac.find_settings(_observer, target, start, end, horizon_degrees))
    crossings = sorted([(t, True) for t in risings] + [(t, False) for t in settings])

    # A spell already under way when the span opens has no rising to start it.
    # Its first crossing is then a setting - and with no crossing at all, as
    # through a polar day or a Moon circling above the horizon for a week,
    # only where the body stands at the start can say which way round it is
    if crossings:
        up_from = None if crossings[0][1] else start_utc
    else:
        up_from = start_utc if _is_up(target, start_utc, horizon_degrees) else None

    intervals = []
    for when, rising in crossings:
        if rising and up_from is None:
            up_from = when
        elif not rising and up_from is not None:
            intervals.append((up_from, when))
            up_from = None
    if up_from is not None:
        intervals.append((up_from, end_utc))
    return intervals


def _upper_transits(start_utc: datetime, end_utc: datetime) -> list:
    """
    Every upper meridian crossing of the Moon between two moments, paired with
    the altitude it reaches there - the highest it stands that time round.
    """
    times, kinds = almanac.find_discrete(
        _timescale.from_datetime(start_utc), _timescale.from_datetime(end_utc),
        almanac.meridian_transits(_ephemeris, _moon, _observer_site))
    # meridian_transits marks 1 for the upper transit and 0 for the lower one,
    # the latter being the moment the Moon is furthest below the meridian
    upper = times[np.asarray(kinds) == 1]
    if not len(upper):
        return []
    altitudes = (
        _observer
        .at(upper)
        .observe(_moon)
        .apparent()
        .altaz(temperature_C="standard")[0]
    )
    return list(zip(upper.utc_datetime(), (float(a) for a in np.atleast_1d(altitudes.degrees))))


def _daily_illumination(start_utc: datetime, end_utc: datetime) -> list:
    """
    How much of the Moon's disc is lit, once for each day of the span. Each
    reading is taken at the middle of its day, so it stands for the night on
    either side of it rather than for one end of the day.
    """
    days = math.ceil((end_utc - start_utc) / timedelta(days=1))
    moments = [start_utc + timedelta(days=day, hours=12) for day in range(days)]
    moments = [moment for moment in moments if moment <= end_utc]
    if not moments:
        return []
    lit = almanac.fraction_illuminated(_ephemeris, 'moon', _timescale.from_datetimes(moments))
    return list(zip(moments, (float(f) for f in np.atleast_1d(lit))))


def find_visibility_chart(start_local: datetime, days: int,
                          moon_alt_min: float = None) -> VisibilityChart:
    """
    When the Moon and the Sun stand above the observer's horizon over the days
    following start_local, and when the Moon crosses the meridian.

    Parameters
    ----------
    start_local : datetime
        First moment of the span
    days : int
        Length of the span; trimmed where it would run past the dates the
        bundled kernels cover
    moon_alt_min : float, optional
        A Moon altitude in degrees to find the spells above as well, as
        moon_high - its centre that high, an observer's minimum (see
        PlanningMixin._moon_alt_min). Without one, or at 0 or below,
        moon_high is moon_up

    Returns
    -------
    VisibilityChart
        Spells and transits in UTC
    """
    start_utc = _validate_supported_datetime(start_local)
    end_utc = min(start_utc + timedelta(days=days), SKYFIELD_MOON_FRAME_END_UTC)
    moon_up = _up_intervals(_moon, start_utc, end_utc)
    moon_high = (moon_up if moon_alt_min is None or moon_alt_min <= 0.0
                 else _up_intervals(_moon, start_utc, end_utc, horizon_degrees=moon_alt_min))
    return VisibilityChart(
        start=start_utc,
        end=end_utc,
        moon_up=moon_up,
        sun_up=_up_intervals(_sun, start_utc, end_utc),
        sun_twilight=_up_intervals(_sun, start_utc, end_utc,
                                   horizon_degrees=NAUTICAL_TWILIGHT_DEGREES),
        transits=_upper_transits(start_utc, end_utc),
        illumination=_daily_illumination(start_utc, end_utc),
        moon_high=moon_high,
    )


def sun_altitude_at(subsolar_lat: float, subsolar_lon: float, lat_deg: float, lon_deg: float) -> float:
    """
    Sun altitude above the local horizon at a selenographic point, in degrees:
    negative in lunar night, 0 at sunrise or sunset, 90 with the Sun overhead.
    It is what sets shadow length there - a shadow is its caster's height
    divided by the tangent of this angle.
    """
    return float(_body_altitude_at_feature(
        np.asarray(subsolar_lat), np.asarray(subsolar_lon),
        lat_deg, lon_deg))


def calculate_moon_ephemeris(dt_local: datetime, parallactic_mode: bool) -> MoonEphemeris:

    dt_utc = _validate_supported_datetime(dt_local)
    time = _timescale.from_datetime(dt_utc)

    earth_at = _earth.at(time)
    moon_at = _moon.at(time)
    sun_at = _sun.at(time)
    observer_at = _observer.at(time)

    moon_topo = observer_at.observe(_moon).apparent()
    sun_topo = observer_at.observe(_sun).apparent()

    moon_radec = moon_topo.radec(epoch="date")
    sun_radec = sun_topo.radec(epoch="date")
    moon_ra, moon_dec = moon_radec[:2]
    moon_ra_deg = moon_ra.hours * 15.0
    moon_dec_deg = moon_dec.degrees

    # In non-parallactic-mount mode we rotate the view basis to follow the zenith, so the
    # parallactic angle q is applied as a rotation of the Moon-relative view basis. In
    # parallactic-mount mode we keep celestial north "up" in the view frame (no field
    # rotation to follow the zenith), so the view-basis rotation is computed with q = 0.
    if parallactic_mode:
        q_deg = 0.0
    else:
        moon_hour_angle = moon_topo.hadec()[0]
        moon_hour_angle_deg = moon_hour_angle.hours * 15.0
        q_deg = _parallactic_angle_deg(moon_hour_angle_deg, moon_dec_deg, _observer_lat)

    moon_alt, moon_az = moon_topo.altaz(temperature_C="standard")[:2]

    elongation = moon_topo.separation_from(sun_topo).degrees
    bright_limb_angle_deg = position_angle_of(moon_radec, sun_radec).degrees - q_deg
    # Geometric geocentric positions differ from apparent ones by arcseconds,
    # far below the 0.5-degree phase-name bins, and skip two observe() chains.
    phase_name = _phase_name(moon_at - earth_at, sun_at - earth_at)

    # Pre-compute rotation matrices once; reused for libration, colongitude, and view matrix.
    R_moon = _moon_frame.rotation_at(time)
    R_equator = true_equator_and_equinox_of_date.rotation_at(time)

    earth_from_moon = earth_at - moon_at
    observer_from_moon = observer_at - moon_at
    libr_lat_geo, libr_lon_geo = _latlon_from_icrf(earth_from_moon.position.au, R_moon)
    libr_lat_topo, libr_lon_topo = _latlon_from_icrf(observer_from_moon.position.au, R_moon)

    sun_from_moon = sun_at - moon_at
    sun_lat_moon, sun_lon_moon = _latlon_from_icrf(sun_from_moon.position.au, R_moon)
    colongitude = _colongitude_from_subsolar_longitude(sun_lon_moon)

    # Phase angle is the Sun-Moon-observer angle; both direction vectors are
    # already available, so avoid phase_angle()'s internal Sun re-evaluation.
    sun_dir_au = sun_from_moon.position.au
    observer_dir_au = observer_from_moon.position.au
    phase_angle_deg = math.degrees(math.atan2(
        np.linalg.norm(np.cross(sun_dir_au, observer_dir_au)),
        np.dot(sun_dir_au, observer_dir_au),
    ))
    moon_distance_km = observer_from_moon.distance().km
    sun_distance_km = sun_topo.distance().km
    rotation_matrix = _rotation_matrix(R_moon, R_equator, moon_ra_deg, moon_dec_deg, q_deg)

    return MoonEphemeris(
        az=moon_az.degrees,
        alt=moon_alt.degrees,
        ra=moon_ra_deg,
        dec=moon_dec_deg,
        distance=moon_distance_km,
        sun_distance=sun_distance_km,
        phase_angle=phase_angle_deg,
        age_days=_moon_age_days(time),
        bright_limb_angle=_wrap_signed_degrees(bright_limb_angle_deg),
        libr_long_geo=_wrap_signed_degrees(libr_lon_geo),
        libr_lat_geo=libr_lat_geo,
        libr_long_topo=_wrap_signed_degrees(libr_lon_topo),
        libr_lat_topo=libr_lat_topo,
        elongation=elongation,
        phase_name=phase_name,
        colongitude=colongitude,
        subsolar_lat=sun_lat_moon,
        subsolar_lon=_wrap_signed_degrees(sun_lon_moon),
        rotation_matrix=rotation_matrix,
        earth_distance=float(earth_from_moon.distance().km),
    )
