"""
PlanningMixin: the dialogs that answer when to observe, for MoonRenderer.

Three of them, and one shape between two. The rise-and-set chart draws a month
of the observer's nights with the Moon laid over them. The clair-obscur finder
lists the light-and-shadow shapes the terminator draws, and the observation
planner lists the windows when one named feature is worth looking at - by the
Sun standing low over it, or by libration turning it into view. The last two ask
different questions of different parts of astro and put the answers in the same
window, which is built once here (_results_frame) and filled by each of them
with what is its own.

What they find is worth keeping, being the nights to put in a diary, so all
three can hand their results to the clipboard, a spreadsheet or a calendar file.

Nothing here works anything out about the sky: every one of them asks astro and
lays out what comes back.
"""

import io
import csv
import math
import zlib
import tkinter as tk
from tkinter import ttk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Callable, NamedTuple, Optional

from moonrtx import astro
from moonrtx.display import ToolTip, _work_area
from moonrtx.shared_types import MoonFeature


class ResultsFrame(NamedTuple):
    """
    The parts of a results dialog that its caller fills in.

    Built by DialogsMixin._results_frame, which puts up the window and
    everything the two results dialogs have in common and leaves these for
    whichever of them asked: the row the filters go in, the pieces of text
    that change with what is listed, the list itself, and the way to shut the
    window - which the buttons and the Escape key share.
    """
    win: tk.Toplevel
    frame: tk.Frame
    controls: tk.Frame
    description: tk.StringVar
    header: tk.StringVar
    listbox: tk.Listbox
    close: Callable[[], None]
    caption: tk.StringVar           # the line at the top, given at first by the caller


class PlanningMixin:
    """Mixin providing the when-to-observe dialogs for MoonRenderer."""

    # Observation planner filter settings. In terminator mode a feature is
    # worth observing while the Sun stands 0-12 degrees above it (terrain lit,
    # shadows long); in libration mode it only has to be lit at all, since
    # what is being ranked is how far libration turns it into view. Both need
    # the Moon usefully above the observer's horizon.
    # See astro.find_terminator_windows / astro.find_libration_windows.
    PLANNER_SCAN_DAYS = 60
    PLANNER_SUN_ALT_MAX = 12.0
    PLANNER_LIBRATION_SUN_ALT_MIN = 3.0
    PLANNER_MAX_RESULTS = 20
    # How far the Sun has to be under the observer's horizon for the sky to
    # count as dark: nautical twilight, where the Sky column turns to night
    PLANNER_DARK_SUN_ALT = -12.0
    # The planner's "same lighting as now": how far ahead it looks - the match
    # comes round once a lunation, and is up in the observer's sky in only some
    # of them - how near the Sun's altitude has to come to the one it has now,
    # and how far under a feature's horizon the Sun can be before there is no
    # lighting to match, only night (see astro.find_same_lighting_windows)
    PLANNER_SAME_LIGHT_DAYS = 365
    PLANNER_SAME_LIGHT_TOLERANCE = 1.0
    PLANNER_SAME_LIGHT_NIGHT = -5.0

    # Clair-obscur finder. The events last hours, so the scan reaches over
    # several lunations to find ones that are actually up at the observer's
    # site, at a step fine enough to place a four-hour window.
    # See astro.find_clair_obscur_events.
    # Rise and set chart. A month of rows shows the whole cycle of the Moon
    # drifting later each night and back again. See astro.find_visibility_chart.
    VISIBILITY_CHART_DAYS = 30
    VISIBILITY_ROW_LEADING = 1  # pixels of air a row has beyond its lettering
    VISIBILITY_HOUR_CELLS = 3.5  # character cells of the row font, per hour
    VISIBILITY_DAY_START = 12   # rows run midday to midday, so a night is one row
    VISIBILITY_COLOURS = {
        "day": "#cfe0f5",       # Sun up
        "twilight": "#5f7ea8",  # Sun down but less than 12 degrees under
        "night": "#101a2b",     # dark: the Sun past nautical twilight
        "moon": "#f0c419",      # the Moon at least as high as asked (see _moon_alt_min)
        "moon_low": "#9c8530",  # and above the horizon, but lower than that
        "moon_edge": "#8a6d00",
        "transit": "#ffffff",
        "grid": "#46587a",
        "today": "#c02020",
        "lit": "#fdfbe8",       # the sunlit part of the phase icon
        "unlit": "#39414f",
        "limb": "#707070",
    }

    CLAIR_OBSCUR_SCAN_DAYS = 120
    # Eclipse finder: how far ahead it looks. Two to five eclipses of the Moon
    # come a year, and as many of the Sun, and only some are up in a given sky,
    # so a decade gives a list worth having. See astro.find_lunar_eclipses and
    # astro.find_solar_eclipses.
    ECLIPSE_SCAN_YEARS = 10
    CLAIR_OBSCUR_STEP_MINUTES = 30
    CLAIR_OBSCUR_ALL_EVENTS = "All events"
    # Filters last chosen in the dialog. Declared on the class so the first
    # opening has defaults; changing one stores it on the instance, so both hold
    # for the rest of the session - and into the next run, these and the other
    # choices below being written down when the window closes (see
    # renderer_settings).
    _clair_obscur_filter = CLAIR_OBSCUR_ALL_EVENTS
    _clair_obscur_visible_only = True
    # How high the Moon has to stand in the observer's sky for a time to count:
    # the observation planner's windows, the graph's strips of them, and the
    # clair-obscur finder's visible events. One setting for all of them, being
    # the site's - trees, roofs, the seeing low down - rather than any one
    # window's, set in either window and kept the same way. Whole degrees,
    # which is as finely as a horizon of trees or roofs is known, up to
    # MOON_ALT_MIN_MAX, past which few nights would qualify anywhere
    _moon_alt_min = 5
    MOON_ALT_MIN_MAX = 80
    # The eclipse finder's, kept the same way: whether it lists the eclipses of
    # the "moon" or of the "sun", only the ones seen from the observer's place,
    # and the penumbral ones of the Moon among them, which are hard to see
    _eclipse_of = "moon"
    _eclipse_visible_only = True
    _eclipse_penumbral = True
    # The observation planner's dark-sky filter, kept the same way. The feature
    # graph reads it too, so its window strips mark what the planner lists
    _planner_dark_only = False
    # Whether the feature's name is put on the Moon, kept the same way - one
    # setting behind the box of that name in the planner and in the graph, so
    # each opens as the other was left (see _label_on_moon_box)
    _label_on_moon = True
    # The feature graph's choices, kept the same way: what a click does to the
    # view, and the span of the time axis
    _graph_view = "keep"
    # Whether the Moon's altitude in the observer's sky is drawn as a curve.
    # Off to begin with - the graph is opened for the Sun and the libration,
    # and the ribbon already says when the Moon is up
    _graph_show_moon_alt = False
    _graph_span = PLANNER_SCAN_DAYS
    # Where the planning windows were left, and how tall the graph's plot was
    # dragged to, are kept by DialogsMixin._window_memory under these names
    VISIBILITY_WINDOW = "visibility"
    CLAIR_OBSCUR_WINDOW = "clair_obscur"
    ECLIPSE_WINDOW = "eclipses"
    PLANNER_WINDOW = "planner"
    GRAPH_WINDOW = "graph"

    # Feature graph. Same span as the observation planner it is opened from,
    # so the two agree on what "the next while" means; a coarser step than the
    # planner's default since a 60-day line plot has no use for hour-level
    # wiggle. See astro.sample_feature_series / PlanningMixin.feature_graph_dialog.
    GRAPH_DAYS = PLANNER_SCAN_DAYS
    GRAPH_STEP_MINUTES = 120
    # Spans the time axis can be set to, the first of them the default. The
    # shorter the span the finer the sampling (GRAPH_STEP_MINUTES scaled with
    # it), so a curve stretched across a zoomed plot stays smooth
    GRAPH_SPANS = (GRAPH_DAYS, 15, 5)
    # Spans the mouse wheel zooms through, a notch at a time, longest first.
    # Whole days, as the buttons' spans are, and those among them so the
    # buttons show where the wheel has got to
    GRAPH_ZOOM_SPANS = (GRAPH_DAYS, 45, 30, 20, 15, 10, 7, 5, 3, 2, 1)
    # Share of the screen's width the plot fills. Libration cycles once a
    # lunation, so a click that lands even a few days off its intended date
    # can recentre on a very differently-presented feature; the wider the
    # plot, the smaller that miss is in real time, not just on screen.
    GRAPH_WIDTH_FRACTION = 0.9
    # How much a window's edge must be worth on screen before the graph asks
    # for it to the minute: pixels per hour of plot, an hour being the step the
    # planner's windows are found at. Below this an edge moves by less than a
    # line's width and the scan is left coarse, which matters because the graph
    # runs it again on every zoom, page and change of span - at 60 days that
    # saves about a third of a second a redraw (see astro.find_terminator_windows)
    GRAPH_REFINE_MIN_PX = 2.0
    # Plot height, in lines of the axis font: the height the window opens at,
    # and the shortest it can be dragged to
    GRAPH_PLOT_LINES = 18
    # How long the dragging has to stop for before the plot is drawn again at
    # the new height
    GRAPH_RESIZE_MS = 200
    # The lowest the altitude axis goes, for a feature whose libration goes
    # lower still (see _graph_alt_range). Below it the Sun curve only says the
    # feature is in lunar night, however deep, and a near-side feature's
    # libration never gets there - around -10° at most, for one on the limb -
    # so the room goes to the 0-12° terminator band instead. A curve under the
    # bottom is left out rather than pinned to the edge, where it would read as
    # standing at the bottom.
    GRAPH_ALT_MIN = -30
    # How far the points the curves are measured from wander, in degrees (see
    # _graph_alt_range): the subsolar point from the lunar equator, the Moon's
    # equator being tilted 1.54 degrees to the ecliptic; and the sub-Earth
    # point from the middle of the disk. Measured over 1900-2050, the
    # geocentric sub-Earth point fills a rectangle, 6.87 either way in
    # latitude and 8.14 in longitude, corners and all - the two librations
    # having periods of their own, every pairing of them comes round. The
    # observer's place on Earth moves it up to a degree further, any way:
    # the Earth's radius seen from the Moon at perigee
    GRAPH_SUBSOLAR_LAT_MAX = 1.6
    GRAPH_SUBEARTH_LAT_MAX = 6.9
    GRAPH_SUBEARTH_LON_MAX = 8.2
    GRAPH_OBSERVER_PARALLAX = 1.03
    # The longest the altitude axis can be and still be gridded every 10
    # degrees; a longer one is gridded every 30
    GRAPH_ALT_FINE_SPAN = 60
    GRAPH_COLOURS = {
        "sun_alt": "#e8a33d",     # Sun altitude over the feature
        "earth_alt": "#1c6fb0",   # libration figure of merit (Earth altitude)
        # The Moon's altitude in the observer's sky, at the shorter spans. Not
        # the ribbon's yellow, which beside the Sun curve's orange reads as the same
        "moon_alt": "#8e44ad",
        "zero": "#8a8a8a",        # the feature's own horizon / limb
        "threshold": "#c0602a",   # the terminator planner's Sun altitude cap
        "grid": "#d0d0d0",
        # The readout of the moment under the pointer: the line under the plot
        # and the time over it, one colour for the two
        "readout": "#a06010",
        "today": "#c02020",
        "day": "#cfe0f5",
        "twilight": "#5f7ea8",
        "night": "#101a2b",
        "moon": "#f0c419",
        # The observation planner's two lists, marked on the time axis. Far
        # apart in lightness as well as hue, since their windows often overlap
        # and the two strips sit directly on top of each other
        "terminator_window": "#7ddc5a",
        "libration_window": "#146b2e",
    }

    def visibility_chart_dialog(self):
        """
        Chart when the Moon is up over the coming month, a row to the day, laid
        over the darkness of the observer's own sky.

        Rise and set alone do not say whether a night is worth anything: a Moon
        that clears the horizon at noon is no use to anybody. So the row is
        painted with the Sun first - daylight, twilight, then nautical dark
        - and the Moon's own spell laid on top of it, leaving the nights it is
        up in darkness to be picked out at a glance. Clicking anywhere in the
        chart takes the app to that moment.
        """
        if self.rt is None:
            return

        def before_close():
            stop_following()
            stop_following_moon_alt()

        win, main_frame, on_close = self._dialog_window("Moon rise and set",
                                                        remember=self.VISIBILITY_WINDOW,
                                                        before_close=before_close)

        colours = self.VISIBILITY_COLOURS
        font = ('Consolas', 8)
        head_font = ('Consolas', 8, 'bold')

        # Every measurement below is taken from the font rather than written in
        # pixels. A font asked for in points follows the display's dots per inch
        # - at 300% scaling it is three times what it is at 100% - while a number
        # of pixels follows nothing. Written in pixels the rows came out shorter
        # than the lettering standing in them and the columns narrower than the
        # times filling them, so on such a screen the chart collapsed into
        # overlapping text. Taken from the font, it holds its proportions at any
        # scaling, and at 100% it comes to within a few pixels of the pixel
        # counts these replace.
        metrics = tkfont.Font(font=font)
        head_metrics = tkfont.Font(font=head_font)
        cell_w = metrics.measure('0')       # one cell of the fixed-pitch row font
        line_h = metrics.metrics('linespace')
        pad = max(2, round(cell_w * 2 / 3))  # the air around a piece of lettering

        row_h = line_h + self.VISIBILITY_ROW_LEADING
        head_h = line_h + pad - 1
        bar_pad = max(1, row_h // 4)        # over and under the Moon-up bar
        hour_w = max(1, round(cell_w * self.VISIBILITY_HOUR_CELLS))

        date_w = metrics.measure('Fri 14 Aug') + 2 * pad + cell_w
        chart_w = 24 * hour_w
        # Title, column width, and how many characters to nudge the title by:
        # the values are right-aligned in their columns, so a title shorter or
        # longer than them does not sit over them squarely on its own. A column
        # is as wide as the wider of its title and the times it holds.
        columns = tuple(
            (title,
             max(metrics.measure('00:00'), head_metrics.measure(title)) + 2 * cell_w,
             nudge)
            for title, nudge in (("Rise", -1), ("Transit", 1), ("Set", -1), ("Max", -1)))
        chart_x = date_w
        table_x = chart_x + chart_w + 2 * cell_w
        phase_x = table_x + sum(w for _, w, _ in columns)
        phase_w = row_h + 2 * cell_w
        width = phase_x + phase_w
        rule = max(1, cell_w // 3)          # the line marking the moment on show

        canvas = tk.Canvas(main_frame, width=width,
                           height=head_h + self.VISIBILITY_CHART_DAYS * row_h + pad // 2,
                           highlightthickness=0, bg=win.cget('bg'))
        canvas.pack()

        # Where the chart currently sits. "first_date" is the night the top row
        # stands for, which the arrows move and Reset takes back to the clock;
        # "rows" is zero while nothing is drawn, as when a page falls outside
        # the dates the kernels cover
        span = {"first_date": None, "rows": 0}

        def hour_of(moment) -> float:
            """
            Where a moment falls along a row, in hours from its left edge.

            Rows run from midday to midday rather than midnight to midnight, so
            that a night belongs to one row entire. Cut at midnight instead, the
            nights split in two would be the ones with the Moon up across it -
            which is when it rides highest and is most worth having.
            """
            wall_clock = moment.hour + moment.minute / 60.0 + moment.second / 3600.0
            return (wall_clock - self.VISIBILITY_DAY_START) % 24.0

        def row_of(moment) -> int:
            """Which row a moment belongs to, the row being a night, not a date."""
            night = (moment - timedelta(hours=self.VISIBILITY_DAY_START)).date()
            return (night - span["first_date"]).days

        def midday_on(date):
            """The moment a row opens: midday on the date it is labelled with."""
            return self.from_observer_clock(
                datetime.combine(date, datetime.min.time())
                + timedelta(hours=self.VISIBILITY_DAY_START))

        def x_of(hour: float) -> float:
            return chart_x + hour * hour_w

        def y_of(row: int) -> int:
            return head_h + row * row_h

        def phase_icon(centre_y: int, lit_fraction: float, waxing: bool):
            """
            Draw the Moon as it is lit, at the given height in the phase column.

            The terminator is the edge of the lit hemisphere seen side on, so it
            projects to a half-ellipse whose width follows the phase: widest at
            new and full, closing to nothing at the quarters. Half the disc is
            painted lit and that ellipse then either eats into it, leaving a
            crescent, or fills out beside it, leaving a gibbous disc.
            """
            radius = (row_h - pad) // 2
            centre_x = phase_x + phase_w // 2
            box = (centre_x - radius, centre_y - radius, centre_x + radius, centre_y + radius)
            canvas.create_oval(*box, fill=colours["unlit"], outline="")
            # Waxing lights the western limb, the side the Sun is on for the
            # first half of the month - on the right as an observer north of the
            # equator sees it, and on the left from south of it, where the Moon
            # stands the other way up
            lit_right = waxing if self.observer.lat >= 0.0 else not waxing
            canvas.create_arc(*box, start=-90 if lit_right else 90, extent=180,
                              style=tk.PIESLICE, fill=colours["lit"], outline="")
            gibbous = lit_fraction > 0.5
            terminator = radius * abs(2.0 * lit_fraction - 1.0)
            ellipse = (centre_x - terminator, centre_y - radius,
                       centre_x + terminator, centre_y + radius)
            canvas.create_oval(*ellipse, outline="",
                               fill=colours["lit"] if gibbous else colours["unlit"])
            # Only half that ellipse divides light from dark - the other half
            # falls inside whichever the fill just extended, where there is no
            # edge to draw. It is stroked because within a few days of new or
            # full the sliver it cuts off is thinner than a pixel at this size,
            # and a run of dates would otherwise all render as flatly full
            if terminator >= 1.0:
                canvas.create_arc(*ellipse, start=90 if lit_right == gibbous else -90,
                                  extent=180, style=tk.ARC, outline=colours["limb"])
            canvas.create_oval(*box, fill="", outline=colours["limb"])

        now_marker = []

        def draw_now_marker():
            """A line down the chart at the moment the app is showing."""
            for item in now_marker:
                canvas.delete(item)
            now_marker.clear()
            if not span["rows"]:
                return
            row = row_of(self.dt_local)
            if not 0 <= row < span["rows"]:
                return
            x_now = x_of(hour_of(self.dt_local))
            now_marker.append(canvas.create_line(x_now, y_of(row), x_now, y_of(row) + row_h,
                                                 fill=colours["today"], width=rule))

        def redraw():
            """Draw the chart afresh over the span it currently sits on."""
            canvas.delete('all')
            now_marker.clear()
            span["rows"] = 0

            first_date = span["first_date"]
            try:
                chart = astro.find_visibility_chart(midday_on(first_date),
                                                    self.VISIBILITY_CHART_DAYS,
                                                    moon_alt_min=self._moon_alt_min)
            except ValueError as e:
                # This page falls outside the bundled ephemeris kernel range.
                # The date it was asked for is kept, so paging back off the end
                # returns to where it came from rather than to the clock
                canvas.config(height=3 * line_h + 2 * pad)
                canvas.create_text(pad, pad, text=str(e), anchor='nw',
                                   width=width - 2 * pad, font=font)
                return

            # The span is trimmed where it would run past the dates the kernels
            # cover, so the last rows are dropped rather than drawn empty
            rows = max(1, min(self.VISIBILITY_CHART_DAYS,
                              -((chart.start - chart.end).days)))
            span["rows"] = rows
            canvas.config(height=head_h + rows * row_h + pad // 2)

            def pieces(spells: list) -> list:
                """
                Cut spells into per-row runs of hours. A spell carrying over the
                midday a row ends at belongs to both rows it touches, so it is
                drawn as one piece on each rather than wrapping round.
                """
                out = []
                for start_utc, end_utc in spells:
                    start = self.in_observer_clock(start_utc)
                    end = self.in_observer_clock(end_utc)
                    for row in range(row_of(start), row_of(end) + 1):
                        if 0 <= row < rows:
                            from_hour = hour_of(start) if row == row_of(start) else 0.0
                            to_hour = hour_of(end) if row == row_of(end) else 24.0
                            if to_hour > from_hour:
                                out.append((row, from_hour, to_hour))
                return out

            def band(row: int, from_hour: float, to_hour: float, fill: str):
                canvas.create_rectangle(x_of(from_hour), y_of(row),
                                        x_of(to_hour), y_of(row) + row_h,
                                        fill=fill, outline="")

            # Hour scale along the top, every three hours, reading from the
            # midday a row opens at round to the midday it closes at
            for hour in range(0, 25, 3):
                clock = (self.VISIBILITY_DAY_START + hour) % 24
                canvas.create_text(x_of(hour), head_h - pad, text=f"{clock:02d}",
                                   font=font, anchor='s')

            # Night first, then the lighter spells over it: the Sun above the
            # horizon is also above the twilight depth, so day paints last
            for row in range(rows):
                band(row, 0.0, 24.0, colours["night"])
            for row, a, b in pieces(chart.sun_twilight):
                band(row, a, b, colours["twilight"])
            for row, a, b in pieces(chart.sun_up):
                band(row, a, b, colours["day"])

            for hour in range(3, 24, 3):
                canvas.create_line(x_of(hour), head_h, x_of(hour), head_h + rows * row_h,
                                   fill=colours["grid"])

            # The Moon's whole spell above the horizon in the duller colour, and
            # over it, brighter, the part of it at least as high as the planner
            # and the finder ask (see _moon_alt_min): the stretch of the night
            # worth going out for
            for spells, colour in ((chart.moon_up, colours["moon_low"]),
                                   (chart.moon_high, colours["moon"])):
                for row, a, b in pieces(spells):
                    canvas.create_rectangle(x_of(a), y_of(row) + bar_pad,
                                            x_of(b), y_of(row) + row_h - bar_pad,
                                            fill=colour, outline=colours["moon_edge"])
            high_label.config(text=f"Moon at least {self._moon_alt_min:g}°")

            # Per-row times: the rise and set of the night that row stands for,
            # which is the pair belonging together far more often than the two
            # an almanac lists against a calendar date. A spell already under
            # way when the chart opens, or still running when it closes, was
            # clipped to the span - those ends are where the chart stops rather
            # than where the Moon crossed, so are not listed
            rise_on, set_on = {}, {}
            for start_utc, end_utc in chart.moon_up:
                if start_utc > chart.start:
                    rise = self.in_observer_clock(start_utc)
                    rise_on.setdefault(row_of(rise), rise)
                if end_utc < chart.end:
                    setting = self.in_observer_clock(end_utc)
                    set_on.setdefault(row_of(setting), setting)
            transit_on = {}
            for when_utc, altitude in chart.transits:
                local = self.in_observer_clock(when_utc)
                row = row_of(local)
                transit_on.setdefault(row, (local, altitude))
                if 0 <= row < rows and altitude > 0.0:
                    canvas.create_line(x_of(hour_of(local)), y_of(row) + bar_pad,
                                       x_of(hour_of(local)), y_of(row) + row_h - bar_pad,
                                       fill=colours["transit"])

            # How much of the disc is lit through each night, and which way it
            # is going: the fraction alone cannot say waxing from waning, so the
            # night after tells, or the one before for the last row of the chart.
            # Each reading is taken at the middle of its span, which with rows
            # running midday to midday is the middle of the night itself
            lit_on = {}
            readings = chart.illumination
            for i, (_, fraction) in enumerate(readings):
                if i + 1 < len(readings):
                    waxing = readings[i + 1][1] >= fraction
                elif i > 0:
                    waxing = fraction >= readings[i - 1][1]
                else:
                    waxing = True
                lit_on[i] = (fraction, waxing)

            x = table_x
            for title, column_w, nudge in columns:
                canvas.create_text(x + column_w - pad + nudge * cell_w, head_h - pad,
                                   text=title, font=head_font, anchor='se')
                x += column_w
            canvas.create_text(phase_x + phase_w // 2, head_h - pad, text="Lit",
                               font=head_font, anchor='s')

            for row in range(rows):
                date = first_date + timedelta(days=row)
                centre = y_of(row) + row_h // 2
                canvas.create_text(date_w - 2 * pad, centre, text=f"{date:%a %d %b}",
                                   font=font, anchor='e')
                transit = transit_on.get(row)
                values = (
                    f"{rise_on[row]:%H:%M}" if row in rise_on else "-",
                    f"{transit[0]:%H:%M}" if transit else "-",
                    f"{set_on[row]:%H:%M}" if row in set_on else "-",
                    f"{transit[1]:+.0f}°" if transit else "-",
                )
                x = table_x
                for (_, column_w, _), value in zip(columns, values):
                    canvas.create_text(x + column_w - pad, centre, text=value,
                                       font=font, anchor='e')
                    x += column_w
                if row in lit_on:
                    phase_icon(centre, *lit_on[row])

            draw_now_marker()

        def go_to(event):
            """Take the app to the moment clicked in the chart."""
            row = (event.y - head_h) // row_h
            # Nothing is drawn when rows is zero, so this turns clicks away too
            if not 0 <= row < span["rows"] or not chart_x <= event.x <= chart_x + chart_w:
                return
            hours = (event.x - chart_x) / hour_w
            date = span["first_date"] + timedelta(days=int(row))
            self._go_to_moment(midday_on(date) + timedelta(hours=hours))
            draw_now_marker()

        canvas.bind('<Button-1>', go_to)

        legend = tk.Frame(main_frame)
        legend.pack(fill=tk.X, pady=(2 * pad, 0))
        legend_labels = []
        # The first label says the height in force, written again with every
        # drawing (see redraw), the planner or the finder able to change it
        for text, colour in ((f"Moon at least {self._moon_alt_min:g}°", colours["moon"]),
                             ("Moon lower", colours["moon_low"]), ("Daylight", colours["day"]),
                             ("Twilight", colours["twilight"]), ("Dark", colours["night"])):
            swatch = tk.Frame(legend, bg=colour, width=row_h, height=line_h - bar_pad,
                              highlightthickness=1, highlightbackground="#808080")
            swatch.pack(side=tk.LEFT)
            swatch.pack_propagate(False)
            label = tk.Label(legend, text=text, font=font)
            label.pack(side=tk.LEFT, padx=(max(1, cell_w // 2), cell_w + pad))
            legend_labels.append(label)
        high_label = legend_labels[0]
        # Short, so the legend with both Moon entries stays within the chart's
        # width rather than widening the window past it
        tk.Label(legend, text="Click to go there", font=font,
                 fg='#606060').pack(side=tk.LEFT)
        def page(days: int):
            """
            Move the chart on by a span, without disturbing the Moon.

            Measured from the page on screen, not from the clock: clicking a row
            moves the clock, and paging from that instead would land the next
            page a few days along from where this one ends.
            """
            span["first_date"] += timedelta(days=days)
            redraw()

        def reset():
            """Take the chart back to the night the app is showing."""
            span["first_date"] = (self.dt_local
                                  - timedelta(hours=self.VISIBILITY_DAY_START)).date()
            redraw()

        # Close packed first so it keeps the right-hand end, then Reset, then
        # the pager - which reads left to right once packed in that order
        tk.Button(legend, text="Close", command=on_close, width=10).pack(side=tk.RIGHT)
        tk.Button(legend, text="Reset", command=reset,
                  width=10).pack(side=tk.RIGHT, padx=(0, pad + 2))
        tk.Button(legend, text="▶", width=2,
                  command=lambda: page(self.VISIBILITY_CHART_DAYS)).pack(
            side=tk.RIGHT, padx=(0, pad + 2))
        tk.Button(legend, text="◀", width=2,
                  command=lambda: page(-self.VISIBILITY_CHART_DAYS)).pack(side=tk.RIGHT)

        reset()   # the first draw sits on the night the app is showing

        # The red line follows the clock wherever it is moved from, as it
        # follows a click in the chart (see follow_clock)
        stop_following = self.follow_clock(draw_now_marker)
        # And the brighter part of the Moon bars follows the lowest Moon
        # altitude, set in the planner or the clair-obscur finder
        stop_following_moon_alt = self._follow_moon_alt_min(redraw)

        # Not modal, so the renderer's mouse stays in use while the chart is
        # open; the keys that would open another window over it stay held
        # (see moon_renderer.window_holds_key)
        self._show_tool_window(win, self.VISIBILITY_WINDOW)

    # ---- taking results out of the dialogs ----

    # Planner results are worth keeping: they are the nights to put in a diary,
    # and until now they lived only in a window that closes. Copy hands them to
    # whatever the user is writing in; Save writes a spreadsheet (CSV) or a
    # calendar (ICS) that any diary application reads.
    EXPORT_FILE_TYPES = (("Calendar file", "*.ics"), ("Spreadsheet", "*.csv"))

    def _go_to_moment(self, when: datetime):
        """
        Take the view to that moment, as choosing a result does.

        Auto-advance is put back to the start of its interval so the jump is not
        followed a moment later by a step it was already part way through, and
        the panels are told because the clock moved under them.

        Each such jump is one move to undo with Ctrl+Z, whatever came just
        before (see TimeHistoryMixin.record_time_jump) - unless it is Ctrl+Z or
        Ctrl+Y going there, which keep the history themselves.
        """
        previous, quiet = self.dt_local, self._time_history_quiet
        with self.time_history_paused():
            self.update_view(when)
        if not quiet:
            self.record_time_jump(previous)
        if self._auto_advance_var and self._auto_advance_var.get():
            self._restart_auto_advance()
        self._update_all_status_panels()

    # ---- the frame a dialog of results is built in ----

    # The clair-obscur dialog and the observation planner ask different
    # questions and list different columns, and are the same window: a line
    # saying what is being looked for, a row of controls that narrow it, a
    # description that follows the selection, a header, the list itself, and a
    # row of buttons to go to a result or take the lot away. That window is
    # built here, empty, and each of them fills it with what is its own.
    RESULTS_FONT = ('Consolas', 9)
    RESULTS_HEADER_FONT = ('Consolas', 9, 'bold')
    # Rows the list shows: both dialogs usually list a handful, and the rest
    # are a scroll away
    RESULTS_ROWS = 6
    # Enough room for the widest header, and two characters over so the last
    # column does not sit against the scrollbar
    RESULTS_WIDTH_MARGIN = 2

    def _results_frame(self, title: str, caption: str, header_width: int,
                       remember: Optional[str] = None):
        """
        Build a results dialog with nothing in it yet, and hand back the parts
        its caller has to fill: the controls row, the description and header
        text, the list, and the way to close it.

        The description is wrapped to the width the list asks for rather than at
        newlines written into it, so it fills the dialog whatever is in it, and
        given a fixed height so the window does not resize as it changes.

        remember is handed on to _dialog_window, and the height the window is
        left at is kept under it too, for _show_results_window to open the next
        one at.
        """
        shown = {}

        def before_close():
            # The window alone is asked, as _dialog_window asks it for the corner
            if remember is not None:
                self._window_memory(remember)["height"] = shown["win"].winfo_height()

        win, frame, close = self._dialog_window(title, before_close=before_close,
                                                remember=remember)
        shown["win"] = win

        caption_var = tk.StringVar(value=caption)
        tk.Label(frame, anchor='w', font=self.RESULTS_FONT,
                 textvariable=caption_var).pack(fill=tk.X)

        controls = tk.Frame(frame)
        controls.pack(fill=tk.X, pady=(4, 0))

        description = tk.StringVar()
        desc_label = tk.Label(frame, textvariable=description, justify=tk.LEFT,
                              anchor='nw', font=self.RESULTS_FONT, height=3)
        desc_label.pack(fill=tk.X, pady=(4, 6))

        header = tk.StringVar()
        tk.Label(frame, textvariable=header, font=self.RESULTS_HEADER_FONT,
                 anchor='w').pack(fill=tk.X)

        list_frame = tk.Frame(frame)
        list_frame.pack(fill=tk.BOTH, expand=True)
        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        listbox = tk.Listbox(list_frame, yscrollcommand=scrollbar.set,
                             font=self.RESULTS_FONT,
                             width=header_width + self.RESULTS_WIDTH_MARGIN,
                             height=self.RESULTS_ROWS)
        listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=listbox.yview)

        win.update_idletasks()
        desc_label.config(wraplength=listbox.winfo_reqwidth())
        # As tall as the list's rows, not as the scrollbar beside it: a
        # scrollbar asks for 153 pixels whatever the screen, which at 100% is
        # ten rows rather than six. Given by hand, so the scrollbar stretches to
        # the list rather than the list to the scrollbar
        list_frame.config(width=listbox.winfo_reqwidth() + scrollbar.winfo_reqwidth(),
                          height=listbox.winfo_reqheight())
        list_frame.pack_propagate(False)

        return ResultsFrame(win, frame, controls, description, header, listbox,
                            close, caption_var)

    def _show_results_window(self, win, name: str, listbox=None, rows: Optional[int] = None):
        """
        Show a results dialog where the last of its name was left, and as tall:
        it can be dragged taller, the list taking the room, and back down to
        the height it first opens at, but not wider - its width is what its
        widest row needs.

        Given a listbox and a number of rows, the first opening of the session
        is made tall enough to show that many - all there is to list, for a
        dialog whose list is short enough to take in whole - though never
        taller than the screen has room for. It can still be dragged down to
        the usual RESULTS_ROWS, and later openings keep the height it was left at.
        """
        win.update_idletasks()
        natural = win.winfo_reqheight()
        memory = self._window_memory(name)
        if "height" in memory:
            taller = max(0, memory["height"] - natural)
        elif listbox is not None and rows is not None and rows > int(listbox.cget("height")):
            # The difference the extra rows make, asked of the list itself
            shown = int(listbox.cget("height"))
            before = listbox.winfo_reqheight()
            listbox.config(height=rows)
            win.update_idletasks()
            taller = listbox.winfo_reqheight() - before
            listbox.config(height=shown)
            # The screen less the main window's title bar, which the dialog's
            # own is as tall as
            root = self.rt._root
            caption = max(0, root.winfo_rooty() - root.winfo_y())
            room = _work_area(root.winfo_screenwidth(), root.winfo_screenheight())[1] - caption
            taller = max(0, min(taller, room - natural))
            # Placed for the height it opens at - centred on the main window as
            # any dialog is, but held within the screen - since the placing done
            # when it is shown still sees the shorter height it was built at
            if taller and "position" not in memory:
                height = natural + taller
                x = root.winfo_x() + (root.winfo_width() - win.winfo_reqwidth()) // 2
                y = root.winfo_y() + (root.winfo_height() - height) // 2
                memory["position"] = (max(0, x), max(0, min(y, room - height)))
        else:
            taller = 0
        if taller:
            win.geometry(f"{win.winfo_reqwidth()}x{natural + taller}")
        self._show_tool_window(win, name, resizable=(False, True), shrink=(0, taller))

    def _results_actions(self, results, go_to, table, name, extra=None):
        """
        The row of buttons a results dialog ends with: go to the one selected,
        put them all on the clipboard, write them to a file, close.

        `table` answers with the columns, the rows and the calendar entries of
        whatever is listed at the time it is asked, and `name` with the stem to
        offer the save under - both of them called rather than passed in, since
        both follow the filter the dialog is left on.

        `extra`, when given, is a (label, command) pair for one more button
        placed next to "Go to selected" - the observation planner's way in to
        feature_graph_dialog, which the clair-obscur finder has no use for.

        Hands back the row, for a caller to put more of its own after Save.
        """
        def copy():
            columns, rows, _entries = table()
            if self._copy_lines_to_clipboard(
                    ["\t".join(columns)] + ["\t".join(row) for row in rows]):
                copy_button.config(text="Copied")
                results.win.after(1200, lambda: copy_button.config(text="Copy"))

        def save():
            columns, rows, entries = table()
            self._save_results(results.win, name() + self._date_range_suffix(entries),
                               columns, rows, entries)

        row = tk.Frame(results.frame)
        row.pack(fill=tk.X, pady=(8, 0))
        tk.Button(row, text="Go to selected", command=go_to,
                  width=16).pack(side=tk.LEFT)
        if extra is not None:
            label, command = extra
            tk.Button(row, text=label, command=command, width=10).pack(
                side=tk.LEFT, padx=(6, 0))
        copy_button = tk.Button(row, text="Copy", command=copy, width=8)
        copy_button.pack(side=tk.LEFT, padx=(6, 0))
        tk.Button(row, text="Save...", command=save,
                  width=8).pack(side=tk.LEFT, padx=(6, 0))
        tk.Button(row, text="Close", command=results.close,
                  width=10).pack(side=tk.RIGHT)
        return row

    @staticmethod
    def _sky_of(record: dict) -> str:
        """
        What the observer's own sky is doing while the event is on: the Sun up,
        or down but not far enough for the sky to be dark, or properly night.
        The threshold is nautical twilight, past which the fainter detail on the
        Moon starts to show.
        """
        if record["observer_sun_alt"] > 0.0:
            return "day"
        return "twilight" if record["observer_sun_alt"] > PlanningMixin.PLANNER_DARK_SUN_ALT else "night"

    def _planner_observer_sun_alt_max(self) -> float:
        """
        The Sun altitude at the observer's site the planner's windows have to
        stay under: dark sky only when the planner's filter asks for it,
        otherwise no limit.
        """
        return self.PLANNER_DARK_SUN_ALT if self._planner_dark_only else 90.0

    def _planner_windows(self, libration: bool, start: datetime, days: float,
                         feature: MoonFeature, refine_edges: bool = True) -> list:
        """
        The windows the observation planner lists, found with its own settings:
        the ones best presented by libration, or the ones near the terminator.

        The graph asks here as well, so its strips mark the same windows as the
        planner's list by construction rather than by two sets of arguments
        happening to agree. refine_edges is the graph's to turn off (see
        GRAPH_REFINE_MIN_PX).
        """
        if libration:
            return astro.find_libration_windows(
                start, days, feature.lat, feature.lon,
                sun_alt_min=self.PLANNER_LIBRATION_SUN_ALT_MIN,
                moon_alt_min=self._moon_alt_min,
                max_results=self.PLANNER_MAX_RESULTS,
                observer_sun_alt_max=self._planner_observer_sun_alt_max(),
                refine_edges=refine_edges)
        return astro.find_terminator_windows(
            start, days, feature.lat, feature.lon,
            sun_alt_max=self.PLANNER_SUN_ALT_MAX,
            moon_alt_min=self._moon_alt_min,
            observer_sun_alt_max=self._planner_observer_sun_alt_max(),
            refine_edges=refine_edges)

    def _copy_lines_to_clipboard(self, lines: list[str]) -> bool:
        """
        Put the listed rows on the clipboard, tab separated.

        Tk owns the clipboard only while it runs, which is exactly the case
        here, and the text survives to other applications as long as the app is
        open - the usual Tk caveat, and the reason this is a copy rather than a
        cut.
        """
        if self.rt is None or not lines:
            return False
        try:
            self.rt._root.clipboard_clear()
            self.rt._root.clipboard_append("\n".join(lines))
            self.rt._root.update()          # hand it over before returning
            return True
        except Exception as e:
            print(f"Could not copy to the clipboard: {e}")
            return False

    @staticmethod
    def _csv_text(columns: list[str], rows: list[list[str]]) -> str:
        """The rows as CSV, quoting whatever needs it."""
        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)
        return out.getvalue()

    @staticmethod
    def _ics_text(events: list[dict]) -> str:
        """
        The events as an iCalendar file.

        Times go in as UTC, which every calendar reads and which needs no
        timezone definition inside the file. Each event carries the observing
        detail in its description, so the entry is still useful months later,
        and an identifier built from its own times, so importing the same scan
        twice updates the entries rather than doubling them.
        """
        def stamp(when: datetime) -> str:
            return when.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

        def escape(text: str) -> str:
            """Backslash, semicolon, comma and newline carry meaning in a property value."""
            return (text.replace("\\", "\\\\")
                        .replace(";", "\\;")
                        .replace(",", "\\,")
                        .replace("\r\n", "\n")
                        .replace("\n", "\\n"))

        def fold(line: str) -> str:
            """
            Break a long property over several lines, as RFC 5545 asks.

            A continuation starts with one space, which the reader takes back
            off again. The limit counts octets, not characters.
            """
            out, current = [], ""
            for char in line:
                limit = 75 if not out else 74      # a continuation spends one on its space
                if len(current.encode("utf-8")) + len(char.encode("utf-8")) > limit:
                    out.append(current)
                    current = ""
                current += char
            out.append(current)
            return ("\r\n ").join(out)

        lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//MoonRTX//Observation planner//EN",
                 "CALSCALE:GREGORIAN"]
        now = stamp(datetime.now(timezone.utc))
        for event in events:
            # CRC-32 of the title rather than hash(): Python gives a string a
            # different hash in every run, so an identifier built from it held
            # only within one session, and the same scan exported another day
            # and imported again doubled every entry instead of updating it
            title = zlib.crc32(event['summary'].encode('utf-8'))
            uid = f"{stamp(event['start'])}-{title}@moonrtx"
            lines += ["BEGIN:VEVENT",
                      f"UID:{uid}",
                      f"DTSTAMP:{now}",
                      f"DTSTART:{stamp(event['start'])}",
                      f"DTEND:{stamp(event['end'])}",
                      f"SUMMARY:{escape(event['summary'])}",
                      f"DESCRIPTION:{escape(event['description'])}",
                      "END:VEVENT"]
        lines.append("END:VCALENDAR")
        return "\r\n".join(fold(line) for line in lines) + "\r\n"       # RFC 5545 asks for CRLF

    def _date_range_suffix(self, entries: list[dict]) -> str:
        """
        The span the results cover, for the file name.

        Dates are on the observer's clock, as the list shows them, so a file
        saved in the evening is named for the night it is about. A scan that
        lands on one day is named for that day once rather than twice.
        """
        if not entries:
            return ""
        first = min(self.in_observer_clock(e["start"]).date() for e in entries)
        last = max(self.in_observer_clock(e["end"]).date() for e in entries)
        return f"_{first:%Y-%m-%d}" if first == last else f"_{first:%Y-%m-%d}_{last:%Y-%m-%d}"

    def _save_results(self, parent, default_name: str, columns: list[str],
                      rows: list[list[str]], events: list[dict]) -> Optional[str]:
        """
        Ask where to put the results and write them, as a calendar or a sheet.

        Returns the path written, or None when the user backed out. The format
        follows the extension chosen in the dialog, so the same button serves
        both without a second question.
        """
        if not rows:
            return None
        path = filedialog.asksaveasfilename(
            parent=parent, title="Save the results", initialfile=default_name,
            defaultextension=".ics", filetypes=self.EXPORT_FILE_TYPES)
        if not path:
            return None
        text = self._csv_text(columns, rows) if path.lower().endswith(".csv") \
            else self._ics_text(events)
        try:
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(text)
        except OSError as e:
            messagebox.showerror("Error", f"Could not write {path}:\n{e}", parent=parent)
            return None
        print(f"Saved: {path}")
        return path

    def clair_obscur_dialog(self):
        """
        Show upcoming clair-obscur events - the light-and-shadow shapes that
        stand for a few hours when the terminator lights only the high ground
        of a formation - and let the user jump the app time to one of them.

        "Go to selected" moves to the peak of the pattern rather than to the
        part of it visible from the observer's site: the renderer has no sky of
        its own, so it shows the event whether or not the Moon is up outside.
        The visible column is there to plan the observation itself. The window
        stays open, as the observation planner does, so one event after another
        can be looked at.
        """
        if self.rt is None:
            return

        events = []                      # results currently listed

        # The altitudes carry the status bar's notation: h(sun) over the event
        # itself, h(moon) in the observer's sky. Here the header is a single
        # Label in a single font, so the signs cannot be lowered into subscripts
        # as they are there.
        #
        # Both altitudes are left-aligned like every other column, so each label
        # sits directly over the start of its values. Two header fields are
        # deliberately not the width of the values below them: the date field is
        # 22 against the rows' 20 because the rows put two spaces after the
        # timestamp, and the h(moon) field is 7 against their 8 to absorb the
        # signs, which are wider than a Consolas cell (+3 px for the Sun, +6 for
        # the Moon). Every label then starts within 3 px - under half a
        # character - of its column.
        header = (f"{'Event':<20}{'Peak (local)':<22}{'Pattern':<16}{'Visible here':<16}"
                  f"{'h☉':<8}{'h☾':<7}  {'Sky':<8}")

        dialog = self._results_frame(
            "Clair-obscur events",
            f"Shapes drawn by the terminator, over the next "
            f"{self.CLAIR_OBSCUR_SCAN_DAYS} days",
            len(header), remember=self.CLAIR_OBSCUR_WINDOW)
        win, listbox = dialog.win, dialog.listbox
        desc_var = dialog.description
        dialog.header.set(header)

        all_events = self.CLAIR_OBSCUR_ALL_EVENTS
        event_names = [all_events] + [e.name for e in astro.CLAIR_OBSCUR_EVENTS]
        # Resume the filter this session was last left on, unless it names an
        # event the catalogue no longer has
        filter_var = tk.StringVar(
            value=self._clair_obscur_filter if self._clair_obscur_filter in event_names
            else all_events)

        filter_row = dialog.controls
        tk.Label(filter_row, text="Show:", anchor='w').pack(side=tk.LEFT)
        option = tk.OptionMenu(filter_row, filter_var, *event_names, command=lambda _: rescan())
        option.config(width=max(len(name) for name in event_names), anchor='w')
        option.pack(side=tk.LEFT, padx=(4, 12))

        visible_only_var = tk.BooleanVar(value=self._clair_obscur_visible_only)
        # Naming the column ties the filter to the figure it acts on
        # Themed, so the little box follows the display
        # The altitude itself in a field inside the sentence (see _moon_alt_min)
        ttk.Checkbutton(filter_row, variable=visible_only_var,
                       text="Only when the Moon altitude (h☾) is at least",
                       command=lambda: rescan()).pack(side=tk.LEFT)
        self._moon_alt_min_box(filter_row, lambda: rescan()).pack(side=tk.LEFT, padx=(4, 0))
        tk.Label(filter_row, text="° in my sky").pack(side=tk.LEFT)

        def show_description(event=None):
            selection = listbox.curselection()
            if events and selection and selection[0] < len(events):
                o = events[selection[0]]
                desc_var.set(f"{o['event']} (lat {o['lat']:.1f}°, lon {o['lon']:.1f}°): "
                             f"{o['description']}")

        def rescan():
            nonlocal events
            listbox.delete(0, tk.END)
            chosen = filter_var.get()
            self._clair_obscur_filter = chosen
            self._clair_obscur_visible_only = visible_only_var.get()
            catalogue = astro.CLAIR_OBSCUR_EVENTS if chosen == all_events else tuple(
                e for e in astro.CLAIR_OBSCUR_EVENTS if e.name == chosen)
            try:
                events = astro.find_clair_obscur_events(
                    self.dt_local, self.CLAIR_OBSCUR_SCAN_DAYS,
                    step_minutes=self.CLAIR_OBSCUR_STEP_MINUTES,
                    moon_alt_min=self._moon_alt_min if visible_only_var.get() else None,
                    events=catalogue)
            except ValueError as e:
                # Scan start outside the bundled ephemeris kernel range
                events = []
                desc_var.set(str(e))
                return

            if not events:
                desc_var.set("")
                message = "  No events found in the scanned period."
                if visible_only_var.get():
                    message += "  Untick the filter to include the ones below your horizon."
                listbox.insert(tk.END, message)
                return

            for o in events:
                peak = self.in_observer_clock(o["peak"])
                start = self.in_observer_clock(o["start"])
                end = self.in_observer_clock(o["end"])
                pattern = f"{start:%H:%M}-{end:%H:%M}"
                if o["visible_start"] is not None:
                    vs = self.in_observer_clock(o["visible_start"])
                    ve = self.in_observer_clock(o["visible_end"])
                    visible = f"{vs:%H:%M}-{ve:%H:%M}"
                else:
                    visible = "-"
                # Left-aligned like the columns before them, so the values start
                # under their labels (see header)
                sun_alt = f"{o['sun_alt']:+.1f}°"
                moon_alt = f"{self._moon_alt_shown(o['moon_alt']):+.1f}°"
                listbox.insert(tk.END,
                               f"{o['event']:<20}{peak:%Y-%m-%d %a %H:%M}  {pattern:<16}"
                               f"{visible:<16}{sun_alt:<8}{moon_alt:<8}  {self._sky_of(o)}")
            listbox.selection_set(0)
            show_description()

        def go_to(event=None):
            selection = listbox.curselection()
            if not events or not selection or selection[0] >= len(events):
                return
            o = events[selection[0]]
            self._go_to_moment(self.in_observer_clock(o["peak"]))
            self.center_on_lat_lon(o["lat"], o["lon"])

        listbox.bind('<<ListboxSelect>>', show_description)
        listbox.bind('<Double-Button-1>', go_to)
        listbox.bind('<Return>', go_to)

        def results_for_export():
            """The listed events as a table and as calendar entries."""
            columns = ["Event", "Peak", "Pattern start", "Pattern end", "Visible from here",
                       "Sun over event (deg)", "Moon altitude (deg)", "Sky"]
            rows, entries = [], []
            for o in events:
                peak = self.in_observer_clock(o["peak"])
                start = self.in_observer_clock(o["start"])
                end = self.in_observer_clock(o["end"])
                if o["visible_start"] is not None:
                    vs = self.in_observer_clock(o["visible_start"])
                    ve = self.in_observer_clock(o["visible_end"])
                    visible = f"{vs:%Y-%m-%d %H:%M} .. {ve:%H:%M}"
                else:
                    visible = "below the horizon"
                rows.append([o["event"], f"{peak:%Y-%m-%d %H:%M}", f"{start:%Y-%m-%d %H:%M}",
                             f"{end:%Y-%m-%d %H:%M}", visible, f"{o['sun_alt']:+.1f}",
                             f"{self._moon_alt_shown(o['moon_alt']):+.1f}", self._sky_of(o)])
                entries.append({
                    "summary": f"MoonRTX: {o['event']}",
                    # The pattern itself, not the part of it above the horizon:
                    # the window to watch for is the whole of it, and the
                    # description says when it is up here
                    "start": o["start"], "end": o["end"],
                    "description": (f"Peak at {peak:%Y-%m-%d %H:%M}. Visible from here: {visible}. "
                                    f"Sun {o['sun_alt']:+.1f} deg over the formation, Moon "
                                    f"{self._moon_alt_shown(o['moon_alt']):+.1f} deg up in a {self._sky_of(o)} sky."),
                })
            return columns, rows, entries

        self._results_actions(dialog, go_to, results_for_export,
                              lambda: "clair_obscur_events")

        rescan()

        # Not modal, so the renderer's mouse stays in use while the list is
        # open; the keys that would open another window over it stay held
        # (see moon_renderer.window_holds_key)
        # Tall enough at first for the whole list, as the eclipse finder is
        self._show_results_window(win, self.CLAIR_OBSCUR_WINDOW, listbox=listbox, rows=listbox.size())

    def eclipse_dialog(self):
        """
        List the coming eclipses, of the Moon or of the Sun as chosen in the
        window - their kind, how deep they go, and how much of each the
        observer's own sky shows - and let the user take the app to one. "Go to
        selected" goes to the greatest eclipse and leaves the view as it is;
        the window stays open, as the other finders do, so one eclipse after
        another can be looked at.
        """
        if self.rt is None:
            return

        views = {"moon": self._lunar_eclipses_view(), "sun": self._solar_eclipses_view()}
        eclipses = []                    # results currently listed
        # Each kind is searched for once, as it is first shown - a decade takes
        # a second or so - and only sifted again when a box is ticked. Both from
        # the moment the window opened at, which going to a result moves on from
        opened_at = self.dt_local
        searched = {}

        dialog = self._results_frame("Eclipses", "",
                                     max(len(view.header) for view in views.values()),
                                     remember=self.ECLIPSE_WINDOW)
        win, listbox, desc_var = dialog.win, dialog.listbox, dialog.description

        filter_row = dialog.controls
        of_var = tk.StringVar(value=self._eclipse_of)
        visible_only_var = tk.BooleanVar(value=self._eclipse_visible_only)
        penumbral_var = tk.BooleanVar(value=self._eclipse_penumbral)
        # Room between the choices, measured in the lettering (see the planner)
        gap = 2 * tkfont.Font(font='TkDefaultFont').measure('0')
        tk.Label(filter_row, text="Show:", anchor='w').pack(side=tk.LEFT)
        for value, label in (("moon", "Moon"), ("sun", "Sun")):
            ttk.Radiobutton(filter_row, text=label, value=value, variable=of_var,
                            command=lambda: rescan()).pack(side=tk.LEFT, padx=(0, gap))
        visible_only_box = ttk.Checkbutton(filter_row, variable=visible_only_var,
                                           command=lambda: rescan())
        visible_only_box.pack(side=tk.LEFT)
        penumbral_box = ttk.Checkbutton(filter_row, variable=penumbral_var,
                                        text="Penumbral too",
                                        command=lambda: rescan())

        def search(of: str) -> tuple:
            """The eclipses of that kind, and why there are none if the search failed."""
            if of not in searched:
                try:
                    searched[of] = (views[of].find(opened_at, 365.25 * self.ECLIPSE_SCAN_YEARS), None)
                except ValueError as e:
                    # Scan start outside the bundled ephemeris kernel range
                    searched[of] = ([], str(e))
            return searched[of]

        def selected():
            selection = listbox.curselection()
            if not (eclipses and selection and selection[0] < len(eclipses)):
                return None
            return eclipses[selection[0]]

        def show_description(event=None):
            e = selected()
            if e is not None:
                desc_var.set(views[self._eclipse_of].describe(e))

        def rescan():
            nonlocal eclipses
            listbox.delete(0, tk.END)
            self._eclipse_of = of_var.get()
            self._eclipse_visible_only = visible_only_var.get()
            self._eclipse_penumbral = penumbral_var.get()
            view = views[self._eclipse_of]
            dialog.caption.set(f"{view.caption} over the next {self.ECLIPSE_SCAN_YEARS} years")
            dialog.header.set(view.header)
            visible_only_box.config(text=view.visible_only)
            # Only the Moon's are ever penumbral
            if self._eclipse_of == "moon":
                penumbral_box.pack(side=tk.LEFT, padx=(gap, 0))
            else:
                penumbral_box.pack_forget()

            found, failed = search(self._eclipse_of)
            if failed is not None:
                eclipses = []
                desc_var.set(failed)
                return
            eclipses = [e for e in found
                        if (self._eclipse_penumbral or e["kind"] != "Penumbral")
                        and (not self._eclipse_visible_only or view.seen(e))]

            if not eclipses:
                desc_var.set("")
                message = "  No eclipses found in the scanned period."
                if self._eclipse_visible_only:
                    message += f"  Untick the first box to include {view.unseen}."
                listbox.insert(tk.END, message)
                return

            for e in eclipses:
                listbox.insert(tk.END, view.row(e))
            listbox.selection_set(0)
            show_description()

        def go_to(event=None):
            e = selected()
            if e is not None:
                self._go_to_moment(self.in_observer_clock(views[self._eclipse_of].moment(e)))

        listbox.bind('<<ListboxSelect>>', show_description)
        listbox.bind('<Double-Button-1>', go_to)
        listbox.bind('<Return>', go_to)

        def results_for_export():
            """The listed eclipses as a table and as calendar entries."""
            view = views[self._eclipse_of]
            exported = [view.export(e) for e in eclipses]
            return view.columns, [row for row, _ in exported], [entry for _, entry in exported]

        self._results_actions(dialog, go_to, results_for_export,
                              lambda: views[self._eclipse_of].file_name)

        rescan()

        # Not modal, so the renderer's mouse stays in use while the list is
        # open; the keys that would open another window over it stay held
        # (see moon_renderer.window_holds_key)
        # Tall enough at first for the whole list
        self._show_results_window(win, self.ECLIPSE_WINDOW, listbox=listbox, rows=listbox.size())

    def _eclipse_clock(self, moment, seconds: bool = False) -> str:
        """The observer's hour of a moment of an eclipse, a dash when it has none."""
        if moment is None:
            return "-"
        return f"{self.in_observer_clock(moment):{'%H:%M:%S' if seconds else '%H:%M'}}"

    def _eclipse_span(self, seen: Optional[dict]) -> str:
        """The part of an eclipse seen from here, a dash when there is none."""
        if seen is None or seen["visible_start"] is None:
            return "-"
        return f"{self._eclipse_clock(seen['visible_start'])}-{self._eclipse_clock(seen['visible_end'])}"

    def _lunar_eclipses_view(self) -> SimpleNamespace:
        """What the eclipse finder has to know to list the eclipses of the Moon."""
        clock, span = self._eclipse_clock, self._eclipse_span
        names = (("P1", "Penumbra begins"), ("U1", "Partial begins"), ("U2", "Total begins"),
                 ("U3", "Total ends"), ("U4", "Partial ends"), ("P4", "Penumbra ends"))

        def describe(e) -> str:
            c = e["contacts"]
            greatest = self.in_observer_clock(e["greatest"])
            text = (f"{e['kind']} eclipse, greatest {greatest:%Y-%m-%d %H:%M}. "
                    f"In the penumbra {clock(c['P1'])}-{clock(c['P4'])}")
            if c["U1"] is not None:
                text += f", partial {clock(c['U1'])}-{clock(c['U4'])}"
            if c["U2"] is not None:
                text += f", total {clock(c['U2'])}-{clock(c['U3'])}"
            if e["visible_start"] is None:
                return text + ". The Moon is below your horizon throughout."
            return text + f". The Moon is up in your sky {span(e)}."

        def row(e) -> str:
            greatest = self.in_observer_clock(e["greatest"])
            umbral = f"{e['umbral_magnitude']:.2f}" if e["umbral_magnitude"] > 0 else "-"
            moon_alt = f"{e['moon_alt']:+.0f}°"
            return (f"{greatest:%Y-%m-%d %a %H:%M}  {e['kind']:<11}{umbral:>6}"
                    f"{e['penumbral_magnitude']:>11.2f}  {span(e):<14}"
                    f"{moon_alt:<8}  {self._sky_of(e)}")

        def export(e) -> tuple:
            greatest = self.in_observer_clock(e["greatest"])
            contacts = [self.in_observer_clock(e["contacts"][key]).strftime("%Y-%m-%d %H:%M")
                        if e["contacts"][key] is not None else "" for key, _ in names]
            # No umbral magnitude for a Moon that never reaches the umbra:
            # the figure is then negative, and means nothing to a reader
            umbral = e["umbral_magnitude"] > 0
            times = ", ".join(f"{title.lower()} {clock(e['contacts'][key])}"
                              for key, title in names if e["contacts"][key] is not None)
            return ([f"{greatest:%Y-%m-%d %H:%M}", e["kind"],
                     f"{e['umbral_magnitude']:.3f}" if umbral else "",
                     f"{e['penumbral_magnitude']:.3f}"] + contacts
                    + [span(e), f"{e['moon_alt']:+.0f}", self._sky_of(e)],
                    {
                "summary": f"MoonRTX: {e['kind'].lower()} lunar eclipse",
                # The whole eclipse, penumbra to penumbra; the description
                # says when the Moon is up here
                "start": e["contacts"]["P1"], "end": e["contacts"]["P4"],
                "description": (f"Greatest at {greatest:%Y-%m-%d %H:%M}, "
                                + (f"umbral magnitude {e['umbral_magnitude']:.2f}, " if umbral else "")
                                + f"penumbral magnitude {e['penumbral_magnitude']:.2f}. "
                                f"Times: {times}. Moon up here: {span(e)}."),
            })

        return SimpleNamespace(
            caption="Eclipses of the Moon",
            # Laid out as the clair-obscur finder's columns are, h☾ the Moon's
            # altitude in the observer's sky at greatest eclipse, its field one
            # narrower in the header to take the sign's extra width
            header=(f"{'Greatest (local)':<22}{'Type':<11}{'Umbral':>6}{'Penumbral':>11}  "
                    f"{'Visible here':<14}{'h☾':<7}  {'Sky':<8}"),
            visible_only="Only when the Moon is up in my sky",
            unseen="the ones below your horizon",
            file_name="lunar_eclipses",
            columns=(["Greatest", "Type", "Umbral magnitude", "Penumbral magnitude"]
                     + [f"{title} ({key})" for key, title in names]
                     + ["Moon up here", "Moon altitude at greatest (deg)", "Sky"]),
            find=astro.find_lunar_eclipses,
            seen=lambda e: e["visible_start"] is not None,
            moment=lambda e: e["greatest"],
            describe=describe, row=row, export=export)

    def _solar_eclipses_view(self) -> SimpleNamespace:
        """
        What the eclipse finder has to know to list the eclipses of the Sun.

        Unlike the Moon's, such an eclipse is another one from every place, and
        from most of them none at all: what is listed is what it comes to here,
        beside what it comes to where it is deepest. The time is the one most
        of the Sun is hidden at here - or, with nothing of it seen from here,
        the greatest eclipse on the Earth.
        """
        clock, span = self._eclipse_clock, self._eclipse_span
        names = (("C1", "Partial begins"), ("C2", "Total or annular begins"),
                 ("C3", "Total or annular ends"), ("C4", "Partial ends"))

        def moment(e) -> datetime:
            return (e["here"] or e)["greatest"]

        def central(here) -> str:
            """How long the eclipse is total or annular here, and from when to when."""
            c = here["contacts"]
            lasts = round((c["C3"] - c["C2"]).total_seconds())
            return (f"{here['kind'].lower()} for {lasts // 60} min {lasts % 60} s, "
                    f"{clock(c['C2'], True)}-{clock(c['C3'], True)}")

        def describe(e) -> str:
            greatest, here = self.in_observer_clock(moment(e)), e["here"]
            on_earth = f"{e['kind']} eclipse somewhere on Earth"
            if here is None:
                return (f"{on_earth}, greatest {greatest:%Y-%m-%d %H:%M}, "
                        f"{clock(e['start'])}-{clock(e['end'])}. Nothing of it is seen from your place.")
            hidden = ("the whole Sun" if here["kind"] == "Total" else
                      f"{here['magnitude'] * 100:.0f}% of the Sun's diameter and "
                      f"{here['covered'] * 100:.0f}% of its disk")
            text = (f"{on_earth}, {here['kind'].lower()} from your place: greatest "
                    f"{greatest:%Y-%m-%d %H:%M}, {hidden} hidden. Seen {span(here)}")
            if here["kind"] != "Partial":
                text += f", {central(here)}"
            if not here["sun_up_at_greatest"]:
                text += (", the Sun rising with the eclipse past its greatest"
                         if here["visible_start"] == here["greatest"] else
                         ", the Sun setting before the eclipse is at its greatest")
            return text + "."

        def row(e) -> str:
            greatest, here = self.in_observer_clock(moment(e)), e["here"]
            text = f"{greatest:%Y-%m-%d %a %H:%M}  {e['kind']:<10}"
            if here is None:
                return text + f"{'-':<10}{'-':>9}{'-':>9}  {'-':<14}-"
            return text + (f"{here['kind']:<10}{here['magnitude']:>9.2f}"
                           f"{here['covered'] * 100:>8.0f}%  {span(here):<14}"
                           f"{round(here['sun_alt']):+d}°")

        def export(e) -> tuple:
            greatest, here = self.in_observer_clock(moment(e)), e["here"]
            if here is None:
                return ([f"{greatest:%Y-%m-%d %H:%M}", e["kind"]] + [""] * (len(columns) - 2),
                        {
                    "summary": f"MoonRTX: {e['kind'].lower()} solar eclipse, not seen here",
                    "start": e["start"], "end": e["end"],
                    "description": describe(e),
                })
            contacts = [self.in_observer_clock(here["contacts"][key]).strftime("%Y-%m-%d %H:%M:%S")
                        if here["contacts"][key] is not None else "" for key, _ in names]
            return ([f"{greatest:%Y-%m-%d %H:%M}", e["kind"], here["kind"],
                     f"{here['magnitude']:.3f}", f"{here['covered'] * 100:.1f}"] + contacts
                    + [span(here), f"{round(here['sun_alt']):+d}"],
                    {
                "summary": f"MoonRTX: {here['kind'].lower()} solar eclipse",
                # As much of it as is seen from here
                "start": here["visible_start"], "end": here["visible_end"],
                "description": describe(e),
            })

        columns = (["Greatest", "Type on Earth", "Type here", "Magnitude", "Disk hidden (%)"]
                   + [f"{title} ({key})" for key, title in names]
                   + ["Seen here", "Sun altitude at greatest (deg)"])
        return SimpleNamespace(
            caption="Eclipses of the Sun",
            # h☉ the Sun's altitude in the observer's sky at the time listed
            header=(f"{'Greatest (local)':<22}{'On Earth':<10}{'Here':<10}{'Magnitude':>9}"
                    f"{'Hidden':>9}  {'Seen here':<14}{'h☉':<7}"),
            visible_only="Only those seen from my place",
            unseen="the ones seen only from elsewhere",
            file_name="solar_eclipses",
            columns=columns,
            find=astro.find_solar_eclipses,
            seen=lambda e: e["here"] is not None,
            moment=moment, describe=describe, row=row, export=export)

    def _label_on_moon_box(self, parent, feature: MoonFeature) -> ttk.Checkbutton:
        """
        The "Label on Moon" box, for the planner and the graph alike, handed back
        for the caller to place.

        The feature's name is pinned into the catalogue while it is ticked, so
        it is drawn the way the P key draws names and never twice; it stays
        after the window closes, until Delete - see CatalogueMixin. The one
        setting behind it, _label_on_moon, is changed only by a click, and a
        window that opens with it on names the feature from the start. Ticked
        from the start as well if the name is up already - left by the Find
        window or an earlier graph - whatever the setting is, so the box says
        what is on the Moon.
        """
        label_var = tk.BooleanVar(
            value=self._label_on_moon or self.is_catalogue_pinned(feature))

        def toggle():
            self._label_on_moon = label_var.get()
            if label_var.get():
                self.pin_catalogue_feature(feature)
            else:
                self.unpin_catalogue_feature(feature)

        if label_var.get():
            self.pin_catalogue_feature(feature)
        return ttk.Checkbutton(parent, text="Label on Moon", variable=label_var,
                               command=toggle)

    @staticmethod
    def _moon_alt_shown(altitude: float) -> float:
        """
        A Moon altitude as the planner and the clair-obscur finder list it: to
        the tenth of a degree, rounded down, so a minimum typed in from the
        list (see _moon_alt_min) keeps the row it was read from. Rounded to the
        nearest, 13.96 read as 14.0 and went at a minimum of 14.
        """
        return math.floor(altitude * 10.0) / 10.0

    def _follow_moon_alt_min(self, on_change):
        """
        Have a window with no field of its own redrawn whenever the lowest Moon
        altitude changes in one that has (see _moon_alt_min_box); hands back
        what stops it, for the window to call as it closes.
        """
        entry = (None, on_change)
        self.__dict__.setdefault("_moon_alt_min_boxes", []).append(entry)

        def stop():
            boxes = self.__dict__.get("_moon_alt_min_boxes", [])
            if entry in boxes:
                boxes.remove(entry)

        return stop

    def _moon_alt_min_box(self, parent, on_change) -> ttk.Spinbox:
        """
        The field the lowest Moon altitude is set in (see _moon_alt_min), handed
        back for the caller to place between its own words. Nothing but digits
        can be typed into it, two at most and no more than MOON_ALT_MIN_MAX, as
        the time toolbar's fields take them. A value is put into force by an
        arrow or the wheel, by Enter, and by leaving the field with it in it;
        left empty, the field shows the value in force again. on_change is
        called whenever the value in force changes, to scan again - for every
        such field open, the setting being one: the planner and the finder open
        side by side both show it and both follow it.
        """
        var = tk.StringVar(value=f"{self._moon_alt_min:g}")
        open_boxes = self.__dict__.setdefault("_moon_alt_min_boxes", [])
        entry = (var, on_change)
        open_boxes.append(entry)

        def apply(*_):
            try:
                value = math.floor(float(var.get()) + 0.5)      # 12.5 to 13, as written down
            except (ValueError, OverflowError):
                value = None
            if value is None or not 0 <= value <= self.MOON_ALT_MIN_MAX:
                var.set(f"{self._moon_alt_min:g}")
                return
            var.set(f"{value:g}")
            if value != self._moon_alt_min:
                self._moon_alt_min = value
                for other_var, rescan in list(open_boxes):
                    if other_var is not None:
                        other_var.set(f"{value:g}")
                    rescan()

        def closed(event):
            if event.widget is box and entry in open_boxes:
                open_boxes.remove(entry)

        def typed(proposed: str) -> bool:
            """Only what could become a whole degree in range: digits, two at most."""
            return proposed == "" or (proposed.isdigit() and len(proposed) <= 2
                                      and int(proposed) <= self.MOON_ALT_MIN_MAX)

        def before_spin(_event):
            # An arrow or the wheel on a field emptied by typing: Tk's spinbox
            # would put its lowest value, 0, there and then put that into force.
            # It steps from the value in force instead
            if not var.get().strip():
                var.set(f"{self._moon_alt_min:g}")

        box = ttk.Spinbox(parent, from_=0, to=self.MOON_ALT_MIN_MAX, increment=1, width=4,
                          textvariable=var, command=apply, validate='key',
                          validatecommand=(parent.register(typed), '%P'))
        box.bind('<Return>', apply)
        box.bind('<FocusOut>', apply)
        # Ahead of the spinbox's own handling of both, which the arrows, the
        # Up and Down keys and the wheel all go through
        box.bind('<<Increment>>', before_spin)
        box.bind('<<Decrement>>', before_spin)
        box.bind('<Destroy>', closed, add="+")
        return box

    def observation_planner_dialog(self, feature: MoonFeature):
        """
        Show upcoming windows when the given feature is worth observing and
        let the user jump the app time to one of them. Three criteria:

        - terminator: the Sun low over the feature, so it stands in relief
          with long shadows (astro.find_terminator_windows)
        - libration: the feature turned toward Earth as far as it gets, which
          is what decides whether a limb formation shows anything at all
          (astro.find_libration_windows)
        - same lighting: the Sun standing over the feature as it does at the
          moment on show, for the shadows to be seen again as they are - to
          repeat an observation, or to match a photograph or a drawing
          (astro.find_same_lighting_windows)

        Parameters
        ----------
        feature : MoonFeature
            The feature to plan for (None is ignored, so the method can be
            called directly with the status-bar feature)
        """
        if self.rt is None or feature is None:
            return

        windows = []                     # results currently listed

        # The sky column is padded to its longest value ("twilight"), so the
        # header length already covers the widest row and the listbox sized
        # from it never clips one
        terminator_header = (f"{'Best time (local)':<22}{'Event':<9}{'Window (local)':<29}"
                             f"{'Sun@feat':>7}{'Moon alt':>10}  {'Sky':<8}")
        libration_header = (f"{'Best time (local)':<22}{'Window (local)':<29}{'Presented':>10}"
                            f"{'Libr L':>9}{'Libr B':>9}{'Sun@feat':>10}{'Moon alt':>10}  {'Sky':<8}")
        same_header = (f"{'Best time (local)':<22}{'Event':<9}{'Window (local)':<29}"
                       f"{'Sun@feat':>7}{'Libr Δ':>9}{'Moon alt':>10}  {'Sky':<8}")
        place = f"{feature.name}  (lat {feature.lat:.2f}°, lon {feature.lon:.2f}°)  -  next "

        dialog = self._results_frame(
            f"Observation Planner - {feature.name}",
            f"{place}{self.PLANNER_SCAN_DAYS} days",
            max(len(terminator_header), len(libration_header), len(same_header)),
            remember=self.PLANNER_WINDOW)
        win, on_close, listbox = dialog.win, dialog.close, dialog.listbox
        desc_var, header_var = dialog.description, dialog.header

        mode_var = tk.StringVar(value="terminator")
        # The lighting "same lighting" looks for: the Sun over the feature at
        # the moment on show when that choice was made, kept while it stays
        # chosen - going to one of its results moves the clock, and the list
        # should not then follow the clock to lighting that is a little off
        reference = {"when": None, "lighting": None}

        def choose_mode():
            if mode_var.get() == "same":
                reference["when"] = self.dt_local
                try:
                    reference["lighting"] = astro.lighting_at(self.dt_local, feature.lat, feature.lon)
                except ValueError:
                    reference["lighting"] = None
            rescan()

        mode_row = dialog.controls
        # Room between the choices, measured in the lettering rather than in a
        # fixed number of pixels: at 300% on a 4K screen the words are three
        # times the size, and a dozen pixels between them reads as none at all
        gap = 2 * tkfont.Font(font='TkDefaultFont').measure('0')
        tk.Label(mode_row, text="Show:", anchor='w').pack(side=tk.LEFT)
        for value, label in (("terminator", "Near the terminator"),
                             ("libration", "Best presented (libration)"),
                             ("same", "Same lighting as now")):
            ttk.Radiobutton(mode_row, text=label, value=value, variable=mode_var,
                            command=choose_mode).pack(side=tk.LEFT, padx=(0, gap))
        # Resumes where this session last left it, as the clair-obscur filter does
        dark_only_var = tk.BooleanVar(value=self._planner_dark_only)
        ttk.Checkbutton(mode_row, variable=dark_only_var,
                        text="Only when the sky is dark",
                        command=lambda: rescan()).pack(side=tk.LEFT)
        # How high the Moon has to be in the observer's sky, for every choice
        # above (see _moon_alt_min)
        tk.Label(mode_row, text="Moon at least").pack(side=tk.LEFT, padx=(gap, 4))
        self._moon_alt_min_box(mode_row, lambda: rescan()).pack(side=tk.LEFT)
        tk.Label(mode_row, text="° up").pack(side=tk.LEFT)

        def rescan():
            nonlocal windows
            listbox.delete(0, tk.END)
            mode = mode_var.get()
            libration = mode == "libration"
            self._planner_dark_only = dark_only_var.get()
            dark = ", while the sky is dark" if self._planner_dark_only else ""
            days = self.PLANNER_SAME_LIGHT_DAYS if mode == "same" else self.PLANNER_SCAN_DAYS
            dialog.caption.set(f"{place}{days} days")
            lighting = reference["lighting"]
            if mode == "same" and (lighting is None
                                   or lighting["sun_alt"] < self.PLANNER_SAME_LIGHT_NIGHT):
                windows = []
                desc_var.set(f"The Sun is down over {feature.name} at the moment on show, so there "
                             f"is no lighting to match. Set a time when it is lit, then choose "
                             f"this again.")
                header_var.set(same_header)
                return
            try:
                if mode == "same":
                    windows = astro.find_same_lighting_windows(
                        reference["when"], days, feature.lat, feature.lon, lighting,
                        tolerance=self.PLANNER_SAME_LIGHT_TOLERANCE,
                        moon_alt_min=self._moon_alt_min,
                        observer_sun_alt_max=self._planner_observer_sun_alt_max())
                else:
                    windows = self._planner_windows(libration, self.dt_local, days, feature)
            except ValueError as e:
                # Scan start outside the bundled ephemeris kernel range
                windows = []
                desc_var.set(str(e))
                header_var.set("")
                return

            if mode == "same":
                when = self.in_observer_clock(reference["when"])
                desc_var.set(
                    f"Times the Sun stands over the feature as it did at {when:%Y-%m-%d %H:%M}: "
                    f"{lighting['sun_alt']:.1f}° and {'rising' if lighting['rising'] else 'setting'}, "
                    f"within {self.PLANNER_SAME_LIGHT_TOLERANCE:.0f}°, so the shadows are the same. "
                    f"Libr Δ is how far the view's angle differs from then: the smaller, the more "
                    f"alike. Listed while the Moon is at least {self._moon_alt_min:g}° up "
                    f"in your sky{dark}.")
                header_var.set(same_header)
            elif libration:
                desc_var.set(
                    "How far inside the limb libration turns the feature, best first: 90° is the "
                    "centre of the disk, 0° exactly on the limb, and the feature is squashed by the "
                    "sine of it. Listed only while the feature is sunlit and the Moon at least "
                    f"{self._moon_alt_min:g}° up in your sky{dark}.")
                header_var.set(libration_header)
            else:
                desc_var.set(
                    f"Times when the Sun stands 0-{self.PLANNER_SUN_ALT_MAX:.0f}° above the feature, "
                    f"lighting it with long shadows, the feature is turned toward Earth, and the "
                    f"Moon is at least {self._moon_alt_min:g}° up in your sky{dark}.")
                header_var.set(terminator_header)

            if not windows:
                message = "  No opportunities found in the scanned period."
                if self._planner_dark_only:
                    message += "  Untick the dark-sky filter to include twilight and daylight."
                listbox.insert(tk.END, message)
                return

            for w in windows:
                best = self.in_observer_clock(w["best"])
                start = self.in_observer_clock(w["start"])
                end = self.in_observer_clock(w["end"])
                span = f"{start:%m-%d %H:%M} .. {end:%m-%d %H:%M}   "
                if mode == "same":
                    listbox.insert(tk.END,
                                   f"{best:%Y-%m-%d %a %H:%M}  {w['event']:<9}{span}"
                                   f"{w['sun_alt']:>6.1f}°{w['libr_delta']:>8.1f}°"
                                   f"{self._moon_alt_shown(w['moon_alt']):>9.1f}°  {self._sky_of(w)}")
                elif libration:
                    listbox.insert(tk.END,
                                   f"{best:%Y-%m-%d %a %H:%M}  {span}"
                                   f"{w['earth_alt']:>9.2f}°{w['libr_long']:>+8.2f}°"
                                   f"{w['libr_lat']:>+8.2f}°{w['sun_alt']:>9.1f}°"
                                   f"{self._moon_alt_shown(w['moon_alt']):>9.1f}°  {self._sky_of(w)}")
                else:
                    listbox.insert(tk.END,
                                   f"{best:%Y-%m-%d %a %H:%M}  {w['event']:<9}{span}"
                                   f"{w['sun_alt']:>6.1f}°{self._moon_alt_shown(w['moon_alt']):>9.1f}°  {self._sky_of(w)}")
            listbox.selection_set(0)

        def go_to(event=None):
            selection = listbox.curselection()
            if not windows or not selection or selection[0] >= len(windows):
                return
            target = self.in_observer_clock(windows[selection[0]]["best"])
            self._go_to_moment(target)
            self.center_on_feature(feature)

        listbox.bind('<Double-Button-1>', go_to)
        listbox.bind('<Return>', go_to)

        def results_for_export():
            """
            The listed windows as a table and as calendar entries.

            Times are written on the observer's clock, as the list shows them,
            except in the calendar, where _ics_text puts them in UTC.
            """
            mode = mode_var.get()
            libration = mode == "libration"
            columns = ["Best time", "Window start", "Window end"]
            columns += (["Presented (deg)", "Libration long", "Libration lat"] if libration
                        else ["Event"])
            columns += ["Sun over feature (deg)"]
            if mode == "same":
                columns += ["Libration difference (deg)"]
            columns += ["Moon altitude (deg)", "Sky"]
            rows, events = [], []
            for w in windows:
                best = self.in_observer_clock(w["best"])
                start = self.in_observer_clock(w["start"])
                end = self.in_observer_clock(w["end"])
                row = [f"{best:%Y-%m-%d %H:%M}", f"{start:%Y-%m-%d %H:%M}", f"{end:%Y-%m-%d %H:%M}"]
                if libration:
                    row += [f"{w['earth_alt']:.2f}", f"{w['libr_long']:+.2f}", f"{w['libr_lat']:+.2f}"]
                    headline = f"{feature.name} best presented ({w['earth_alt']:.0f} deg from the limb)"
                elif mode == "same":
                    row += [w["event"]]
                    when = self.in_observer_clock(reference["when"])
                    headline = f"{feature.name} lit as on {when:%Y-%m-%d %H:%M}"
                else:
                    row += [w["event"]]
                    headline = f"{feature.name} at the terminator ({w['event']})"
                row += [f"{w['sun_alt']:.1f}"]
                if mode == "same":
                    row += [f"{w['libr_delta']:.1f}"]
                row += [f"{self._moon_alt_shown(w['moon_alt']):.1f}", self._sky_of(w)]
                rows.append(row)
                events.append({
                    "summary": f"MoonRTX: {headline}",
                    "start": w["start"], "end": w["end"],
                    "description": (f"{feature.name} at lat {feature.lat:.2f}, lon {feature.lon:.2f}. "
                                    f"Best at {best:%Y-%m-%d %H:%M}. "
                                    f"Sun {w['sun_alt']:.1f} deg over the feature, Moon "
                                    f"{self._moon_alt_shown(w['moon_alt']):.1f} deg up in a {self._sky_of(w)} sky."),
                })
            return columns, rows, events

        def open_graph():
            # The graph is opened in this window's place rather than over it:
            # one window for the feature at a time
            on_close()
            self.feature_graph_dialog(feature)

        actions = self._results_actions(
            dialog, go_to, results_for_export,
            lambda: (f"{feature.name.replace(' ', '_')}_"
                     f"{'same_lighting' if mode_var.get() == 'same' else mode_var.get()}"),
            extra=("Graph", open_graph))
        # The feature's name on the Moon, the same box the graph has: after
        # Save, with the buttons that act on the Moon and on the list rather
        # than among the choices of what is listed
        self._label_on_moon_box(actions, feature).pack(side=tk.LEFT, padx=(gap, 0))

        rescan()

        # Not modal, so the renderer's mouse stays in use while the list is
        # open - the view dragged and turned, a feature named with a click. The
        # renderer's keys that would open another window over it stay held
        # (see moon_renderer.window_holds_key); the clock may move, the list
        # being of the windows ahead of when it was worked out
        # Tall enough at first for the whole list, as the eclipse finder is
        self._show_results_window(win, self.PLANNER_WINDOW, listbox=listbox, rows=listbox.size())

    def _graph_alt_range(self, feature: MoonFeature) -> tuple:
        """
        The bottom and the top of the Graph's altitude axis for a feature, both
        worked out from where it lies rather than from the days on show, so the
        axis stays put while the graph is paged.

        The top is the highest its two curves - the Sun over it and the
        libration - can ever reach, rounded up to a multiple of 10. The Sun is
        highest over a feature when the subsolar point is nearest it, which is
        90 less the feature's latitude - less by as much as the subsolar point
        strays towards it from the equator. The Earth is highest when the
        sub-Earth point is nearest, and that point wanders over the rectangle
        libration carries it about in, and up to the observer's parallax
        beyond it any way (see GRAPH_SUBEARTH_LAT_MAX).

        The bottom is the lowest the libration can go, when the sub-Earth point
        is farthest away, rounded down to a multiple of 10 - but no lower than
        GRAPH_ALT_MIN, and no higher than 0: the horizon and the terminator
        band just above it are what the Sun curve is read for, and a near-side
        feature, whose libration never nears 0, would otherwise lose them. The
        Sun's own night, however deep, is not followed down.

        The Moon's own altitude in the observer's sky is not counted. It is the
        observer's rather than the feature's, it would lift nearly every axis
        to 70, and it would move the axis each time its box is ticked; while
        drawn, it is cut at the edges like any curve.
        """
        sun = 90.0 - max(0.0, abs(feature.lat) - self.GRAPH_SUBSOLAR_LAT_MAX)

        def angle_to(lat: float, lon: float) -> float:
            b0, b = math.radians(lat), math.radians(feature.lat)
            cos_angle = (math.sin(b0) * math.sin(b)
                         + math.cos(b0) * math.cos(b) * math.cos(math.radians(feature.lon - lon)))
            return math.degrees(math.acos(max(-1.0, min(1.0, cos_angle))))

        # The nearest and the farthest the sub-Earth point comes: the nearest on
        # the rectangle's edge, less the parallax - or no distance at all for a
        # feature inside it - and the farthest on its edge, plus the parallax
        lat_reach, lon_reach = self.GRAPH_SUBEARTH_LAT_MAX, self.GRAPH_SUBEARTH_LON_MAX
        steps = 64
        rim = ([(lat_reach * (2 * k / steps - 1), side * lon_reach)
                for side in (-1, 1) for k in range(steps + 1)]
               + [(side * lat_reach, lon_reach * (2 * k / steps - 1))
                  for side in (-1, 1) for k in range(steps + 1)])
        angles = [angle_to(lat, lon) for lat, lon in rim]
        if abs(feature.lat) <= lat_reach and abs(feature.lon) <= lon_reach:
            nearest = 0.0
        else:
            nearest = max(0.0, min(angles) - self.GRAPH_OBSERVER_PARALLAX)
        farthest = max(angles) + self.GRAPH_OBSERVER_PARALLAX

        highest = max(sun, 90.0 - nearest)
        top = min(90, max(10, 10 * math.ceil(highest / 10)))
        bottom = max(self.GRAPH_ALT_MIN, min(0, 10 * math.floor((90.0 - farthest) / 10)))
        return bottom, top

    def feature_graph_dialog(self, feature: MoonFeature):
        """
        Plot Sun altitude and libration presentation for a feature over a span
        of days - opening on the planner's own, the next PLANNER_SCAN_DAYS, and
        zoomed or paged from there, down to a single day - rather than the
        discrete windows the planner reduces them to, so a trend (a shallowing
        terminator pass, a libration peak drifting later each month) shows at a
        glance.

        Local visibility is drawn as a Sky/Moon ribbon: the Moon's altitude
        swings through a full cycle about once a day, which over a span of
        weeks would draw as a scribble rather than a trend - see
        astro.sample_feature_series. It is drawn as a third curve as well while
        its own box is ticked, at any span: over weeks the daily arcs run
        together into a band, which is worth seeing when it is asked for.
        Clicking the plot jumps the view to that moment, as the other planning
        dialogs do.
        """
        if self.rt is None or feature is None:
            return

        memory = self._window_memory(self.GRAPH_WINDOW)

        def before_close():
            # How tall the plot was dragged to, for the next graph to open at;
            # where the window stood is kept by _dialog_window
            memory["plot_h"] = plot_h
            stop_following()

        win, main_frame, on_close = self._dialog_window(
            f"{feature.name} - graph", before_close=before_close,
            remember=self.GRAPH_WINDOW)

        colours = self.GRAPH_COLOURS
        font = ('Consolas', 8)
        metrics = tkfont.Font(font=font)
        cell_w = metrics.measure('0')
        line_h = metrics.metrics('linespace')
        pad = max(2, round(cell_w * 2 / 3))
        line_w = max(1, cell_w // 5)
        rule = max(1, cell_w // 3)

        ribbon_h = line_h
        label_w = max(metrics.measure('-90°'), metrics.measure('Moon')) + 2 * pad

        # The plot fills a fixed share of the screen rather than a fixed
        # number of pixels per day: at 90% of screen width every day gets as
        # much room to click as the display allows, on a small window and a
        # 4K one alike, rather than the window's total size following the
        # screen only by accident of the font metrics scaling with it.
        width = round(win.winfo_screenwidth() * self.GRAPH_WIDTH_FRACTION)
        plot_w = max(self.GRAPH_DAYS, width - label_w - pad)

        plot_x0, plot_x1 = label_w, label_w + plot_w
        # A line of room above the plot's top line, for the time under the pointer
        plot_y0 = pad + line_h
        # Two thin strips straight under the plot's bottom edge for the
        # planner's windows - marks on the time axis rather than rows of their
        # own, so they take no labels
        strip_h = max(3, line_h // 3)
        width = plot_x1 + pad

        # The plot's height, and every place under it that follows from it -
        # the strips, the Sky and Moon ribbons, the dates, the canvas itself.
        # Set by lay_out, first for the height the last graph was left at and
        # again whenever the window is dragged taller or shorter (see
        # fit_height)
        plot_h = plot_y1 = term_y0 = term_y1 = libr_y0 = libr_y1 = 0
        sky_y0 = sky_y1 = moon_y0 = moon_y1 = date_y = height = 0
        plot_h_min = self.GRAPH_PLOT_LINES * line_h

        def lay_out(new_plot_h: int):
            nonlocal plot_h, plot_y1, term_y0, term_y1, libr_y0, libr_y1
            nonlocal sky_y0, sky_y1, moon_y0, moon_y1, date_y, height
            plot_h = max(plot_h_min, int(new_plot_h))
            plot_y1 = plot_y0 + plot_h
            term_y0, term_y1 = plot_y1, plot_y1 + strip_h
            libr_y0, libr_y1 = term_y1, term_y1 + strip_h
            sky_y0, sky_y1 = libr_y1 + pad, libr_y1 + pad + ribbon_h
            moon_y0, moon_y1 = sky_y1, sky_y1 + ribbon_h
            date_y = moon_y1 + pad
            height = date_y + line_h + pad

        lay_out(memory.get("plot_h") or self.GRAPH_PLOT_LINES * line_h)

        # The choices are gathered in a block of their own, which fit_rows puts
        # beside the readout or on a row above it once both have been measured
        controls_row = tk.Frame(main_frame)
        # What a click on the graph does to the camera, besides moving the clock.
        # Themed, as in the launcher, so the little circles follow the display:
        # Tk's own are drawn at much the same size whatever the screen, which on
        # a 4K one at 300% is a tenth the height of the lettering beside them
        view_var = tk.StringVar(value=self._graph_view)
        view_row = tk.Frame(controls_row)
        view_row.pack(side=tk.RIGHT)
        view_buttons = []
        for value, text in (("keep", "Keep view"), ("standard", "Standard view"),
                            ("centre", "View fixed on feature")):
            radio = ttk.Radiobutton(view_row, text=text, value=value, variable=view_var,
                                    command=lambda: apply_view())
            radio.pack(side=tk.LEFT)
            view_buttons.append(radio)
        # The Moon's altitude in the observer's sky, drawn as a curve while this
        # is ticked, at every span: over weeks its daily arcs run together into
        # a band rather than a trend, which is worth seeing if it is asked for.
        # Packed before the name's box, and so standing to the right of it: with
        # side=RIGHT the first packed is the furthest over
        moon_alt_var = tk.BooleanVar(value=self._graph_show_moon_alt)

        def toggle_moon_alt():
            self._graph_show_moon_alt = moon_alt_var.get()
            redraw()

        ttk.Checkbutton(controls_row, text="Show Moon altitude", variable=moon_alt_var,
                        command=toggle_moon_alt).pack(side=tk.RIGHT, padx=(0, 2 * cell_w))
        # The feature's name on the Moon, the same box the observation planner has
        self._label_on_moon_box(controls_row, feature).pack(
            side=tk.RIGHT, padx=(0, 2 * cell_w))

        # The readout of the moment under the pointer, or of the red line while
        # the pointer is away, on a row between the choices and the plot; the
        # graph's own title is in the window's title bar (set on each redraw, as
        # it says the span). Indented by the plot's left margin so it starts
        # where the time over the top line starts at its leftmost, and with no
        # padding or border of its own, which would put the lettering further in
        readout_row = tk.Frame(main_frame)
        readout_row.pack(fill=tk.X)
        status_var = tk.StringVar()
        tk.Label(readout_row, textvariable=status_var, font=font, padx=0, borderwidth=0,
                 fg=colours["readout"], anchor='w').pack(side=tk.LEFT, padx=(plot_x0, 0))

        # Against the left edge, so the plot's left margin measures from the same
        # place as the readout's indent even when the window is wider than the canvas
        canvas = tk.Canvas(main_frame, width=width, height=height,
                           highlightthickness=0, bg=win.cget('bg'))
        canvas.pack(pady=(4, 0), anchor='w')

        # "days" is the span on show, "step" its sampling in minutes and "day_w"
        # the width a day takes at that span - see set_span
        def step_for(days: int) -> int:
            """Sampling step for a span: GRAPH_STEP_MINUTES at the full span, finer in proportion."""
            return max(1, self.GRAPH_STEP_MINUTES * days // self.GRAPH_DAYS)

        state = {"start": None, "dts": [], "now_line": None, "hover_line": None, "hover_time": None,
                 "days": self._graph_span, "step": step_for(self._graph_span),
                 "day_w": plot_w / self._graph_span}

        def x_of(moment_utc) -> float:
            return (plot_x0 + (moment_utc - state["dts"][0]).total_seconds() / 86400.0
                    * state["day_w"])

        def clip_x(x: float) -> float:
            return min(max(x, plot_x0), plot_x1)

        # The altitude axis runs from the lowest the libration can go, or 0, up
        # to the highest the Sun and the libration can reach for this feature
        # (see _graph_alt_range)
        alt_bottom, alt_top = self._graph_alt_range(feature)
        alt_span = alt_top - alt_bottom

        def y_of(deg: float) -> float:
            return plot_y0 + (alt_top - deg) / alt_span * plot_h

        def band(y0: float, y1: float, spells: list, fill: str, min_w: float = 0.0):
            for start_utc, end_utc in spells:
                x0 = clip_x(x_of(max(start_utc, state["dts"][0])))
                x1 = clip_x(x_of(min(end_utc, state["dts"][-1])))
                # A window of an hour or two comes to less than a pixel across a
                # span of weeks, and would otherwise draw nothing at all
                x1 = max(x1, min(x0 + min_w, plot_x1))
                if x1 > x0:
                    canvas.create_rectangle(x0, y0, x1, y1, fill=fill, outline="")

        def curve(values, colour: str):
            """
            Draw a curve, left out wherever it runs under the bottom or over the
            top of the axis rather than pinned to the edge, where it would read
            as standing at that altitude - the Sun through the lunar night, and
            the Moon's altitude in the observer's sky, which the axis does not
            allow for, go past them. Each piece is cut at the edge itself, so it
            meets the edge rather than stopping a sample short of it.
            """
            lo, hi = float(alt_bottom), float(alt_top)
            points = [(x_of(t_utc), float(deg)) for t_utc, deg in zip(state["dts"], values)]
            runs, run = [], []

            def end_run():
                nonlocal run
                if len(run) >= 4:
                    runs.append(run)
                run = []

            for (x0, d0), (x1, d1) in zip(points, points[1:]):
                # The part of the step between two samples that stays within the
                # axis, as shares of the step: 0 at the first sample, 1 at the next
                if d1 == d0:
                    if not lo <= d0 <= hi:
                        end_run()
                        continue
                    enter, leave = 0.0, 1.0
                else:
                    at_lo, at_hi = (lo - d0) / (d1 - d0), (hi - d0) / (d1 - d0)
                    enter = max(0.0, min(at_lo, at_hi))
                    leave = min(1.0, max(at_lo, at_hi))
                    if enter > leave:
                        end_run()
                        continue
                if enter > 0.0 or not run:
                    end_run()
                    run = [x0 + (x1 - x0) * enter, y_of(d0 + (d1 - d0) * enter)]
                run += [x0 + (x1 - x0) * leave, y_of(d0 + (d1 - d0) * leave)]
                if leave < 1.0:
                    end_run()
            end_run()
            for run in runs:
                canvas.create_line(*run, fill=colour, width=line_w)

        def redraw():
            canvas.delete('all')
            moon_curve = moon_alt_var.get()
            win.title(f"{feature.name}  (lat {feature.lat:.2f}°, lon {feature.lon:.2f}°)  -  "
                      f"Sun altitude and libration over {state['days']} "
                      f"{'day' if state['days'] == 1 else 'days'}")
            try:
                series = astro.sample_feature_series(
                    state["start"], state["days"], feature.lat, feature.lon,
                    step_minutes=state["step"])
                chart = astro.find_visibility_chart(state["start"], state["days"])
                # Asked where the planner asks (see _planner_windows), so a
                # strip marks the same windows its list shows - including only
                # the best PLANNER_MAX_RESULTS in libration mode, as the list does.
                #
                # Their edges are asked for to the minute only where a step is
                # worth seeing, though. Over a wide span it is thinner than the
                # strip's own edge and the windows are many, so the scan is left
                # coarse and a strip stops at the samples that caught it; over a
                # short one an hour is a dozen pixels and there are few windows
                # to place, which is where a strip drawn from samples alone
                # visibly falls short of the times the planner lists
                refine = state["day_w"] / 24.0 >= self.GRAPH_REFINE_MIN_PX
                term_windows = self._planner_windows(False, state["start"], state["days"],
                                                     feature, refine)
                libr_windows = self._planner_windows(True, state["start"], state["days"],
                                                     feature, refine)
            except ValueError as e:
                # Scan start outside the bundled ephemeris kernel range
                state["dts"] = []
                canvas.config(height=3 * line_h + 2 * pad)
                canvas.create_text(pad, pad, text=str(e), anchor='nw',
                                   width=width - 2 * pad, font=font)
                return

            state["dts"] = series["times"]
            canvas.config(height=height)

            # Every 10 degrees on a short axis and every 30 on a tall one, on
            # multiples of the step so 0 is always among them, and the bottom
            # and the top besides - multiples of 10 a grid of 30 can pass over
            # - so the plot always says where it begins and ends
            grid = 10 if alt_span <= self.GRAPH_ALT_FINE_SPAN else 30
            levels = list(range(math.ceil(alt_bottom / grid) * grid, alt_top + 1, grid))
            for edge in (alt_bottom, alt_top):
                if edge not in levels:
                    levels.append(edge)
            for deg in levels:
                y = y_of(deg)
                canvas.create_line(plot_x0, y, plot_x1, y, fill=colours["grid"])
                canvas.create_text(plot_x0 - pad, y, anchor='e', font=font,
                                   text=f"{deg:+d}°" if deg else "0°")
            canvas.create_line(plot_x0, y_of(0.0), plot_x1, y_of(0.0),
                               fill=colours["zero"], width=2)
            # The top of the terminator window, unless the Sun never climbs that
            # high over the feature
            if self.PLANNER_SUN_ALT_MAX <= alt_top:
                y_thr = y_of(self.PLANNER_SUN_ALT_MAX)
                canvas.create_line(plot_x0, y_thr, plot_x1, y_thr,
                                   fill=colours["threshold"], dash=(4, 2))

            # A line and a date at local midnight - the first on or after the start
            # of the span, then every tick_days - so a date stands for the start of
            # its day rather than for whatever hour the span happened to begin at.
            # Each midnight is made from its own date on the observer's clock, so
            # it stays on 00:00 across a daylight saving change
            tick_days = max(1, state["days"] // 10)
            span_end = state["dts"][-1]
            day = self.in_observer_clock(state["dts"][0]).date()
            if self.from_observer_clock(datetime.combine(day, datetime.min.time())) < state["dts"][0]:
                day += timedelta(days=1)
            first = True
            while True:
                moment = self.from_observer_clock(datetime.combine(day, datetime.min.time()))
                if moment > span_end:
                    break
                x = x_of(moment)
                canvas.create_line(x, plot_y0, x, moon_y1, fill=colours["grid"])
                if first:
                    # The first date carries the year, and is started at its line
                    # rather than centred on it: wider than the others, it would
                    # otherwise run off the canvas with its line near the left edge
                    canvas.create_text(x, date_y, anchor='nw', font=font,
                                       text=f"{day:%d %b %Y}")
                    first = False
                else:
                    text = f"{day:%d %b}"
                    # Ended at its line instead near the right edge, for the same reason
                    anchor = 'ne' if x + metrics.measure(text) / 2 > width else 'n'
                    canvas.create_text(x, date_y, anchor=anchor, font=font, text=text)
                day += timedelta(days=tick_days)

            canvas.create_rectangle(plot_x0, sky_y0, plot_x1, sky_y1,
                                    fill=colours["night"], outline="")
            canvas.create_rectangle(plot_x0, moon_y0, plot_x1, moon_y1,
                                    fill=colours["night"], outline="")
            band(sky_y0, sky_y1, chart.sun_twilight, colours["twilight"])
            band(sky_y0, sky_y1, chart.sun_up, colours["day"])
            band(moon_y0, moon_y1, chart.moon_up, colours["moon"])
            band(term_y0, term_y1, [(w["start"], w["end"]) for w in term_windows],
                 colours["terminator_window"], min_w=1)
            band(libr_y0, libr_y1, [(w["start"], w["end"]) for w in libr_windows],
                 colours["libration_window"], min_w=1)
            canvas.create_text(plot_x0 - pad, (sky_y0 + sky_y1) / 2, text="Sky",
                               anchor='e', font=font)
            canvas.create_text(plot_x0 - pad, (moon_y0 + moon_y1) / 2, text="Moon",
                               anchor='e', font=font)
            canvas.create_rectangle(plot_x0, plot_y0, plot_x1, moon_y1, outline=colours["grid"])

            # The Moon's first, so its daily arcs pass under the two slow curves
            # rather than breaking them up
            if moon_curve:
                curve(series["moon_alt"], colours["moon_alt"])
            curve(series["sun_alt"], colours["sun_alt"])
            curve(series["earth_alt"], colours["earth_alt"])

            # Everything was deleted above, both lines and the pointer's time with them
            state["now_line"] = None
            state["hover_line"] = None
            state["hover_time"] = None
            place_now_line()
            # Put the pointer's line and time back if the pointer is still over the
            # graph - after a click, a page or a change of span - rather than
            # leaving them gone until it next moves
            if pointer["x"] is not None:
                place_hover(pointer["x"], pointer["y"])
            else:
                show_now_readout()

        def place_now_line():
            """
            Draw the red line at the moment the app is showing, moving it from
            wherever it stood, or leave it off when that moment is outside the
            span. On its own, so a step in time moves the line without the whole
            graph - and its searches - being done again.
            """
            if state["now_line"] is not None:
                canvas.delete(state["now_line"])
                state["now_line"] = None
            now_utc = self.dt_local.astimezone(timezone.utc)
            if state["dts"] and state["dts"][0] <= now_utc <= state["dts"][-1]:
                x = x_of(now_utc)
                state["now_line"] = canvas.create_line(x, plot_y0, x, moon_y1,
                                                       fill=colours["today"], width=rule)

        def apply_view():
            """
            Put the camera where the view choice says: left as it is, back on
            the standard view the End key gives, or on the feature.

            Left as it is, the camera still follows the Moon's apparent size for
            the new date, as a Q or W step does; the Moon turns under it all the
            same, by libration and, out of parallactic mode, with the hour.

            On the feature it is centred even when turned past the limb, the
            camera swinging round to face it on the far side: center_on_lat_lon
            approaches any point along its own outward normal, so that is as
            sound a view as any on the near side.
            """
            mode = view_var.get()
            self._graph_view = mode
            if mode == "standard":
                self.reset_to_default_view()
            elif mode == "centre":
                self.center_on_feature(feature)

        def go_to(event):
            # A click on a canvas does not take the keyboard in Tk, so after a
            # click on a span or a box the keys would stay with it, theirs alone;
            # taken back to the window here, they go on to the Moon (see
            # moon_renderer.window_holds_key)
            win.focus_set()
            if not state["dts"] or not (plot_x0 <= event.x <= plot_x1) \
                    or not (plot_y0 <= event.y <= moon_y1):
                return
            target = state["dts"][0] + timedelta(days=(event.x - plot_x0) / state["day_w"])
            self._go_to_moment(self.in_observer_clock(target))
            # Only the red line follows the clock, and a click inside the span
            # keeps it inside, so the line is moved as a step moves it rather
            # than the graph and its searches being done again
            place_now_line()
            apply_view()

        canvas.bind('<Button-1>', go_to)

        pointer = {"x": None, "y": None, "pending": False}

        def place_time(x, moment_local):
            """
            The time over the plot's top line, centred on x but kept clear of
            the top label on the left and of the canvas edge on the right.

            It stands over whichever line the readout is speaking for: the grey
            one under the pointer, or the red one when the pointer is away.
            """
            text = f"{moment_local:%d %b %a %H:%M}"
            half = metrics.measure(text) / 2
            cx = max(plot_x0 + half, min(width - half, x))
            if state["hover_time"] is None:
                state["hover_time"] = canvas.create_text(
                    cx, plot_y0 - 1, anchor='s', font=font, fill=colours["readout"], text=text)
            else:
                canvas.coords(state["hover_time"], cx, plot_y0 - 1)
                canvas.itemconfigure(state["hover_time"], text=text)

        def clear_time():
            if state["hover_time"] is not None:
                canvas.delete(state["hover_time"])
                state["hover_time"] = None

        def place_hover(x, y):
            """
            Draw the grey line through the pointer and the time over the top
            line, or take them away when the pointer is off the plot.

            On its own so a redraw can put them back where the pointer still is:
            a redraw clears the whole canvas, and they would otherwise stay gone
            until the pointer next moved.
            """
            # A vertical line through the pointer, moved at once rather than on
            # idle: shifting one canvas line is cheap, and a line lagging the
            # pointer would be the thing noticed. Below the red line for the
            # moment on show, which stays on top
            if state["dts"] and plot_x0 <= x <= plot_x1 and plot_y0 <= y <= moon_y1:
                if state["hover_line"] is None:
                    state["hover_line"] = canvas.create_line(
                        x, plot_y0, x, moon_y1, fill=colours["grid"])
                else:
                    canvas.coords(state["hover_line"], x, plot_y0, x, moon_y1)
                if state["now_line"] is not None:
                    canvas.tag_raise(state["now_line"])
                # The time at the pointer, over the top line, on top of the grey
                # line. Only the pointer's place is needed for it, so it moves
                # with the line rather than waiting for the readout
                place_time(x, self.in_observer_clock(
                    state["dts"][0] + timedelta(days=(x - plot_x0) / state["day_w"])))
            else:
                # Only the grey line goes. The time and the line of figures are
                # left to read_out, which falls back to the red line's moment
                if state["hover_line"] is not None:
                    canvas.delete(state["hover_line"])
                    state["hover_line"] = None

        def hover(event):
            """
            Note where the pointer is, and read out that moment once Tk is idle.

            The readout is worked out exactly for the moment rather than taken
            between the graph's samples: the Moon's altitude moves fast and
            bends near the horizon, and between two-hour samples it was out by
            degrees. One exact calculation takes a few
            milliseconds, and asking for it when idle rather than on every
            motion event means a quick sweep of the pointer asks only once.
            """
            pointer["x"], pointer["y"] = event.x, event.y
            place_hover(event.x, event.y)
            if not pointer["pending"]:
                pointer["pending"] = True
                canvas.after_idle(read_out)

        def status_for(moment_utc) -> str:
            """
            The line for a moment - whether the feature can be seen then at all,
            and the three figures that answer it: the Sun over the feature, the
            libration and the Moon's altitude in the observer's sky - so a click
            can be aimed rather than guessed from the curves, with a short note
            by a value when it is the one standing in the way.

            Empty past the end of the bundled ephemeris kernels.
            """
            try:
                at = astro.sample_feature_series(moment_utc, 0, feature.lat, feature.lon)
            except ValueError:
                return ""
            # The moment's date and time are shown over the plot, by the pointer
            # A short note beside the Sun or the libration when it means the feature
            # cannot be seen: in lunar night or on the far side, where those curves
            # are below 0°. The Moon's altitude has none - its note flickered on and
            # off as the pointer crossed the thresholds. The Sun and libration parts
            # are padded to the widest they get, note and all, so in the fixed-pitch
            # status font each value after them starts in the same place
            sun = float(at["sun_alt"][0])
            libration = float(at["earth_alt"][0])
            moon = float(at["moon_alt"][0])
            sun_part = f"{sun:+5.1f}°{' (lunar night)' if sun < 0.0 else ''}"
            sun_width = len(f"{-90.0:+5.1f}° (lunar night)")
            libration_part = f"{libration:+5.1f}°{' (far side)' if libration < 0.0 else ''}"
            libration_width = len(f"{-90.0:+5.1f}° (far side)")
            # The three answers in one word, at the end of the line behind the
            # figures that decide it: the feature is seen when the Sun is up over
            # it, when the libration has it turned toward Earth, and when the
            # Moon itself is above the observer's horizon. A daylit sky is not
            # counted against it - the Moon is watched by day as well, with the
            # fainter detail washed out.
            # Right-aligned in the room "not visible" takes, so that "visible"
            # itself stands in the same place whether or not the "not" is there,
            # and the figures behind it stand still too
            seen = "visible" if sun > 0.0 and libration > 0.0 and moon > 0.0 else "not visible"
            # The Moon's figure carries no note of its own, so on its own it
            # would leave the verdict a bare separator away while the figures
            # before it stand a note's width apart. It is padded to the room the
            # libration's takes, so the gap before the verdict reads as the gaps
            # between the figures do
            moon_part = f"{moon:+5.1f}°"
            return (f"Sun over {feature.name}: "
                    f"{sun_part:<{sun_width}}          Libration: {libration_part:<{libration_width}}"
                    f"          Moon alt: {moon_part:<{libration_width}}"
                    f"          {feature.name} is {seen:>{len('not visible')}}")

        def show_now_readout():
            """
            Put the time over the plot and the figures in the line for the red
            line - the moment the renderer is showing - which is what they stand
            for whenever the pointer is away from the plot: as the window opens,
            after a step of the clock, and once the pointer has left. Both are
            cleared when that moment is outside the span on show, there being no
            red line then to speak for.
            """
            now_utc = self.dt_local.astimezone(timezone.utc)
            if not state["dts"] or not (state["dts"][0] <= now_utc <= state["dts"][-1]):
                clear_time()
                status_var.set("")
                return
            place_time(x_of(now_utc), self.in_observer_clock(now_utc))
            status_var.set(status_for(now_utc))

        def read_out():
            """
            Fill the line for the moment under the pointer, or for the red line
            when the pointer is off the plot. Called when Tk is idle - see hover.
            """
            pointer["pending"] = False
            if not canvas.winfo_exists():
                return
            x, y = pointer["x"], pointer["y"]
            if x is None or not state["dts"] or not (plot_x0 <= x <= plot_x1) \
                    or not (plot_y0 <= y <= moon_y1):
                show_now_readout()
                return
            status_var.set(status_for(
                state["dts"][0] + timedelta(days=(x - plot_x0) / state["day_w"])))

        canvas.bind('<Motion>', hover)

        def leave(event):
            # Forget the pointer, so a readout still waiting for idle does not
            # put the grey line back once the pointer has gone; the time and the
            # figures stay up, now speaking for the red line
            pointer["x"] = None
            if state["hover_line"] is not None:
                canvas.delete(state["hover_line"])
                state["hover_line"] = None
            show_now_readout()

        canvas.bind('<Leave>', leave)

        legend = tk.Frame(main_frame)
        legend.pack(fill=tk.X, pady=(2 * pad, 0))
        # Each curve carries what it means as a hint: the Sun's and the
        # libration's are altitudes above the feature's own horizon rather than
        # anything an eyepiece shows directly, and the libration one is a single
        # figure standing for what an almanac prints as two (see
        # astro.sample_feature_series).
        sun_hint = (
            "Sun altitude over the feature, which sets how long its shadows are.\n"
            "0° is sunrise or sunset there; below that the feature is in lunar\n"
            f"night. The dashed line is the {self.PLANNER_SUN_ALT_MAX:.0f}° the observation planner\n"
            "takes as the top of the terminator window.")
        libration_hint = (
            "How far inside the limb the feature lies, as seen from your site:\n"
            "the altitude of the Earth above the feature's own horizon. 90° is\n"
            "the centre of the disk, 0° exactly on the limb, and below 0° it has\n"
            "turned onto the far side, out of sight.\n"
            "The lower it is, the more the feature is squashed toward the limb:\n"
            "at 30° it looks half as wide as at the centre, at 10° about a sixth.")
        moon_alt_hint = (
            "The Moon's altitude in your sky, which swings through a cycle a\n"
            "day: at the shorter spans each day's arc shows how high it gets,\n"
            "and over weeks the arcs run together into a band.\n"
            "Drawn while Show Moon altitude is ticked.\n"
            f"The observation planner's windows need it at least {self._moon_alt_min:g}° up.")
        dash_hint = (
            "The top of the band the observation planner counts as near the\n"
            f"terminator: it lists the times the Sun stands between 0° and {self.PLANNER_SUN_ALT_MAX:.0f}°\n"
            "over the feature (see find_terminator_windows).\n"
            "Below 0° the feature is in lunar night. Between 0° and this line\n"
            "the Sun is low over it, so it is lit with long shadows and its\n"
            "relief stands out. Above the line the Sun climbs, the shadows\n"
            "shorten and the detail flattens.\n"
            f"{self.PLANNER_SUN_ALT_MAX:.0f}° is about one Earth day past sunrise there, the Sun\n"
            "crossing a lunar location at some 0.5° an hour.\n"
            "It is a mark for the Sun curve alone - the libration curve shares\n"
            "the same axis, and crosses it meaning nothing.")
        # The Sky ribbon's two lighter bands, the darkest being night itself and
        # left unlabelled: it is the ribbon's own background, not a band drawn on it
        twilight_hint = (
            "The Sky ribbon: the Sun between your horizon and "
            f"{abs(astro.NAUTICAL_TWILIGHT_DEGREES):.0f}° below it.\n"
            "Darker than that is night, the ribbon's background, which is what\n"
            "the observation planner's dark-sky filter asks for.")
        daylight_hint = (
            "The Sky ribbon: the Sun above your horizon.\n"
            "The Moon can be watched by day - it is the sky's brightness, not\n"
            "the Moon's, that washes the fainter detail out.")
        # The planner's dark-sky filter is set there and cannot change while this
        # window is open, the planner being closed, so it is read once here
        dark_hint = ("\nOnly while the sky is dark, as the planner is set to."
                     if self._planner_dark_only else "")
        terminator_window_hint = (
            "Windows the Observation Planner lists under \"near the terminator\":\n"
            f"the Sun 0-{self.PLANNER_SUN_ALT_MAX:.0f}° over the feature, the feature turned toward\n"
            f"Earth and the Moon at least {self._moon_alt_min:g}° up in your sky."
            f"{dark_hint}")
        libration_window_hint = (
            "Windows the Observation Planner lists under \"best presented (libration)\":\n"
            f"the feature turned toward Earth, the Sun at least {self.PLANNER_LIBRATION_SUN_ALT_MIN:.0f}° "
            f"over it and the Moon at least {self._moon_alt_min:g}° up.\n"
            f"Only its {self.PLANNER_MAX_RESULTS} best, as in the list.{dark_hint}")
        def line_entry(text: str, colour: str, hint: str):
            """A curve's entry: a bar of its colour, then what it is."""
            swatch = tk.Frame(legend, bg=colour, width=2 * cell_w, height=line_w + 2,
                              highlightthickness=0)
            swatch.pack(side=tk.LEFT)
            swatch.pack_propagate(False)
            label = tk.Label(legend, text=text, font=font)
            label.pack(side=tk.LEFT, padx=(max(1, cell_w // 2), cell_w + pad))
            # On the lettering as well as the swatch, which is a few pixels tall
            ToolTip(swatch, hint)
            ToolTip(label, hint)

        def band_entry(text: str, colour: str, hint: str = None):
            """A ribbon's or a window strip's entry: a small filled box, then what it is."""
            swatch = tk.Frame(legend, bg=colour, width=line_w + 4, height=line_h - pad,
                              highlightthickness=1, highlightbackground="#808080")
            swatch.pack(side=tk.LEFT)
            swatch.pack_propagate(False)
            label = tk.Label(legend, text=text, font=font)
            label.pack(side=tk.LEFT, padx=(max(1, cell_w // 2), cell_w + pad))
            if hint:
                ToolTip(swatch, hint)
                ToolTip(label, hint)

        # Read left to right, working inward from the observer: the sky over the
        # site, the Moon in it - when it is up and how high - then the Sun over
        # the feature and the libration, each beside the window it decides, and
        # last the line that caps the terminator window
        band_entry("Daylight", colours["day"], daylight_hint)
        band_entry("Twilight", colours["twilight"], twilight_hint)
        band_entry("Moon up", colours["moon"])
        line_entry("Moon altitude", colours["moon_alt"], moon_alt_hint)
        line_entry("Sun over feature", colours["sun_alt"], sun_hint)
        line_entry("Libration (Earth alt)", colours["earth_alt"], libration_hint)
        band_entry("Libration window", colours["libration_window"], libration_window_hint)
        band_entry("Terminator window", colours["terminator_window"], terminator_window_hint)
        # The threshold line is dashed, which a coloured Frame cannot show, so
        # its sample is drawn the way the line itself is drawn on the plot
        dash_h = line_w + 2
        dash_swatch = tk.Canvas(legend, width=2 * cell_w, height=dash_h,
                                highlightthickness=0, bg=legend.cget('bg'))
        dash_swatch.pack(side=tk.LEFT)
        dash_swatch.create_line(0, dash_h / 2, 2 * cell_w, dash_h / 2,
                                fill=colours["threshold"], dash=(4, 2), width=line_w)
        dash_label = tk.Label(legend, font=font,
                              text=f"Terminator window top ({self.PLANNER_SUN_ALT_MAX:.0f}°)")
        dash_label.pack(side=tk.LEFT, padx=(max(1, cell_w // 2), cell_w + pad))
        ToolTip(dash_swatch, dash_hint)
        ToolTip(dash_label, dash_hint)
        # Everything this window does, under one word rather than across the
        # row: the legend has no room for a line of instructions, and what is
        # worth saying about the wheel, the keys and the buttons is longer than
        # a line anyway
        # A bullet to each entry. The tooltip's font is proportional, so a line
        # carried over is indented by the three spaces that come nearest the
        # width of the bullet and its space, keeping it under the entry's text
        help_hint = (
            "• Click the graph to go to that moment.\n"
            "• The mouse wheel over the graph zooms the time axis, 60 days down\n"
            "   to 1, keeping the moment under the pointer where it is.\n"
            "• Drag the window's bottom edge to make the graph taller.\n"
            "• ◀ ▶ page the graph a span back or on.\n"
            "• Left puts the moment on show back at the left edge, where the\n"
            "   graph opened with it, and Middle puts it in the middle, keeping\n"
            "   the span.\n"
            "• Span (days) sets the axis to 60, 15 or 5 days about that moment;\n"
            "   between those, the wheel's spans show no button chosen.\n"
            "• Keep view / Standard view / View fixed on feature say what a\n"
            "   click does to the camera.\n"
            "• Label on Moon puts the feature's name on the Moon.\n"
            "• Show Moon altitude draws the Moon's altitude in your sky, whose\n"
            "   daily arcs read best at the shorter spans.\n"
            "• Whether the feature is visible is judged at its centre.")
        help_label = tk.Label(legend, text="Help", font=font, fg='#606060')
        help_label.pack(side=tk.LEFT)
        ToolTip(help_label, help_hint)

        def page(days: int):
            state["start"] += timedelta(days=days)
            redraw()

        def show(days: int, start: datetime):
            """
            Draw a span of days from start, stretching or squeezing the time
            axis to it and sampling finer the shorter it is. The span is kept
            for the rest of the session, and for the next (see renderer_settings).
            """
            self._graph_span = days
            state["days"] = days
            state["step"] = step_for(days)
            state["day_w"] = plot_w / days
            state["start"] = start
            redraw()

        def centre_on_moment(days: int):
            """Show a span of days with the moment the app is showing in its middle."""
            show(days, self.dt_local - timedelta(days=days / 2))

        def set_span():
            """
            Show the span chosen, centred on the moment the app is showing, so a
            day picked at the wide span can be zoomed into and an hour picked in
            it.
            """
            centre_on_moment(span_var.get())

        def left():
            """Put the moment on show back at the left edge, where the graph opened with it."""
            state["start"] = self.dt_local
            redraw()

        def centre():
            """
            Put the moment on show in the middle of the span, the span kept as it
            is - what a span button does when it changes the span, without the
            change - so the days either side of it are both in view.
            """
            centre_on_moment(state["days"])

        # The span and the buttons in a block of their own, which
        # fit_rows puts at the end of the legend's row where there is room for
        # it, and on a row under the legend where there is not
        legend_controls = tk.Frame(main_frame)
        tk.Button(legend_controls, text="Close", command=on_close, width=10).pack(side=tk.RIGHT)
        # Beside Left, the two of them taking the graph back to the moment on
        # show - Left to the left edge, Middle to the middle
        tk.Button(legend_controls, text="Middle", command=centre, width=10).pack(
            side=tk.RIGHT, padx=(0, pad + 2))
        tk.Button(legend_controls, text="Left", command=left, width=10).pack(
            side=tk.RIGHT, padx=(0, pad + 2))
        tk.Button(legend_controls, text="▶", width=2,
                  command=lambda: page(state["days"])).pack(side=tk.RIGHT, padx=(0, pad + 2))
        tk.Button(legend_controls, text="◀", width=2,
                  command=lambda: page(-state["days"])).pack(side=tk.RIGHT)
        # Themed, as the other choices here, so the circles follow the display
        span_var = tk.IntVar(value=self._graph_span)
        span_row = tk.Frame(legend_controls)
        span_row.pack(side=tk.RIGHT, padx=(0, 2 * cell_w))
        tk.Label(span_row, text="Span (days):", font=font).pack(side=tk.LEFT)
        for days in self.GRAPH_SPANS:
            ttk.Radiobutton(span_row, text=str(days), value=days, variable=span_var,
                            command=set_span).pack(side=tk.LEFT)

        # The mouse wheel zooms the time axis through GRAPH_ZOOM_SPANS, keeping
        # the moment under the pointer where it is. Bound on the window rather
        # than the canvas, since Tk on Windows can hand the wheel to whichever
        # widget has the focus, and only a turn over the graph zooms. Notches
        # are gathered and the zoom done when Tk is idle, as a redraw takes a
        # tenth to a third of a second: a quick spin redraws once, not per notch
        wheel = {"turn": 0, "notches": 0, "x": plot_x0, "pending": False}

        def zoom(event):
            x = event.x_root - canvas.winfo_rootx()
            y = event.y_root - canvas.winfo_rooty()
            if not state["dts"] or not (0 <= x < canvas.winfo_width()) \
                    or not (0 <= y < canvas.winfo_height()):
                return None
            # A notch is 120; a touchpad sends it in smaller pieces
            wheel["turn"] += event.delta
            notches = int(wheel["turn"] / 120)
            wheel["turn"] -= notches * 120
            if notches:
                wheel["notches"] += notches
                wheel["x"] = clip_x(x)
                if not wheel["pending"]:
                    wheel["pending"] = True
                    canvas.after_idle(zoomed)
            return "break"

        def zoomed():
            wheel["pending"] = False
            if not canvas.winfo_exists():
                return
            notches, wheel["notches"] = wheel["notches"], 0
            spans = self.GRAPH_ZOOM_SPANS
            # Turned away from you, the wheel zooms in - toward the shorter spans
            at = min(range(len(spans)), key=lambda k: abs(spans[k] - state["days"]))
            days = spans[max(0, min(len(spans) - 1, at + notches))]
            if days == state["days"]:
                return
            share = (wheel["x"] - plot_x0) / plot_w
            moment = state["start"] + timedelta(days=share * state["days"])
            span_var.set(days)   # no button chosen when the span is none of theirs
            show(days, moment - timedelta(days=share * days))

        win.bind('<MouseWheel>', zoom)

        def fit_rows():
            """
            Put each block of controls at the end of the row it belongs to, or on
            a row of its own against the left edge where the two together would
            be wider than the plot.

            Measured rather than settled once and for all: the plot takes a share
            of the screen while the lettering follows the display's dots per inch,
            so a row that sits comfortably at 100% on a FullHD screen runs off a
            4K one at 300%, the lettering being three times the size where the
            screen is only twice as wide.

            Called after the first draw, the readout carrying a line by then -
            and every line it carries is padded to the same width, so one of them
            measures them all (see status_for).
            """
            for block, row, above in ((controls_row, readout_row, True),
                                      (legend_controls, legend, False)):
                block.pack_forget()
                main_frame.update_idletasks()
                if row.winfo_reqwidth() + block.winfo_reqwidth() <= width:
                    block.pack(in_=row, side=tk.RIGHT)
                    # The block belongs to the frame these rows belong to, and is
                    # only laid out inside this one. Made before the row, it
                    # stands lower in the stacking order, and the row's own
                    # background is drawn straight over it - so it is lifted
                    block.lift(row)
                elif above:
                    # Set apart from each other now the row is theirs alone:
                    # packed tight to share a row with the readout, the three
                    # read as one run of lettering. Spaced after the measuring
                    # above, so the width they are judged on is the tight one
                    for radio in view_buttons[:-1]:
                        radio.pack_configure(padx=(0, 2 * cell_w))
                    # Indented as the readout is, so the first box stands over
                    # the "Sun over ..." the line below it starts with
                    block.pack(side=tk.TOP, anchor='w', before=readout_row,
                               padx=(plot_x0, 0))
                else:
                    block.pack(side=tk.TOP, anchor='w', after=legend)

        left()    # the first draw starts at the moment the app is showing
        fit_rows()

        # Dragging the window's edge makes the plot taller or shorter,
        # everything under it moving with it (see _follow_window_size). A
        # redraw takes a tenth to a third of a second, so the curves are drawn
        # again only once the dragging stops for a moment
        def fit(_spare_w: int, spare_h: int):
            if not state["dts"]:
                return None
            lay_out(plot_h + spare_h)
            return width, height

        self._follow_window_size(main_frame, canvas, fit, redraw,
                                 redraw_ms=self.GRAPH_RESIZE_MS, horizontal=False)

        # The red line follows the clock wherever it is moved from - Q and W in
        # the main window, the time toolbar, the profile - as it follows this
        # window's own clicks; and the time and the figures with it
        # while the pointer is away. A clock gone past either end of the span
        # takes the graph with it, by as many whole spans as it went, as ◀ ▶
        # page it - so the red line stays in view. The figures, worked out
        # exactly for the moment at a few milliseconds each, wait until Tk is
        # idle, as the pointer's do (see hover): a held Q or W moves the clock
        # some thirty times a second, and they need working out only once it
        # pauses
        def clock_moved():
            if state["dts"]:
                now_utc = self.dt_local.astimezone(timezone.utc)
                start_utc = state["start"].astimezone(timezone.utc)
                spans = math.floor((now_utc - start_utc) / timedelta(days=state["days"]))
                if spans:
                    page(spans * state["days"])
                    return
            place_now_line()
            if pointer["x"] is None and not pointer["pending"]:
                pointer["pending"] = True
                canvas.after_idle(read_out)

        stop_following = self.follow_clock(clock_moved)

        # Not modal, so the renderer's mouse stays in use while the graph is
        # open - the view dragged with the right button, turned with the left -
        # which a grab would stop, as it stops every button pressed outside the
        # window. The renderer's keys that would open a dialog over this one
        # stay held (see moon_renderer.window_holds_key).
        # Taller or shorter only: its width is the share of the screen the plot
        # is made for. No shorter than it opens at the first time
        self._show_tool_window(win, self.GRAPH_WINDOW, resizable=(False, True),
                               shrink=(0, plot_h - plot_h_min))
