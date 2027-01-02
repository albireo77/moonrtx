from multiprocessing import Process
import calendar
import threading
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox, ttk
from datetime import datetime
from zoneinfo import available_timezones
import os
import json

from tzlocal import get_localzone_name

from moonrtx.display import ToolTip, make_dpi_aware, starmap_target_width
from moonrtx.shared_types import MAP_TOO_LARGE_EXIT_CODE, InitView, Observer
from moonrtx.moon_renderer import run_renderer_process
from moonrtx.view_orientation import (VIEW_ORIENTATIONS, VIEW_ORIENTATION_NSWE,
                                      VIEW_ORIENTATION_NSEW, VIEW_ORIENTATION_SNEW,
                                      VIEW_ORIENTATION_SNWE)
from moonrtx.main import (
    get_date_time_local,
    date_problem,
    resolve_timezone,
    check_elevation_file,
    elevation_problem,
    check_color_file,
    COLOR_DOWNSCALE_FACTORS,
    get_starmap_file,
    check_gpu_architecture,
    check_plotoptix_version,
    DEFAULT_ELEVATION_FILE_LOCAL_PATH,
    APP_NAME,
    DEFAULT_COLOR_FILE_LOCAL_PATH,
    MOON_FEATURES_FILE_LOCAL_PATH,
    DATA_DIRECTORY_PATH,
    BASE_PATH
)

# IANA zone names for the timezone box. A zone carries the daylight saving and
# historical rules, so the offset of each date follows from it - which an offset
# chosen by hand cannot do (see main.resolve_timezone).
_TIMEZONES = sorted(available_timezones())

# The name of the preset last chosen, loaded again when the launcher opens
LAST_PRESET_FILE_PATH = os.path.join(DATA_DIRECTORY_PATH, "launcher_preset.json")


class CalendarPopup(tk.Toplevel):
    """Simple calendar popup for date selection."""

    def __init__(self, parent, year=None, month=None, day=None):
        super().__init__(parent)
        self.transient(parent)
        self.grab_set()
        self.title("Select Date")
        self.resizable(False, False)

        self.result = None
        self.cal = calendar.Calendar(firstweekday=0)  # Monday first

        now = datetime.now()
        self.year = year or now.year
        self.month = month or now.month
        self.selected_day = day

        self._build_ui()

        # Center on parent
        self.update_idletasks()
        x = parent.winfo_rootx() + (parent.winfo_width() - self.winfo_width()) // 2
        y = parent.winfo_rooty() + (parent.winfo_height() - self.winfo_height()) // 2
        self.geometry(f"+{x}+{y}")

        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.wait_window()

    def _build_ui(self):
        nav = tk.Frame(self)
        nav.pack(fill=tk.X, padx=5, pady=5)

        tk.Button(nav, text="\u25C0", command=self._prev_month, width=3).pack(side=tk.LEFT)
        self.month_label = tk.Label(nav, text="", font=("", 10, "bold"), width=18)
        self.month_label.pack(side=tk.LEFT, expand=True)
        tk.Button(nav, text="\u25B6", command=self._next_month, width=3).pack(side=tk.RIGHT)

        self.days_frame = tk.Frame(self)
        self.days_frame.pack(padx=5, pady=(0, 5))

        self._render_month()

    def _render_month(self):
        for w in self.days_frame.winfo_children():
            w.destroy()

        self.month_label.config(text=f"{calendar.month_name[self.month]} {self.year}")

        for i, day_name in enumerate(["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]):
            tk.Label(self.days_frame, text=day_name, width=4, font=("", 9, "bold")).grid(row=0, column=i)

        today = datetime.now()
        for row_idx, week in enumerate(self.cal.monthdayscalendar(self.year, self.month)):
            for col_idx, day in enumerate(week):
                if day == 0:
                    tk.Label(self.days_frame, text="", width=4).grid(row=row_idx + 1, column=col_idx)
                else:
                    btn = tk.Button(self.days_frame, text=str(day), width=4,
                                    command=lambda d=day: self._select(d))
                    if day == self.selected_day:
                        btn.config(relief=tk.SUNKEN, bg="lightblue")
                    elif (day == today.day and self.month == today.month
                          and self.year == today.year):
                        btn.config(fg="blue")
                    btn.grid(row=row_idx + 1, column=col_idx)

    def _prev_month(self):
        if self.month == 1:
            self.month = 12
            self.year -= 1
        else:
            self.month -= 1
        self.selected_day = None
        self._render_month()

    def _next_month(self):
        if self.month == 12:
            self.month = 1
            self.year += 1
        else:
            self.month += 1
        self.selected_day = None
        self._render_month()

    def _select(self, day):
        self.result = f"{self.year:04d}-{self.month:02d}-{day:02d}"
        self.destroy()


class MainWindow(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"{APP_NAME} - GUI Launcher")
        self.resizable(False, False)
        self._build_ui()
        # Freeze window size after layout so status label updates don't resize it
        self.update_idletasks()
        self.geometry(self.geometry())
        self._load_last_preset()

    def _build_ui(self):

        frm = tk.Frame(self)
        frm.pack(padx=10, pady=10)

        tk.Label(frm, text="Observer latitude:").grid(row=0, column=0, sticky=tk.E, pady=2)
        tk.Label(frm, text="Observer longitude:").grid(row=1, column=0, sticky=tk.E, pady=2)
        tk.Label(frm, text="Elevation (meters):").grid(row=2, column=0, sticky=tk.E, pady=2)
        tk.Label(frm, text="Time:").grid(row=3, column=0, sticky=tk.E, pady=2)
        tk.Label(frm, text="Timezone:").grid(row=4, column=0, sticky=tk.E, pady=2)
        tk.Label(frm, text="View orientation:").grid(row=5, column=0, sticky=tk.E, pady=2)
        tk.Label(frm, text="Color downscale:").grid(row=6, column=0, sticky=tk.E, pady=2)
        tk.Label(frm, text="Elevation downscale:").grid(row=7, column=0, sticky=tk.E, pady=2)
        tk.Label(frm, text="Elevation file:").grid(row=8, column=0, sticky=tk.E, pady=2)
        tk.Label(frm, text="Color file:").grid(row=9, column=0, sticky=tk.E, pady=2)
        tk.Label(frm, text="Brightness:").grid(row=10, column=0, sticky=tk.E, pady=2)
        tk.Label(frm, text="Gamma:").grid(row=11, column=0, sticky=tk.E, pady=2)
        tk.Label(frm, text="Time step (minutes):").grid(row=12, column=0, sticky=tk.E, pady=2)
        tk.Label(frm, text="Init view parameter:").grid(row=13, column=0, sticky=tk.E, pady=2)
        tk.Label(frm, text="Parallactic mode:").grid(row=14, column=0, sticky=tk.E, pady=2)
        tk.Label(frm, text="No stars:").grid(row=15, column=0, sticky=tk.E, pady=2)
        tk.Label(frm, text="Full screen:").grid(row=16, column=0, sticky=tk.E, pady=2)

        self.lat_dir_var = tk.StringVar(value="N")
        self.lon_dir_var = tk.StringVar(value="E")

        self.lat_decimal_frame = tk.Frame(frm)
        self.lat_decimal_frame.grid(row=0, column=1, sticky=tk.EW, pady=2)
        ttk.Combobox(self.lat_decimal_frame, width=2, state="readonly",
                     values=["N", "S"], textvariable=self.lat_dir_var).pack(side=tk.LEFT, padx=(0, 4))
        self.lat_decimal = tk.Entry(self.lat_decimal_frame)
        self.lat_decimal.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.lon_decimal_frame = tk.Frame(frm)
        self.lon_decimal_frame.grid(row=1, column=1, sticky=tk.EW, pady=2)
        ttk.Combobox(self.lon_decimal_frame, width=2, state="readonly",
                     values=["E", "W"], textvariable=self.lon_dir_var).pack(side=tk.LEFT, padx=(0, 4))
        self.lon_decimal = tk.Entry(self.lon_decimal_frame)
        self.lon_decimal.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.elevation_entry = tk.Entry(frm, width=5)
        self.elevation_entry.grid(row=2, column=1, sticky=tk.EW, pady=2)
        self.elevation_entry.insert(0, "0")

        # Date / Time / Timezone widgets
        self.time_frame = tk.Frame(frm)
        self.time_frame.grid(row=3, column=1, sticky=tk.W, pady=2)

        now = datetime.now().astimezone()

        self.date_var = tk.StringVar(value=now.strftime("%Y-%m-%d"))
        self.date_entry = tk.Entry(self.time_frame, width=12, textvariable=self.date_var)
        self.date_entry.pack(side=tk.LEFT)

        tk.Button(self.time_frame, text="\u25BC", width=2, command=self._open_calendar).pack(side=tk.LEFT, padx=(1, 4))

        self.hour_var = tk.StringVar(value=f"{now.hour:02d}")
        self.minute_var = tk.StringVar(value=f"{now.minute:02d}")
        self.second_var = tk.StringVar(value=f"{now.second:02d}")

        self.hour_spin = tk.Spinbox(self.time_frame, from_=0, to=23, width=3,
                                    textvariable=self.hour_var, format="%02.0f", wrap=True)
        self.hour_spin.pack(side=tk.LEFT)
        tk.Label(self.time_frame, text=":").pack(side=tk.LEFT)
        self.minute_spin = tk.Spinbox(self.time_frame, from_=0, to=59, width=3,
                                      textvariable=self.minute_var, format="%02.0f", wrap=True)
        self.minute_spin.pack(side=tk.LEFT)
        tk.Label(self.time_frame, text=":").pack(side=tk.LEFT)
        self.second_spin = tk.Spinbox(self.time_frame, from_=0, to=59, width=3,
                                      textvariable=self.second_var, format="%02.0f", wrap=True)
        self.second_spin.pack(side=tk.LEFT)

        self.timezone_frame = tk.Frame(frm)
        self.timezone_frame.grid(row=4, column=1, sticky=tk.W, pady=2)
        self.tz_combo = ttk.Combobox(self.timezone_frame, values=_TIMEZONES)
        self.tz_combo.pack(fill=tk.BOTH, expand=True)
        self.tz_combo.set(get_localzone_name())
        # The box ends where the seconds spinbox above it does: its frame is
        # pinned to the width the time row asks for and the box fills that,
        # rather than a width in characters that would only match by chance.
        # Propagation off, so the frame keeps the size instead of shrinking
        # back to the box.
        self.update_idletasks()
        self.timezone_frame.config(width=self.time_frame.winfo_reqwidth(),
                                   height=self.tz_combo.winfo_reqheight())
        self.timezone_frame.pack_propagate(False)

        self.elevation_file = tk.Entry(frm, width=5)
        self.elevation_file.insert(0, DEFAULT_ELEVATION_FILE_LOCAL_PATH)
        self.elevation_file.grid(row=8, column=1, sticky=tk.EW, pady=2)

        self.color_file = tk.Entry(frm, width=5)
        self.color_file.insert(0, DEFAULT_COLOR_FILE_LOCAL_PATH)
        self.color_file.grid(row=9, column=1, sticky=tk.EW, pady=2)

        self.downscale = tk.Entry(frm, width=5)
        self.downscale.grid(row=7, column=1, sticky=tk.EW, pady=2)
        self.downscale.insert(0, 2)

        self.color_downscale = ttk.Combobox(frm, width=5, state="readonly",
                                            values=[str(f) for f in COLOR_DOWNSCALE_FACTORS])
        self.color_downscale.grid(row=6, column=1, sticky=tk.EW, pady=2)
        self.color_downscale.set("1")

        self.brightness = tk.Entry(frm, width=5)
        self.brightness.grid(row=10, column=1, sticky=tk.EW, pady=2)
        self.brightness.insert(0, 100)

        self.gamma_entry = tk.Entry(frm, width=5)
        self.gamma_entry.grid(row=11, column=1, sticky=tk.EW, pady=2)
        self.gamma_entry.insert(0, "2.2")

        self.time_step_minutes = tk.Entry(frm, width=5)
        self.time_step_minutes.grid(row=12, column=1, sticky=tk.EW, pady=2)
        self.time_step_minutes.insert(0, 15)

        self.init_view_orientation = ttk.Combobox(frm, width=5, state="readonly", values=VIEW_ORIENTATIONS)
        self.init_view_orientation.grid(row=5, column=1, sticky=tk.EW, pady=2)
        self.init_view_orientation.set(VIEW_ORIENTATIONS[0])

        self.init_view = tk.Entry(frm, width=5)
        self.init_view.grid(row=13, column=1, sticky=tk.EW, pady=2)

        self.parallactic_mode_var = tk.BooleanVar(value=False)
        # Themed, so the little box follows the display: Tk's own is drawn at
        # much the same size whatever the screen, which on a 4K one at 300% is
        # a tenth the height of the lettering beside it
        ttk.Checkbutton(
            frm,
            text="(keeps Moon aligned to celestial north)",
            variable=self.parallactic_mode_var,
        ).grid(row=14, column=1, columnspan=2, sticky=tk.W, pady=2)

        self.no_stars_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            frm,
            text="(saves GPU memory)",
            variable=self.no_stars_var,
        ).grid(row=15, column=1, columnspan=2, sticky=tk.W, pady=2)

        self.fullscreen_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            frm,
            text="(no title and status bar)",
            variable=self.fullscreen_var,
        ).grid(row=16, column=1, columnspan=2, sticky=tk.W, pady=2)

        self.coord_mode = tk.StringVar(value='decimal')
        ttk.Radiobutton(frm, text="Decimal", variable=self.coord_mode, value='decimal').grid(row=0, column=2, sticky=tk.W, padx=(4, 0))
        ttk.Radiobutton(frm, text="Sexagesimal", variable=self.coord_mode, value='sexagesimal').grid(row=1, column=2, sticky=tk.W, padx=(4, 0))

        tk.Button(frm, text="Now", width=12, command=self._set_time_now).grid(row=3, column=2, sticky=tk.W, pady=2, padx=(4, 0))
        tk.Button(frm, text="Default", width=12,
                  command=lambda: self.tz_combo.set(get_localzone_name())).grid(row=4, column=2, sticky=tk.W, pady=2, padx=(4, 0))
        tk.Button(frm, text="Browse", width=12, command=self.browse_elevation).grid(row=8, column=2, sticky=tk.W, pady=2, padx=(4, 0))
        tk.Button(frm, text="Browse", width=12, command=self.browse_color).grid(row=9, column=2, sticky=tk.W, pady=2, padx=(4, 0))


        self.lat_sexa_frame = tk.Frame(frm)
        ttk.Combobox(self.lat_sexa_frame, width=2, state="readonly",
                     values=["N", "S"], textvariable=self.lat_dir_var).grid(row=0, column=0, padx=(0, 4))
        self.lat_deg = tk.Entry(self.lat_sexa_frame, width=6)
        self.lat_min = tk.Entry(self.lat_sexa_frame, width=4)
        self.lat_sec = tk.Entry(self.lat_sexa_frame, width=6)
        self.lat_deg.grid(row=0, column=1)
        tk.Label(self.lat_sexa_frame, text="°").grid(row=0, column=2)
        self.lat_min.grid(row=0, column=3)
        tk.Label(self.lat_sexa_frame, text="'").grid(row=0, column=4)
        self.lat_sec.grid(row=0, column=5, sticky=tk.EW)
        tk.Label(self.lat_sexa_frame, text='"').grid(row=0, column=6)
        # The row is stretched to the width of the column, and the seconds box
        # takes the slack, so it ends where every other box does
        self.lat_sexa_frame.grid_columnconfigure(5, weight=1)

        self.lon_sexa_frame = tk.Frame(frm)
        ttk.Combobox(self.lon_sexa_frame, width=2, state="readonly",
                     values=["E", "W"], textvariable=self.lon_dir_var).grid(row=0, column=0, padx=(0, 4))
        self.lon_deg = tk.Entry(self.lon_sexa_frame, width=6)
        self.lon_min = tk.Entry(self.lon_sexa_frame, width=4)
        self.lon_sec = tk.Entry(self.lon_sexa_frame, width=6)
        self.lon_deg.grid(row=0, column=1)
        tk.Label(self.lon_sexa_frame, text="°").grid(row=0, column=2)
        self.lon_min.grid(row=0, column=3)
        tk.Label(self.lon_sexa_frame, text="'").grid(row=0, column=4)
        self.lon_sec.grid(row=0, column=5, sticky=tk.EW)
        tk.Label(self.lon_sexa_frame, text='"').grid(row=0, column=6)
        self.lon_sexa_frame.grid_columnconfigure(5, weight=1)

        # Run button and status
        self.run_btn = tk.Button(self, text=f"Run {APP_NAME}", command=self.on_run)
        self._run_font = tkfont.Font(font=self.run_btn.cget("font"))
        self._run_font.configure(weight="bold")
        self.run_btn.configure(font=self._run_font)
        self.run_btn.pack(padx=10, fill=tk.X)

        # Preset controls. The row is the width of the window now that the
        # status has one of its own, so the name and the list take the space
        # the two buttons leave.
        preset_frame = tk.Frame(self)
        preset_frame.pack(padx=10, pady=(10, 0), fill=tk.X)

        tk.Label(preset_frame, text="Preset:").pack(side=tk.LEFT)
        self.preset_name_entry = tk.Entry(preset_frame)
        self.preset_name_entry.pack(side=tk.LEFT, padx=(2, 4), fill=tk.X, expand=True)
        # The one box where Enter means something else: a name is typed here to
        # save it under, not to start a render with. Bound on the box itself, so
        # it is seen before the window's Enter, and stopped there.
        for key in ("<Return>", "<KP_Enter>"):
            self.preset_name_entry.bind(key, self._save_on_return)
        tk.Button(preset_frame, text="Save", width=6,
                  command=self._save_preset).pack(side=tk.LEFT, padx=2)
        self.preset_combobox = ttk.Combobox(preset_frame, state="readonly")
        self.preset_combobox.pack(side=tk.LEFT, padx=(10, 4), fill=tk.X, expand=True)
        self.preset_combobox.bind("<<ComboboxSelected>>", self._load_preset)
        # The wheel over the closed box would go through the presets one by one,
        # each loaded over what is in the form
        for wheel in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.preset_combobox.bind(wheel, lambda _event: "break")
        tk.Button(preset_frame, text="Reset", width=6,
                  command=self._reset_form).pack(side=tk.LEFT, padx=2)

        # Status messages, on a row of their own so a long one neither squeezes
        # the preset controls nor is cut short by them. The prefix labels the
        # row while it is empty, which is most of the time.
        status_frame = tk.Frame(self)
        status_frame.pack(padx=10, pady=(6, 10), fill=tk.X)
        tk.Label(status_frame, text="Status:").pack(side=tk.LEFT)
        self.status_label = tk.Label(status_frame, text="", fg="blue", anchor=tk.W)
        self.status_label.pack(side=tk.LEFT, padx=(4, 0), fill=tk.X, expand=True)

        self._refresh_preset_list()

        # start with decimal visible; sexagesimal frames are not gridded
        def update_coord_mode(*args):
            mode = self.coord_mode.get()
            if mode == 'sexagesimal':
                self._carry_to_sexagesimal()
                # hide decimal frames
                self.lat_decimal_frame.grid_remove()
                self.lon_decimal_frame.grid_remove()
                # show sexagesimal frames
                self.lat_sexa_frame.grid(row=0, column=1, sticky=tk.EW, pady=2)
                self.lon_sexa_frame.grid(row=1, column=1, sticky=tk.EW, pady=2)
            else:
                self._carry_to_decimal()
                # hide sexagesimal frames
                self.lat_sexa_frame.grid_remove()
                self.lon_sexa_frame.grid_remove()
                # show decimal frames
                self.lat_decimal_frame.grid(row=0, column=1, sticky=tk.EW, pady=2)
                self.lon_decimal_frame.grid(row=1, column=1, sticky=tk.EW, pady=2)

        # attach trace to update UI when radio changes
        self.coord_mode.trace_add('write', update_coord_mode)

        # Enter anywhere in the form runs, as every box here holds a short value
        # that is typed and then wanted on screen. Bound on the window rather
        # than on each box, so the spinboxes, the timezone list and the preset
        # name are all covered; the buttons answer to space, not Enter, so
        # nothing is taken from them.
        self.bind("<Return>", self._run_on_return)
        self.bind("<KP_Enter>", self._run_on_return)

        self._add_hints()

    def _run_on_return(self, event=None):
        """
        Run on Enter, unless the key belongs to something else.

        A dropped-down list takes Enter to choose the entry under the cursor -
        picking a timezone must not also start the renderer - and the Run button
        is disabled while one runs, which Enter has to respect as well.
        """
        if str(self.run_btn["state"]) == tk.DISABLED:
            return
        if self._dropdown_is_open(event.widget if event is not None else None):
            return
        self.on_run()

    def _save_on_return(self, _event=None):
        """Enter in the preset name box saves the preset instead of running."""
        self._save_preset()
        return "break"          # and does not reach the window's Enter as well

    @staticmethod
    def _dropdown_is_open(widget) -> bool:
        """Whether this widget is a combobox showing its list."""
        if not isinstance(widget, ttk.Combobox):
            return False
        try:
            popdown = widget.tk.eval(f"ttk::combobox::PopdownWindow {widget}")
            return bool(int(widget.tk.eval(f"winfo ismapped {popdown}")))
        except tk.TclError:         # no popdown built yet, so nothing is open
            return False

    # The two coordinate formats hold the same angle, so switching between them
    # carries it over rather than leaving the other pair of boxes as they were
    # last left - which was blank, on a form that had only ever been typed into
    # in one format. Only the size of the angle is carried: the hemisphere is
    # the N/S and E/W box's to say, and that box is shared by both formats.
    @staticmethod
    def _sexa_parts(value: float) -> tuple:
        """A decimal angle as whole degrees, whole minutes and seconds."""
        total_seconds = round(abs(value) * 3600.0, 3)
        degrees, rest = divmod(total_seconds, 3600.0)
        minutes, seconds = divmod(rest, 60.0)
        # Rounding can carry the seconds up to a whole minute, and with it the
        # minutes up to a whole degree
        if round(seconds, 3) >= 60.0:
            seconds, minutes = 0.0, minutes + 1
        if minutes >= 60.0:
            minutes, degrees = 0.0, degrees + 1
        return int(degrees), int(minutes), round(seconds, 3)

    @staticmethod
    def _trimmed(value: float) -> str:
        """A number without its trailing zeros, so 51.6 does not read 51.600000."""
        return f"{value:.6f}".rstrip("0").rstrip(".") or "0"

    def _coord_boxes(self) -> tuple:
        """Each coordinate as its decimal box and its three sexagesimal ones."""
        return ((self.lat_decimal, self.lat_deg, self.lat_min, self.lat_sec),
                (self.lon_decimal, self.lon_deg, self.lon_min, self.lon_sec))

    @staticmethod
    def _refill(box, text: str):
        box.delete(0, tk.END)
        box.insert(0, text)

    def _carry_to_sexagesimal(self):
        """Fill the degree, minute and second boxes from the decimal ones."""
        for decimal_box, deg_box, min_box, sec_box in self._coord_boxes():
            try:
                value = float(decimal_box.get().strip())
            except ValueError:      # nothing to carry; the boxes are left alone
                continue
            degrees, minutes, seconds = self._sexa_parts(value)
            self._refill(deg_box, str(degrees))
            self._refill(min_box, str(minutes))
            self._refill(sec_box, self._trimmed(seconds))

    def _carry_to_decimal(self):
        """Fill the decimal boxes from the degree, minute and second ones."""
        for decimal_box, deg_box, min_box, sec_box in self._coord_boxes():
            try:
                degrees = abs(int(deg_box.get().strip()))
                minutes = int(min_box.get().strip() or 0)
                seconds = float(sec_box.get().strip() or 0)
            except ValueError:      # nothing to carry; the box is left alone
                continue
            self._refill(decimal_box,
                         self._trimmed(degrees + minutes / 60.0 + seconds / 3600.0))

    def _add_hints(self):
        """
        The hint each box shows on hover, saying what the matching command line
        parameter's --help says (see main.parse_args), so the two descriptions
        of a setting stay one description.
        """
        latitude = ("Observer latitude in degrees")
        longitude = ("Observer longitude in degrees")
        # The sexagesimal boxes each hold one part of the angle, so they say
        # which part and what it may hold, rather than repeating the whole
        # coordinate three times over (see parse_sexa_fields for the ranges;
        # the hemisphere comes from the N/S and E/W box beside them)
        lat_degrees = "Whole degrees of latitude (0 - 90)"
        lon_degrees = "Whole degrees of longitude (0 - 180)"
        minutes = "Minutes of arc (0 - 59), a sixtieth of a degree each"
        seconds = "Seconds of arc (0 - 60), a sixtieth of a minute each. May have decimals."
        time_hint = ("Observation time, as a wall clock in the timezone below.")

        for widget, hint in (
            (self.lat_decimal, latitude),
            (self.lat_deg, lat_degrees), (self.lat_min, minutes), (self.lat_sec, seconds),
            (self.lon_decimal, longitude),
            (self.lon_deg, lon_degrees), (self.lon_min, minutes), (self.lon_sec, seconds),
            (self.elevation_entry,
             "Observer elevation above sea level in meters (0 - 100000)"),
            (self.date_entry, time_hint),
            (self.hour_spin, time_hint), (self.minute_spin, time_hint), (self.second_spin, time_hint),
            (self.tz_combo,
             "IANA timezone the observation time is given in, e.g. Europe/Warsaw.\n"
             "Its daylight saving and historical rules decide the UTC offset of each date."),
            (self.elevation_file,
             "Path to the Moon elevation map (LOLA LDEM TIFF).\n"
             "The default one is downloaded on first run if it is not there.\n"
             "A ready-made map (.npy) is used with Elevation downscale 1."),
            (self.color_file,
             "Path to the Moon color map.\n"
             "Alternate maps can be downloaded from https://svs.gsfc.nasa.gov/4720"),
            (self.downscale,
             "Elevation downscale factor: the higher, the less GPU memory the surface\n"
             "takes and the less detail it keeps. 1 is no downscaling.\n"
             "With the default 46080 x 92160 map that is 15.8 GB of GPU memory at 1,\n"
             "4.0 GB at 2, 1.8 GB at 3, 1.0 GB at 4 and 0.25 GB at 8.\n"
             "Keep in mind that, in addition to the elevation map, GPU memory must\n"
             "also accommodate the color map and, optionally, the star background."),
            (self.color_downscale,
             "Color map downscale factor. The map is decoded straight at this fraction\n"
             "of its size, so the memory needed to load it falls with the square of the\n"
             "factor. Raise it if a large color map fails to load. 1 is no downscaling."),
            (self.brightness,
             "Brightness of the sunlight on the Moon (0 - 500).\n"
             "Adjustable while the renderer runs."),
            (self.gamma_entry,
             "Gamma correction value (0.5 - 5.0, default 2.2).\n"
             "Adjustable while the renderer runs."),
            (self.time_step_minutes,
             "How far the Q and W keys move the observation time (1 - 1440 minutes)."),
            (self.init_view_orientation,
             "View orientation of the instrument the Moon is watched through:\n"
             f"{VIEW_ORIENTATION_NSWE} upright (naked eye, binoculars),\n"
             f"{VIEW_ORIENTATION_NSEW} mirrored (refractor or SCT with a star diagonal),\n"
             f"{VIEW_ORIENTATION_SNEW} rotated 180 degrees (Newtonian, refractor without a diagonal),\n"
             f"{VIEW_ORIENTATION_SNWE} mirrored the other way (Newtonian with a diagonal)."),
            (self.init_view,
             "Default filename of a saved image or an exported video, without the\n"
             "extension. It restores the camera, time and location of the moment it\n"
             "was saved, and then some fields (e.g. observer coordinates or time)\n"
             "are ignored."),
            (self.preset_name_entry, "Name to save the settings above under."),
            (self.preset_combobox, "A saved set of settings. Choosing one fills the form with it."),
        ):
            ToolTip(widget, hint)

    def _set_time_now(self):
        """Put the current time in the date and time boxes."""
        # In the timezone the box names, not this machine's: the fields are
        # read as wall clock in that zone when the renderer starts
        zone, _ = resolve_timezone(self.tz_combo.get().strip())
        n = datetime.now(zone) if zone is not None else datetime.now().astimezone()
        self.date_entry.delete(0, tk.END)
        self.date_entry.insert(0, n.strftime("%Y-%m-%d"))
        self.hour_var.set(f"{n.hour:02d}")
        self.minute_var.set(f"{n.minute:02d}")
        self.second_var.set(f"{n.second:02d}")

    def _get_presets_dir(self):
        """Get the presets directory path, creating it if it doesn't exist."""
        presets_dir = os.path.join(BASE_PATH, "presets")
        if not os.path.exists(presets_dir):
            os.makedirs(presets_dir)
        return presets_dir

    def _get_preset_list(self):
        """Get list of available preset names (without .json extension)."""
        presets_dir = self._get_presets_dir()
        presets = []
        for f in os.listdir(presets_dir):
            if f.endswith(".json"):
                presets.append(f[:-5])  # Remove .json extension
        return sorted(presets)

    def _refresh_preset_list(self):
        """Refresh the preset combobox with available presets."""
        presets = self._get_preset_list()
        self.preset_combobox["values"] = presets

    def _save_preset(self):
        """Save current settings to a preset file."""
        preset_name = self.preset_name_entry.get().strip()
        if not preset_name:
            messagebox.showerror("Error", "Please enter a preset name.")
            return

        # Collect current settings
        settings = {
            "coord_mode": self.coord_mode.get(),
            "lat_dir": self.lat_dir_var.get(),
            "lon_dir": self.lon_dir_var.get(),
            "lat_decimal": self.lat_decimal.get(),
            "lon_decimal": self.lon_decimal.get(),
            "elevation": self.elevation_entry.get(),
            "lat_deg": self.lat_deg.get(),
            "lat_min": self.lat_min.get(),
            "lat_sec": self.lat_sec.get(),
            "lon_deg": self.lon_deg.get(),
            "lon_min": self.lon_min.get(),
            "lon_sec": self.lon_sec.get(),
            "time": self._get_time_iso(),
            "timezone": self.tz_combo.get(),
            "elevation_file": self.elevation_file.get(),
            "color_file": self.color_file.get(),
            "downscale": self.downscale.get(),
            "color_downscale": self.color_downscale.get(),
            "brightness": self.brightness.get(),
            "gamma": self.gamma_entry.get(),
            "time_step_minutes": self.time_step_minutes.get(),
            "init_view_orientation": self.init_view_orientation.get(),
            "parallactic_mode": bool(self.parallactic_mode_var.get()),
            "no_stars": bool(self.no_stars_var.get()),
            "fullscreen": bool(self.fullscreen_var.get()),
            "init_view": self.init_view.get(),
        }

        # Save to file
        presets_dir = self._get_presets_dir()
        filepath = os.path.join(presets_dir, f"{preset_name}.json")
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(settings, f, indent=2)
            self._refresh_preset_list()
            # Select the newly saved preset in the combobox
            presets = self._get_preset_list()
            if preset_name in presets:
                self.preset_combobox.current(presets.index(preset_name))
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save preset: {e}")

    def _remember_preset(self, preset_name: str):
        """Keep the name of the preset just loaded, to be loaded at the next start."""
        try:
            with open(LAST_PRESET_FILE_PATH, "w", encoding="utf-8") as f:
                json.dump({"preset": preset_name}, f)
        except OSError as e:
            print(f"Last preset not saved to {LAST_PRESET_FILE_PATH} ({e})")

    def _load_last_preset(self):
        """Load the preset chosen last, if there was one and it still exists."""
        try:
            with open(LAST_PRESET_FILE_PATH, "r", encoding="utf-8") as f:
                preset_name = json.load(f)["preset"]
        except FileNotFoundError:
            return
        except (OSError, ValueError, KeyError, TypeError) as e:
            print(f"Last preset not read from {LAST_PRESET_FILE_PATH} ({e!r})")
            return
        if preset_name in self._get_preset_list():
            self.preset_combobox.set(preset_name)
            self._load_preset()

    def _load_preset(self, _event=None):
        """Load settings from the preset chosen in the list."""
        preset_name = self.preset_combobox.get()

        presets_dir = self._get_presets_dir()
        filepath = os.path.join(presets_dir, f"{preset_name}.json")
        if not os.path.exists(filepath):
            messagebox.showerror("Error", f"Preset file not found: {preset_name}")
            return

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                settings = json.load(f)
            self._fill_form(settings)

            # Update preset name entry with loaded preset name
            self.preset_name_entry.delete(0, tk.END)
            self.preset_name_entry.insert(0, preset_name)
            self._remember_preset(preset_name)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load preset: {e}")

    def _reset_form(self):
        """
        Put the whole form back to how the launcher opens with no preset: the
        defaults, the current time and no preset chosen, at the next start either.
        """
        self._fill_form({})
        self.tz_combo.set(get_localzone_name())
        self._set_time_now()
        self.preset_name_entry.delete(0, tk.END)
        self.preset_combobox.set("")
        try:
            os.remove(LAST_PRESET_FILE_PATH)
        except FileNotFoundError:
            pass
        except OSError as e:
            print(f"{LAST_PRESET_FILE_PATH} not removed ({e})")

    def _fill_form(self, settings: dict):
        """Fill the form from a preset's settings, what they lack going to its default."""
        self.coord_mode.set(settings.get("coord_mode", "decimal"))

        # The hemisphere is the N/S and E/W box's to say, and it was saved
        # with the rest: the boxes are filled with what is in the preset and
        # nothing is read back out of the sign of a coordinate
        self.lat_dir_var.set(settings.get("lat_dir", "N"))
        self.lat_decimal.delete(0, tk.END)
        self.lat_decimal.insert(0, settings.get("lat_decimal", ""))

        self.lon_dir_var.set(settings.get("lon_dir", "E"))
        self.lon_decimal.delete(0, tk.END)
        self.lon_decimal.insert(0, settings.get("lon_decimal", ""))

        self.elevation_entry.delete(0, tk.END)
        self.elevation_entry.insert(0, settings.get("elevation", settings.get("altitude", "0")))

        self.lat_deg.delete(0, tk.END)
        self.lat_deg.insert(0, settings.get("lat_deg", ""))

        self.lat_min.delete(0, tk.END)
        self.lat_min.insert(0, settings.get("lat_min", ""))

        self.lat_sec.delete(0, tk.END)
        self.lat_sec.insert(0, settings.get("lat_sec", ""))

        self.lon_deg.delete(0, tk.END)
        self.lon_deg.insert(0, settings.get("lon_deg", ""))

        self.lon_min.delete(0, tk.END)
        self.lon_min.insert(0, settings.get("lon_min", ""))

        self.lon_sec.delete(0, tk.END)
        self.lon_sec.insert(0, settings.get("lon_sec", ""))

        self._set_time_from_iso(settings.get("time", ""))
        # Presets written before timezones have none; those keep whatever
        # zone the box is on, their saved offset having named the instant
        saved_timezone = settings.get("timezone", "")
        if saved_timezone:
            self.tz_combo.set(saved_timezone)

        self.elevation_file.delete(0, tk.END)
        self.elevation_file.insert(0, settings.get(
            "elevation_file", DEFAULT_ELEVATION_FILE_LOCAL_PATH))

        self.color_file.delete(0, tk.END)
        self.color_file.insert(0, settings.get("color_file", DEFAULT_COLOR_FILE_LOCAL_PATH))

        self.downscale.delete(0, tk.END)
        self.downscale.insert(0, settings.get("downscale", "2"))

        saved_color_downscale = str(settings.get("color_downscale", "1"))
        self.color_downscale.set(saved_color_downscale
                                 if saved_color_downscale in self.color_downscale["values"] else "1")

        self.brightness.delete(0, tk.END)
        self.brightness.insert(0, settings.get("brightness", "100"))

        self.gamma_entry.delete(0, tk.END)
        self.gamma_entry.insert(0, settings.get("gamma", "2.2"))

        self.time_step_minutes.delete(0, tk.END)
        self.time_step_minutes.insert(0, settings.get("time_step_minutes", "15"))

        self.init_view_orientation.set(settings.get("init_view_orientation", VIEW_ORIENTATIONS[0]))

        self.parallactic_mode_var.set(bool(settings.get("parallactic_mode", False)))

        self.no_stars_var.set(bool(settings.get("no_stars", False)))

        self.fullscreen_var.set(bool(settings.get("fullscreen", False)))

        self.init_view.delete(0, tk.END)
        self.init_view.insert(0, settings.get("init_view", ""))

    def _get_time_iso(self):
        """
        The date and time widgets as a plain wall clock, without an offset: the
        timezone box says which rules read it (see main.get_date_time_local).
        """
        date_str = self.date_entry.get().strip()
        hour = int(self.hour_var.get().strip() or 0)
        minute = int(self.minute_var.get().strip() or 0)
        second = int(self.second_var.get().strip() or 0)
        return f"{date_str}T{hour:02d}:{minute:02d}:{second:02d}"

    def _set_time_from_iso(self, iso_str):
        """Populate date/time/tz widgets from an ISO 8601 datetime string."""
        if not iso_str:
            return
        try:
            dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
            self.date_entry.delete(0, tk.END)
            self.date_entry.insert(0, dt.strftime("%Y-%m-%d"))
            self.hour_var.set(f"{dt.hour:02d}")
            self.minute_var.set(f"{dt.minute:02d}")
            self.second_var.set(f"{dt.second:02d}")
            # Presets written before timezones carry an offset; it is only a
            # way of naming the instant, and the zone box keeps its own value
        except (ValueError, AttributeError):
            pass

    def _open_calendar(self):
        """Open a calendar popup and set the date entry to the selected date."""
        try:
            parts = self.date_entry.get().strip().split("-")
            year, month, day = int(parts[0]), int(parts[1]), int(parts[2])
        except (ValueError, IndexError):
            year, month, day = None, None, None
        popup = CalendarPopup(self, year, month, day)
        if popup.result:
            self.date_entry.delete(0, tk.END)
            self.date_entry.insert(0, popup.result)

    def browse_elevation(self):
        path = filedialog.askopenfilename(initialdir=DATA_DIRECTORY_PATH, title="Select elevation file")
        if path:
            self.elevation_file.delete(0, tk.END)
            self.elevation_file.insert(0, path)

    def browse_color(self):
        path = filedialog.askopenfilename(initialdir=DATA_DIRECTORY_PATH, title="Select color file")
        if path:
            self.color_file.delete(0, tk.END)
            self.color_file.insert(0, path)

    def on_run(self):

        init_view_str = self.init_view.get().strip()

        init_camera = None
        if init_view_str:
            timezone, error = resolve_timezone(self.tz_combo.get().strip())
            if error is not None:
                messagebox.showerror(
                    "Error", f"Unknown timezone: {error}\n\n"
                             "Pick an IANA name from the list, e.g. Europe/Warsaw.")
                return
            init_view = InitView.decode(init_view_str, timezone)
            if init_view is None:
                messagebox.showerror("Error", "Could not parse init-view string.")
                return
            dt_local = init_view.dt_local
            lat = init_view.lat
            lon = init_view.lon
            if not (-180.0 <= lon <= 180.0):
                messagebox.showerror("Error", "Invalid longitude. Must be between -180 and 180 degrees.")
                return
            if not (-90.0 <= lat <= 90.0):
                messagebox.showerror("Error", "Invalid latitude. Must be between -90 and 90 degrees.")
                return
            init_view_orientation = init_view.view_orientation
            # A restored screenshot carries its own parallactic-mode flag;
            # reflect it in the checkbox so the renderer starts in the same mode.
            self.parallactic_mode_var.set(bool(init_view.parallactic_mode))
            init_camera = init_view.camera
        else:
            timezone, error = resolve_timezone(self.tz_combo.get().strip())
            if error is not None:
                messagebox.showerror(
                    "Error", f"Unknown timezone: {error}\n\n"
                             "Pick an IANA name from the list, e.g. Europe/Warsaw.")
                return
            dt_local, error = get_date_time_local(self._get_time_iso(), timezone)
            if error is not None:
                messagebox.showerror("Error", f"Incorrect time: {error}")
                return
            init_view_orientation = self.init_view_orientation.get()
            # Read latitude/longitude according to selected coordinate format
            def parse_sexa_fields(deg_w, min_w, sec_w, name, deg_min, deg_max):
                try:
                    deg_s = deg_w.get().strip()
                    if deg_s == "":
                        raise ValueError(f"{name} degrees missing")
                    deg = int(deg_s)
                    minutes = int(min_w.get().strip() or 0)
                    seconds = float(sec_w.get().strip() or 0)
                except ValueError as e:
                    messagebox.showerror("Error", f"Invalid {name} sexagesimal value: {e}")
                    return None
                
                # Validate degrees range
                if deg < deg_min or deg > deg_max:
                    messagebox.showerror("Error", f"Invalid {name} degrees. Must be between {deg_min} and {deg_max}.")
                    return None
                
                # Validate minutes range (0-59)
                if minutes < 0 or minutes > 59:
                    messagebox.showerror("Error", f"Invalid {name} minutes. Must be between 0 and 59.")
                    return None
                
                # Validate seconds range (0-60)
                if seconds < 0 or seconds > 60:
                    messagebox.showerror("Error", f"Invalid {name} seconds. Must be between 0 and 60.")
                    return None
                
                return round(deg + minutes / 60.0 + seconds / 3600.0, 4)

            if self.coord_mode.get() == 'decimal':
                lat_str = self.lat_decimal.get().strip()
                lon_str = self.lon_decimal.get().strip()
                if not lat_str or not lon_str:
                    messagebox.showerror("Error", "Latitude and longitude are mandatory unless init-view is provided.")
                    return
                try:
                    lat = float(lat_str)
                    lon = float(lon_str)
                except ValueError:
                    messagebox.showerror("Error", "Latitude and longitude must be numbers.")
                    return
            else:
                lat = parse_sexa_fields(self.lat_deg, self.lat_min, self.lat_sec, "latitude", 0, 90)
                if lat is None:
                    return
                lon = parse_sexa_fields(self.lon_deg, self.lon_min, self.lon_sec, "longitude", 0, 180)
                if lon is None:
                    return

            if not (0.0 <= lon <= 180.0):
                messagebox.showerror("Error", "Invalid longitude. Must be between 0 and 180 degrees.")
                return
            if not (0.0 <= lat <= 90.0):
                messagebox.showerror("Error", "Invalid latitude. Must be between 0 and 90 degrees.")
                return
        
            if self.lat_dir_var.get() == "S":
                lat = -lat
            if self.lon_dir_var.get() == "W":
                lon = -lon

        problem = date_problem(dt_local)
        if problem is not None:
            messagebox.showerror("Error", problem)
            return

        try:
            elevation = int(self.elevation_entry.get().strip() or 0)
        except ValueError:
            messagebox.showerror("Error", "Elevation must be an integer (meters).")
            return
        if not (0 <= elevation <= 100000):
            messagebox.showerror("Error", "Invalid elevation. Must be between 0 and 100000 meters.")
            return

        try:
            downscale = int(self.downscale.get().strip())
        except ValueError:
            messagebox.showerror("Error", "Downscale must be a positive integer.")
            return
        if downscale < 1:
            messagebox.showerror("Error", "Downscale must be a positive integer.")
            return
        problem = elevation_problem(self.elevation_file.get().strip(), downscale)
        if problem is not None:
            messagebox.showerror("Error", problem)
            return

        color_downscale = int(self.color_downscale.get())

        try:
            brightness = int(self.brightness.get().strip())
        except ValueError:
            messagebox.showerror("Error", "Brightness must be an integer.")
            return
        if not (0 <= brightness <= 500):
            messagebox.showerror("Error", "Invalid brightness. Must be between 0 and 500.")
            return

        try:
            gamma = float(self.gamma_entry.get().strip())
        except ValueError:
            messagebox.showerror("Error", "Gamma must be a number.")
            return
        if not (0.5 <= gamma <= 5.0):
            messagebox.showerror("Error", "Invalid gamma. Must be between 0.5 and 5.0.")
            return

        try:
            time_step_minutes = int(self.time_step_minutes.get().strip())
        except ValueError:
            messagebox.showerror("Error", "Time step must be a positive integer.")
            return
        if not (1 <= time_step_minutes <= 1440):
            messagebox.showerror("Error", "Invalid time step. Must be between 1 and 1440 minutes.")
            return

        if not check_plotoptix_version():
            messagebox.showerror(
                "Error",
                "Installed PlotOptiX version is too old. MoonRTX requires 0.19.3 or newer.\n"
                "Update with: pip install --upgrade -r requirements.txt")
            return

        if not check_gpu_architecture():
            messagebox.showerror("Error", "No compatible RTX GPU found.")
            return

        # The maps are checked on a thread of their own. A missing default one is
        # downloaded here - the elevation map alone is 7.9 GB - and done on this
        # thread the window would stop repainting for as long as that took:
        # "Not responding", the status stuck on its first words, no way to tell
        # a download from a hang. The worker writes how far it has got into
        # `job`, and poll, on this thread, reads it into the status line, so
        # nothing on the worker touches Tk.
        elevation_file = self.elevation_file.get().strip()
        color_file = self.color_file.get().strip()
        no_stars = bool(self.no_stars_var.get())
        parallactic_mode = bool(self.parallactic_mode_var.get())
        fullscreen = bool(self.fullscreen_var.get())
        if not no_stars:
            # The star map's cache is keyed by the screen's width, read through a
            # hidden Tk window the first time it is asked for and kept after. It
            # is asked for here, on the thread Tk belongs to, so the worker is
            # only ever handed the kept answer
            starmap_target_width()

        # Held from here until the renderer ends, or something fails on the way
        self.run_btn.config(state=tk.DISABLED)
        job = {"status": "Checking elevation file...", "result": None}

        def downloading(what: str):
            def report(done: int, total: int):
                if total > 0:
                    job["status"] = (f"Downloading {what}: {done * 100 // total}%  "
                                     f"({done / 1024**2:,.0f} of {total / 1024**2:,.0f} MB)")
                else:
                    job["status"] = f"Downloading {what}: {done / 1024**2:,.0f} MB"
            return report

        def check_maps():
            try:
                if not check_elevation_file(elevation_file, downscale,
                                            on_progress=downloading("the elevation map")):
                    job["result"] = ("error", "Elevation file is not present or downloading "
                                              "default file failed. A download that broke off "
                                              "continues from where it stopped when you run again.")
                    return
                # Fetched through PlotOptiX's own helper when missing, which says
                # nothing of how far it has got; at 71 MB it is the shortest wait
                job["status"] = "Checking color file..."
                if not check_color_file(color_file, color_downscale):
                    job["result"] = ("error", "Color file is not present or downloading "
                                              "default file failed.")
                    return
                starmap_file = None
                if not no_stars:
                    job["status"] = "Checking starmap file..."
                    starmap_file = get_starmap_file(on_progress=downloading("the star map"))
                job["result"] = ("ok", starmap_file)
            except Exception as e:
                # Never leave the window waiting on a thread that has died
                job["result"] = ("error", f"Checking the maps failed: {e}")

        def poll():
            self._set_status(job["status"])
            if job["result"] is None:
                self.after(200, poll)
                return
            outcome, value = job["result"]
            if outcome == "error":
                self._set_status("")
                self.run_btn.config(state=tk.NORMAL)
                messagebox.showerror("Error", value)
            else:
                start_renderer(value)

        def start_renderer(starmap_file):
            self._start_renderer_process(dt_local, lat, lon, elevation, elevation_file, color_file,
                                         starmap_file, downscale, brightness, init_camera,
                                         time_step_minutes, init_view_orientation, gamma,
                                         parallactic_mode, color_downscale, fullscreen)

        threading.Thread(target=check_maps, daemon=True).start()
        poll()

    def _start_renderer_process(self, dt_local, lat, lon, elevation, elevation_file, color_file,
                                starmap_file, downscale, brightness, init_camera,
                                time_step_minutes, init_view_orientation, gamma,
                                parallactic_mode, color_downscale, fullscreen):
        """Start the renderer in a process of its own, and watch for its end."""
        self._set_status("Starting renderer...")
        self.update_idletasks()

        p = Process(
            target=run_renderer_process,
            args=(
                dt_local,
                Observer(lat, lon, elevation),
                elevation_file,
                color_file,
                starmap_file,
                MOON_FEATURES_FILE_LOCAL_PATH,
                downscale,
                brightness,
                init_camera,
                time_step_minutes,
                init_view_orientation,
                gamma,
                parallactic_mode,
                color_downscale,
                fullscreen)
        )
        p.start()
        
        # Start a thread to monitor when the renderer process ends
        def monitor_process(process):
            process.join()  # Wait for process to finish
            print(f"Renderer process ended with exit code: {process.exitcode}")
            # Re-enable the Run button and clear status (must use after() for thread-safe UI update)
            def on_process_end():
                self.run_btn.config(state=tk.NORMAL)
                self._set_status("")
                # A launcher user may have no console in view, so every way the
                # renderer can fail has to be visible here. Closing its window
                # exits 0; anything else is a failure worth a message, and the
                # one we can name is a map that did not fit.
                if process.exitcode == MAP_TOO_LARGE_EXIT_CODE:
                    messagebox.showerror(
                        "Error",
                        "The Moon maps did not fit in memory.\n\n"
                        "Raise Elevation downscale, or raise Color downscale, and run again.\n"
                        "The console output says which map it was.")
                elif process.exitcode:
                    messagebox.showerror(
                        "Error",
                        f"The renderer stopped with an error (exit code {process.exitcode}).\n\n"
                        "Details are in the console output.")
            self.after(0, on_process_end)
        
        monitor_thread = threading.Thread(target=monitor_process, args=(p,), daemon=True)
        monitor_thread.start()
        
        self._set_status("Renderer running...")

    def _set_status(self, text):
        """Update the status label with the given text."""
        self.status_label.config(text=text)

def main():
    make_dpi_aware()
    app = MainWindow()
    app.mainloop()


if __name__ == "__main__":
    main()