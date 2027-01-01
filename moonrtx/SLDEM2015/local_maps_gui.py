"""
A window for making local elevation maps: pick a place on a map of the Moon,
and its surroundings are made into a map MoonRTX shows in the detail of the
Kaguya survey. It stands apart from MoonRTX and its launcher. The same from the
command line is local_maps.py; the work itself is done in builder.py.

The worker processes import this module again, so the parts that bring
PlotOptiX with them are imported where they are used.
"""

import math
import os
import queue
import threading
import tkinter as tk
import urllib.error
from tkinter import font as tkfont, messagebox, ttk

import numpy as np
from PIL import Image, ImageColor, ImageTk

from moonrtx.SLDEM2015 import builder
from moonrtx.SLDEM2015.sampling import KAGUYA_FADE_DEG, KAGUYA_REACH_DEG
from moonrtx.SLDEM2015.view import KM_PER_RADIAN, LAT_LIMIT, MoonView

# What the Moon is drawn from, kept in the data folder and downloaded when it is
# not there. The address is the one on NASA's CGI Moon Kit page; the older one at
# svs.gsfc.nasa.gov now answers with a small JPEG picture of the map
COLOR_FILE = "lroc_color_poles.tif"
COLOR_FILE_URL = ("https://assets.science.nasa.gov/content/dam/science/cds/svs/"
                  "a000000/a004700/a004720/lroc_color_poles.tif")
COLOR_FILE_BYTES = 518_090_428
TIFF_STARTS = (b"II*\0", b"MM\0*", b"II+\0", b"MM\0+")

MARK_COLOR = "#ffd27f"          # as MoonRTX's own measuring line
MADE_COLOR = "#8ed0f3"          # the maps made before
NAME_GROUND_SHARE = 0.45        # how much of the ground shows through behind their names
NAME_COLOR = "#ffffff"
GRID_COLOR = "#ffffff"
GRID_APART = "55p"              # the least between two of the grid's lines
# Said under the plan, while the circles are on the map
CIRCLES_TEXT = ("\n\nSolid circle: the finest detail, heights 83 m apart or closer.\n"
                "Dashed circle: SLDEM2015 heights end here, LOLA's follow.\n"
                "Both are centered on the map's pole, not on the place.")
USE_TEXT = "In MoonRTX, choose it as the elevation file and set Elevation downscale to 1:"
DOT_RADIUS = "3p"               # of the dot a finished map is marked with
DOT_REACH = "6p"                # how near to it the pointer has to be
MOVED_PIXELS = 4                # a press that moves no farther than this is a click
SETTLE_MS = 200                 # after the last move, the view is drawn in full
# The features named on the map; the rest are named under it, by the pointer
NAMED = ("Mare ", "Oceanus ")
ZOOM_STEP = 1.25


def download_color_map(path: str, tell):
    """
    Download the color map the Moon is drawn from, continuing one broken off
    before. tell(text, share_done) is told how it goes.
    """
    from moonrtx.data_loader import free_space
    from moonrtx.main import _download_whole, _fetch_resuming
    if free_space(path) < COLOR_FILE_BYTES * 1.02:
        raise OSError(f"{COLOR_FILE_BYTES / 1024 ** 2:,.0f} MB of disk space is needed")
    size = -1

    def report(done: int, total: int):
        nonlocal size
        size = total
        whole = total if total > 0 else COLOR_FILE_BYTES
        tell(f"Downloading the color map: {done / 1024 ** 2:,.0f} of {whole / 1024 ** 2:,.0f} MB",
             min(done / whole, 1.0))

    def fetch(part: str):
        try:
            _fetch_resuming(COLOR_FILE_URL, part, report)
        except urllib.error.HTTPError:
            raise                           # says what the server answered
        except urllib.error.URLError as e:
            raise OSError("the server cannot be reached") from e
        with open(part, "rb") as f:
            is_tiff = f.read(4) in TIFF_STARTS
        # Anything else under the map's name would be taken for it ever after,
        # and by MoonRTX too
        if not is_tiff or (size > 0 and os.path.getsize(part) != size):
            os.remove(part)
            raise OSError("the server sent something other than the map")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    _download_whole(path, fetch, keep_part=True)


def degrees_text(value: float, positive: str, negative: str) -> str:
    """A grid line's degrees, such as 30° N. The equator and the two middle meridians have no side."""
    side = "" if value in (0, -180) else " " + (positive if value > 0 else negative)
    return f"{abs(value):g}°{side}"


class LocalMapWindow(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("SLDEM2015 local maps for MoonRTX")
        self.heights = None
        self.features = []
        self.seas = []
        self.place = None               # (latitude, longitude) chosen
        self.plan = None
        self.maps = []                  # those made before (builder.FinishedMap)
        self.selected = None            # the one of them clicked, instead of a plan
        self.name_typed = False         # whether the name is the user's own
        self.asked = 0                  # counts plans asked for, to drop overtaken ones
        self.busy = False               # a map is being made
        self.closing = False
        self.cancelled = threading.Event()
        self.answers = queue.Queue()    # work for this thread, from the others
        self.progress = None            # the latest word of it
        self.color_progress = None      # and of the color map's loading
        self.press = None
        self.settle_id = None
        self.draw_id = None

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(50, self._poll)
        self.after(100, self._prepare)

    # ---- the window ----

    def _build_ui(self):
        unit = self.winfo_fpixels("1p")         # the text is sized in points, and so is this
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(self, width=int(720 * unit), height=int(520 * unit),
                                background="#191919", highlightthickness=0, cursor="crosshair")
        self.canvas.grid(row=0, column=0, sticky=tk.NSEW)
        self.view = MoonView(int(720 * unit), int(520 * unit))
        font = tkfont.nametofont("TkDefaultFont")      # what the canvas writes in
        # The strips at the left and at the bottom the grid's degrees are written on
        self.margins = (font.measure("00.0° N") + int(6 * unit), font.metrics("linespace") + int(3 * unit))
        self.image_item = self.canvas.create_image(0, 0, anchor=tk.NW)
        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Leave>", lambda e: self.under.config(text=""))
        self.canvas.bind("<MouseWheel>", lambda e: self._on_wheel(e, e.delta > 0))
        self.canvas.bind("<Button-4>", lambda e: self._on_wheel(e, True))       # Linux
        self.canvas.bind("<Button-5>", lambda e: self._on_wheel(e, False))

        bottom = tk.Frame(self)
        bottom.grid(row=1, column=0, sticky=tk.EW, padx=6, pady=2)
        # The color map's loading is told here, apart from the work on a map,
        # which can go on at the same time
        self.color_bar = ttk.Progressbar(bottom, maximum=1.0, length=int(110 * unit))
        self.color_status = tk.Label(bottom)
        self.color_status.pack(side=tk.RIGHT)
        self.under = tk.Label(bottom, anchor=tk.W)
        self.under.pack(side=tk.LEFT, fill=tk.X, expand=True)

        side = tk.Frame(self)
        side.grid(row=0, column=1, rowspan=2, sticky=tk.NS, padx=10, pady=10)
        side.columnconfigure(1, weight=1)
        wrap = int(250 * unit)
        # Holds the panel's width whatever is written in it
        tk.Frame(side, width=wrap).grid(row=13, column=0, columnspan=2)

        tk.Label(side, justify=tk.LEFT, wraplength=wrap,
                 text="Click a place on the map, find it by name, or type its coordinates. "
                      "Drag moves the map, the wheel zooms. Blue dots are the maps you have, "
                      "blue ground is what they show in the finest detail."
                 ).grid(row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, 8))

        def row(number, text, widget):
            tk.Label(side, text=text).grid(row=number, column=0, sticky=tk.E, pady=2, padx=(0, 4))
            widget.grid(row=number, column=1, sticky=tk.EW, pady=2)
            return widget

        self.find = row(1, "Find:", ttk.Combobox(side, postcommand=self._list_names, height=15))
        self.find.bind("<Return>", self._on_find)
        self.find.bind("<<ComboboxSelected>>", self._on_find)
        self.lat = row(2, "Latitude:", tk.Entry(side))
        self.lon = row(3, "Longitude:", tk.Entry(side))
        for entry in (self.lat, self.lon):
            entry.bind("<Return>", self._on_coordinates)
            entry.bind("<FocusOut>", self._on_coordinates)
        self.name = row(4, "Map name:", tk.Entry(side))
        self.name.bind("<KeyRelease>", self._on_name)
        self.name.bind("<FocusOut>", self._on_name_left)
        self.size = row(5, "Map size:", ttk.Combobox(
            side, state="readonly", values=[f"{size} GB" for size in builder.MAP_SIZES_GIB]))
        self.size.set("6 GB")
        self.size.bind("<<ComboboxSelected>>", lambda e: self._replan())
        self.size_note = tk.Label(side, justify=tk.LEFT, wraplength=wrap)
        self.size_note.grid(row=6, column=0, columnspan=2, sticky=tk.W)

        self.details = tk.Label(side, justify=tk.LEFT, anchor=tk.NW, wraplength=wrap, height=13)
        self.details.grid(row=7, column=0, columnspan=2, sticky=tk.EW, pady=(10, 6))

        buttons = tk.Frame(side)
        buttons.grid(row=8, column=0, columnspan=2, sticky=tk.W)
        self.create_btn = tk.Button(buttons, text="Create map", width=14, state=tk.DISABLED,
                                    command=self.on_create)
        self.create_btn.pack(side=tk.LEFT)
        self.cancel_btn = tk.Button(buttons, text="Cancel", width=10, state=tk.DISABLED,
                                    command=self.on_cancel)
        self.cancel_btn.pack(side=tk.LEFT, padx=(6, 0))

        self.bar = ttk.Progressbar(side, maximum=1.0)
        self.bar.grid(row=9, column=0, columnspan=2, sticky=tk.EW, pady=(8, 2))
        self.status = tk.Label(side, justify=tk.LEFT, anchor=tk.NW, wraplength=wrap, height=5)
        self.status.grid(row=10, column=0, columnspan=2, sticky=tk.EW)

        self.result = tk.Entry(side, state="readonly")
        self.result.grid(row=11, column=0, columnspan=2, sticky=tk.EW, pady=(4, 2))
        self.copy_btn = tk.Button(side, text="Copy path", width=10, state=tk.DISABLED,
                                  command=self._copy_path)
        self.copy_btn.grid(row=12, column=0, columnspan=2, sticky=tk.W)

    # ---- work on other threads ----

    def _in_background(self, work, done):
        """Run work() on a thread of its own, then done(result, error) on this one."""
        def run():
            try:
                result, error = work(), None
            except BaseException as e:      # a thread that dies says nothing by itself
                result, error = None, e
            self.answers.put(lambda: done(result, error))
        threading.Thread(target=run, daemon=True).start()

    def _tell(self, text: str, share: float):
        """How the work is going. Called from any thread; _poll shows it."""
        self.progress = (text, share)

    def _tell_color(self, text: str, share: float):
        """The same of the color map's loading."""
        self.color_progress = (text, share)

    def _poll(self):
        if self.color_progress is not None:
            text, share = self.color_progress
            self.color_progress = None
            self.color_status.config(text=text)
            self.color_bar["value"] = share
            if not self.color_bar.winfo_manager():
                self.color_bar.pack(side=tk.RIGHT, padx=(6, 0), before=self.color_status)
        if self.progress is not None:
            text, share = self.progress
            self.progress = None
            self.status.config(text=text)
            self.bar["value"] = share
        while True:
            try:
                answer = self.answers.get_nowait()
            except queue.Empty:
                break
            answer()
            if self.closing and not self.busy:
                return                      # the window is gone
        self.after(100, self._poll)

    # ---- getting ready ----

    def _prepare(self):
        """Load what the map is drawn with and planned from, downloading what is missing."""
        if builder.heights_missing() and not messagebox.askyesno(
                "LOLA map needed",
                "The LOLA elevation map of the whole Moon is needed and is not on this computer.\n\n"
                "It is the one MoonRTX uses, 7.9 GB. Download it now?", parent=self):
            self.status.config(text="A local map cannot be made without the LOLA elevation map.")
            return
        self.status.config(text="Loading the Moon...")

        def downloading(done: int, total: int):
            if total > 0:
                self._tell(f"Downloading the LOLA map: {done / 1024 ** 2:,.0f} of "
                           f"{total / 1024 ** 2:,.0f} MB", done / total)

        def color():
            import cv2
            from moonrtx.main import DATA_DIRECTORY_PATH
            from moonrtx.data_loader import _cv2_imread
            path = os.path.join(DATA_DIRECTORY_PATH, COLOR_FILE)
            if not os.path.isfile(path):
                try:
                    download_color_map(path, self._tell_color)
                except Exception as e:
                    raise OSError(f"Color map not downloaded: {e}. The next start tries again.") from e
            self._tell_color("Loading the color map...", 1.0)
            image = _cv2_imread(path, cv2.IMREAD_REDUCED_COLOR_2)
            if image is None:
                raise OSError(f"The color map {COLOR_FILE} is damaged. Delete it to have it downloaded again.")
            self.view.set_color(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        def work():
            from moonrtx.data_loader import load_moon_features
            from moonrtx.main import MOON_FEATURES_FILE_LOCAL_PATH
            features = load_moon_features(MOON_FEATURES_FILE_LOCAL_PATH)
            memory = builder.gpu_memory_mb()
            heights = builder.load_heights(downloading)
            self.view.set_heights(heights)
            return features, memory, heights

        self._in_background(color, self._colored)
        self._in_background(work, self._prepared)

    def _colored(self, _result, error):
        self.color_progress = None
        self.color_bar.pack_forget()
        self.color_status.config(text="" if error is None else str(error))
        self._redraw()

    def _prepared(self, result, error):
        self.bar["value"] = 0
        if error is not None:
            self.status.config(text=str(error))
            messagebox.showerror("Error", str(error), parent=self)
            return
        self.features, memory, self.heights = result
        self.seas = sorted((f for f in self.features if f.name.startswith(NAMED)),
                           key=lambda f: -f.diameter_km)
        size = builder.suggested_size_gib(memory)
        self.size.set(f"{size} GB")
        self.size_note.config(
            text=f"{size} GB suits this computer's {memory / 1024:.0f} GB graphics card at Full HD."
            if memory else "The graphics card's memory is unknown. 6 GB suits a card with 8 GB.")
        self.status.config(text="")
        self._list_maps()
        self._redraw()
        self._on_coordinates()              # typed while loading

    def _list_maps(self):
        """Look again at which maps there are. One deleted meanwhile is selected no more."""
        self.maps = builder.finished_maps(self.heights.radius_m)
        if self.selected is not None and self.selected not in self.maps:
            self._deselect()
            self.details.config(text="")

    # ---- the map on the screen ----

    def _redraw(self, moving: bool = False):
        """
        Draw the view as soon as the window is free. While it is being moved it
        is drawn from the thinned heights, which is quicker, and in full once it
        has stayed put.
        """
        if self.draw_id is None:
            self.draw_id = self.after_idle(self._draw, moving)
        if moving:
            if self.settle_id is not None:
                self.after_cancel(self.settle_id)
            self.settle_id = self.after(SETTLE_MS, self._settled)

    def _settled(self):
        self.settle_id = None
        self._redraw()

    def _draw(self, moving: bool):
        self.draw_id = None
        grid = self.view.grid(self.winfo_fpixels(GRID_APART))
        covered = [(made.pole_lat, made.pole_lon, math.degrees(made.fine_radius_km / KM_PER_RADIAN))
                   for made in self.maps]
        picture = self.view.render(moving, grid, max(1, round(self.winfo_fpixels("0.75p"))),
                                   self.margins, covered, ImageColor.getrgb(MADE_COLOR))
        self.canvas.delete("over")
        taken = []                          # boxes written in, which nothing else may cover
        for left, top, right, bottom in self._draw_maps(taken):
            # Darkened, the ground of a crater's rays being nearly as bright as the name on it
            behind = picture[max(0, top):bottom, max(0, left):right]
            behind[:] = behind * NAME_GROUND_SHARE
        self._draw_names(grid, taken)
        self._draw_marks()
        # Kept, or Tk's picture goes with it
        self.photo = ImageTk.PhotoImage(Image.fromarray(picture), master=self)
        self.canvas.itemconfig(self.image_item, image=self.photo)

    def _write(self, x: float, y: float, text: str, color: str, taken: list):
        """
        Write on the map, moved to be whole in view, unless it would cover what
        is written. Returns the box it is in, or None when it was left out.
        """
        item = self.canvas.create_text(x, y, text=text, fill=color, tags="over")
        box = self.canvas.bbox(item)
        dx = max(0, -box[0]) - max(0, box[2] - self.view.width)
        dy = max(0, -box[1]) - max(0, box[3] - self.view.height)
        self.canvas.move(item, dx, dy)
        box = (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)
        if any(box[0] < b[2] and box[2] > b[0] and box[1] < b[3] and box[3] > b[1] for b in taken):
            self.canvas.delete(item)
            return None
        taken.append(box)
        return box

    def _draw_maps(self, taken: list) -> list:
        """
        A dot to each map made before, and its name where there is room for it.
        Returns the boxes of the names.
        """
        r = self.winfo_fpixels(DOT_RADIUS)
        below = r + tkfont.nametofont("TkDefaultFont").metrics("linespace") / 2
        # The one selected first, for its name to be the one that is written
        named = []
        for made in sorted(self.maps, key=lambda m: m != self.selected):
            x, y = map(float, self.view.pixel(made.lat, made.lon))
            if 0 < x < self.view.width and 0 < y < self.view.height:
                self.canvas.create_oval(x - r, y - r, x + r, y + r, fill=MADE_COLOR, width=0, tags="over")
                taken.append((x - r, y - r, x + r, y + r))
                named.append((x, y, made.name))
        boxes = [self._write(x, y + below + 1, name, MADE_COLOR, taken) for x, y, name in named]
        return [box for box in boxes if box is not None]

    def _draw_names(self, grid: tuple, taken: list):
        """Names of the maria in view, the largest first, and the degrees of the grid's lines."""
        for sea in self.seas:
            x, y = self.view.pixel(sea.lat, sea.lon)
            if 0 < x < self.view.width and 0 < y < self.view.height:
                self._write(x, y, sea.name, NAME_COLOR, taken)
        left, bottom = self.margins
        for lat in grid[0]:
            self._write(left / 2, self.view.pixel(lat, 0.0)[1], degrees_text(lat, "N", "S"),
                        GRID_COLOR, taken)
        for lon in grid[1]:
            self._write(self.view.pixel(0.0, lon)[0], self.view.height - bottom / 2,
                        degrees_text(lon, "E", "W"), GRID_COLOR, taken)

    def _draw_marks(self):
        """
        The place chosen, and the ground its map would show in detail - or that
        the finished map selected does, whose place has its dot already.
        """
        if self.place is None:
            return
        shown, color = (self.plan, MARK_COLOR) if self.selected is None else (self.selected, MADE_COLOR)
        if shown is not None:
            fine = math.degrees(shown.fine_radius_km / KM_PER_RADIAN)
            self._draw_circle(shown.pole_lat, shown.pole_lon, fine, fill=color, width=2)
            self._draw_circle(shown.pole_lat, shown.pole_lon, KAGUYA_REACH_DEG - KAGUYA_FADE_DEG,
                              fill=color, dash=(4, 4))
        if self.selected is not None:
            return
        x, y = self.view.pixel(*self.place)
        arm = self.winfo_fpixels("8p")
        for dx, dy in ((arm, 0), (0, arm)):
            self.canvas.create_line(x - dx, y - dy, x + dx, y + dy, fill=MARK_COLOR, width=2, tags="over")

    def _draw_circle(self, lat: float, lon: float, radius_deg: float, **style):
        """A circle on the ground, broken where it leaves the map or goes round the back of it."""
        bearing = np.radians(np.arange(0, 361, 2))
        lats, lons = builder.around(lat, lon, radius_deg * np.sin(bearing), radius_deg * np.cos(bearing))
        inside = np.abs(lats) < LAT_LIMIT
        x, y = self.view.pixel(np.where(inside, lats, 0.0), lons)
        run = []
        for i in range(len(x) + 1):
            if (i < len(x) and inside[i]
                    and (not run or abs(x[i] - run[-2]) < math.pi * self.view.scale)):
                run += [x[i], y[i]]
                continue
            if len(run) >= 4:
                self.canvas.create_line(*run, tags="over", **style)
            run = [x[i], y[i]] if i < len(x) and inside[i] else []

    def _on_resize(self, event):
        if event.width > 1 and event.height > 1:
            self.view.resize(event.width, event.height)
            self._redraw(moving=True)

    def _on_press(self, event):
        self.canvas.focus_set()             # the boxes take what was typed in them
        self.press = (event.x, event.y, event.x, event.y, False)

    def _on_drag(self, event):
        if self.press is None:
            return
        x0, y0, x, y, moved = self.press
        if not moved and math.hypot(event.x - x0, event.y - y0) <= MOVED_PIXELS:
            return
        self.view.drag(event.x - x, event.y - y)
        self.press = (x0, y0, event.x, event.y, True)
        self._redraw(moving=True)

    def _on_release(self, event):
        press, self.press = self.press, None
        if press is None or press[4]:
            return
        made = self._map_at(event.x, event.y)
        if made is not None:
            self.select_map(made)
            return
        place = self.view.place(event.x, event.y)
        if place is not None:
            self.choose(*place)

    def _on_wheel(self, event, closer: bool):
        self.view.zoom(ZOOM_STEP if closer else 1 / ZOOM_STEP, event.x, event.y)
        self._redraw(moving=True)

    def _map_at(self, x: float, y: float):
        """
        The finished map a click there selects: the nearest dot's, or, where the
        one selected is among several that close together, the next of them.
        """
        reach, near = self.winfo_fpixels(DOT_REACH), []
        for made in self.maps:
            at = self.view.pixel(made.lat, made.lon)
            away = math.hypot(at[0] - x, at[1] - y)
            if away <= reach:
                near.append((away, made.path, made))
        if not near:
            return None
        if self.selected is not None:
            paths = sorted(path for _, path, _ in near)
            if self.selected.path in paths:
                following = paths[(paths.index(self.selected.path) + 1) % len(paths)]
                return next(made for _, path, made in near if path == following)
        return min(near)[2]

    def _on_motion(self, event):
        made = self._map_at(event.x, event.y)
        if made is not None:
            self.under.config(text=f"Your map {builder.finished_text(made)}")
            return
        place = self.view.place(event.x, event.y)
        if place is None:
            self.under.config(text="")
            return
        feature = builder.feature_at(self.features, *place) if self.features else None
        self.under.config(text=builder.place_text(*place) + (f"    {feature.name}" if feature else ""))

    # ---- choosing a place ----

    def choose(self, lat: float, lon: float):
        """Take a place as the one the map is to be of."""
        if self.busy:
            return
        self._deselect()
        # Two decimals are 300 m, and what the boxes show is what is used
        self.place = (round(lat, 2), round(lon, 2))
        self.plan = None
        self.name_typed = False
        self._show_coordinates()
        self._set_entry(self.name, "")
        self._replan()
        self._redraw()

    def select_map(self, made):
        """Show a finished map: the ground it covers, and where its file is."""
        if self.busy:
            return
        if not os.path.isfile(made.path):       # deleted since the maps were listed
            self._list_maps()
            self._redraw()
            return
        self.asked += 1                         # a plan still being worked out is not wanted now
        self.plan, self.selected = None, made
        self.place = (round(made.lat, 2), round(made.lon, 2))
        self._show_coordinates()
        self.name_typed = True
        self._set_entry(self.name, made.name)
        self.create_btn.config(state=tk.DISABLED)
        self.details.config(text="\n".join(builder.describe_finished(made)) + CIRCLES_TEXT)
        self.status.config(text=USE_TEXT)
        self._show_result(made.path)
        self._redraw()

    def _deselect(self):
        """Leave the finished map selected, if one is, and take its file's path away."""
        if self.selected is not None:
            self.selected = None
            self.status.config(text="")
            self._show_result("")

    @staticmethod
    def _set_entry(entry: tk.Entry, text: str):
        entry.delete(0, tk.END)
        entry.insert(0, text)

    def _show_coordinates(self):
        for entry, value in zip((self.lat, self.lon), self.place or ("", "")):
            self._set_entry(entry, f"{value:.2f}" if value != "" else "")

    def _on_coordinates(self, _event=None):
        """
        Take the coordinates typed. What cannot be one is put back to the value
        in force; one box still empty waits for the other.
        """
        if self.busy or self.heights is None:
            return
        values = []
        for i, (entry, limit) in enumerate(((self.lat, 90.0), (self.lon, 180.0))):
            text = entry.get().strip().replace(",", ".")
            if not text and self.place is None:
                return
            try:
                value = float(text)
                if not abs(value) <= limit:
                    raise ValueError
            except ValueError:
                self._set_entry(entry, f"{self.place[i]:.2f}" if self.place else "")
                if self.place is None:
                    return
                value = self.place[i]
            values.append(round(value, 2))
        if tuple(values) != self.place:
            self.choose(*values)
            self.view.center_on(max(-LAT_LIMIT, min(LAT_LIMIT, values[0])), values[1])

    def _list_names(self):
        if self.features:
            self.find["values"] = [f.name for f in builder.find_features(self.features, self.find.get())]

    def _on_find(self, _event=None):
        if self.busy or not self.features or not self.find.get().strip():
            return
        found = builder.find_features(self.features, self.find.get())
        if not found:
            self.status.config(text=f"No feature between 60° S and 60° N is called {self.find.get().strip()}.")
            return
        self.status.config(text="")
        feature = found[0]
        self.find.set(feature.name)
        self.choose(feature.lat, feature.lon)
        # The name asked for, also where it is not a crater the place lies in
        self.name_typed = True
        self._set_entry(self.name, feature.name)
        self.view.center_on(feature.lat, feature.lon, across_km=max(2000.0, 4 * feature.diameter_km))
        self._redraw()

    def _on_name(self, _event=None):
        self.name_typed = bool(self.name.get().strip())

    def _on_name_left(self, _event=None):
        if not self.name.get().strip() and self.plan is not None:
            self._set_entry(self.name, self.plan.name)

    def _replan(self):
        """Work the map out anew for the place and the size, off this thread."""
        if self.place is None or self.heights is None or self.busy:
            return
        self._deselect()                    # another size of it is a new map
        self.asked += 1
        asked, (lat, lon), size = self.asked, self.place, int(self.size.get().split()[0])
        self.create_btn.config(state=tk.DISABLED)
        self._in_background(
            lambda: builder.plan_map(self.heights, self.features, lat, lon, size),
            lambda plan, error: self._planned(plan, error, asked))

    def _planned(self, plan, error, asked: int):
        if asked != self.asked:
            return                          # another place was chosen meanwhile
        self.plan = plan
        self._list_maps()
        if error is not None:
            self.details.config(text=str(error))
        else:
            made = builder.map_covering(self.maps, plan.lat, plan.lon)
            covered = (f"Your map {made.name} ({made.size_gib:g} GB) already shows this place "
                       "in the finest detail.\n\n" if made is not None else "")
            self.details.config(text=covered + "\n".join(builder.describe(plan)[1:]) + CIRCLES_TEXT)
            if not self.name_typed:
                self._set_entry(self.name, plan.name)
            self.create_btn.config(state=tk.NORMAL)
        self._redraw()

    # ---- making the map ----

    def on_create(self):
        if self.plan is None or self.busy:
            return
        plan = self.plan._replace(name=self.name.get().strip() or self.plan.name)
        if builder.map_exists(plan) and not messagebox.askyesno(
                "Map exists", f"There is already a map {plan.file_name}.\n\nMake it again?", parent=self):
            return
        self.busy = True
        self.cancelled.clear()
        self._set_controls(tk.DISABLED)
        self._show_result("")
        self._in_background(
            lambda: builder.create_map(plan, self.heights, self._tell, self.cancelled), self._created)

    def _set_controls(self, state: str):
        for widget in (self.find, self.lat, self.lon, self.name, self.create_btn):
            widget.config(state=state)
        self.size.config(state=tk.DISABLED if state == tk.DISABLED else "readonly")
        self.cancel_btn.config(state=tk.NORMAL if state == tk.DISABLED else tk.DISABLED)

    def on_cancel(self):
        self.cancelled.set()
        self.cancel_btn.config(state=tk.DISABLED)

    def _created(self, path, error):
        self.busy = False
        if self.closing:
            self.destroy()
            return
        self._set_controls(tk.NORMAL)
        self.progress = None
        self.bar["value"] = 0
        if isinstance(error, builder.Cancelled):
            self.status.config(text="Stopped. Downloaded tiles are kept.")
        elif error is not None:
            self.status.config(text="The map was not made.")
            messagebox.showerror("Error", str(error), parent=self)
        else:
            self.status.config(text="The map is ready. " + USE_TEXT)
            self._show_result(path)
        self._replan()                      # there may be fewer tiles to download now

    def _show_result(self, path: str):
        self.result.config(state=tk.NORMAL)
        self._set_entry(self.result, path)
        self.result.xview_moveto(1.0)       # the file's name is at the end
        self.result.config(state="readonly")
        self.copy_btn.config(state=tk.NORMAL if path else tk.DISABLED)

    def _copy_path(self):
        self.clipboard_clear()
        self.clipboard_append(self.result.get())

    def on_close(self):
        if self.busy:
            if not messagebox.askyesno("Map not finished",
                                       "The map is still being made. Stop and close?", parent=self):
                return
            if self.busy:                   # it may have finished while the question stood
                self.closing = True
                self.on_cancel()
                self.status.config(text="Stopping...")
                return
        self.closing = True
        self.destroy()


def main():
    from moonrtx.display import make_dpi_aware
    make_dpi_aware()
    LocalMapWindow().mainloop()


if __name__ == "__main__":
    main()
