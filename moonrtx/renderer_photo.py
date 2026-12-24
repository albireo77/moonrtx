"""
PhotoMixin: a photograph of the Moon compared with the rendered one - Shift + Z.

The window takes a photo and the moment it was taken. Align turns the clock to
that moment, and finds in the picture on the screen the ground the photo shows
(see moon_photo.register); from then on Z held shows the photo over the live
view, in its place, in the way it shows a kept picture (see BlinkMixin). The
photo is tied to the ground, so the view can be zoomed and moved, and the clock
stepped to see which moment fits best, without aligning it again.

Where the two are lit too differently for it to be found, or the photo shows
too little, it is placed by hand: a place clicked in the photo, then the same
one on the Moon, three times over or more. Either way it is then fitted closer
against the relief at the photo's own scale (see moon_photo.refine), so how far
off the view was does not matter.
"""

import os
import threading
import tkinter as tk
from datetime import datetime, timezone
from tkinter import filedialog, ttk
from typing import Optional

import numpy as np
from PIL import Image, ImageTk

from moonrtx import astro
from moonrtx.moon_photo import (HAND_MIN_POINTS, PlacedPhoto, Sight, View, photo_time,
                                place_by_hand, read_photo, refine, register, worth_refining)
from moonrtx.renderer_overlay import CanvasOverlayMixin
from moonrtx.renderer_status import time_with_offset, timezone_name


class PhotoMixin:
    """Mixin comparing the view with a photo."""

    PHOTO_WINDOW = "photo"
    PHOTO_CANVAS_PX = (480, 340)        # the photo in the window, on a 96-dpi screen
    PHOTO_FILE_TYPES = (("Pictures", "*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.webp"),
                        ("All files", "*.*"))
    PHOTO_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
    PHOTO_UNIVERSAL = "UTC"
    PHOTO_LABEL_CHARS = 60

    PHOTO_MARK_COLOR = CanvasOverlayMixin.OVERLAY_ACCENT_COLOR
    PHOTO_MARK_FONT = ("Consolas", 11, "bold")
    PHOTO_MARK_PX = 7                   # half the width of a cross

    # The picture is matched once it shows the moment asked for: this long is
    # given for a frame already on its way to the window to arrive, and a new
    # one is asked for then. One that never comes is given up after the second
    PHOTO_FRAME_WAIT_MS = 100
    PHOTO_FRAME_GIVE_UP_MS = 30000
    PHOTO_POLL_MS = 100

    # How much coarser than the photo the view may be before it is worth
    # aligning again from closer
    PHOTO_COARSE_VIEW = 3.0

    def _init_photo(self):
        """Reset the photo; called from MoonRenderer.__init__."""
        self._photo_window = None       # what the open window is told things by
        self._photo_picture = None      # the photo chosen, an RGB array
        self._photo_name = ""
        self._photo_time_text = ""      # its moment as typed, and on which clock
        self._photo_universal = True
        self._photo_status = ""
        self._photo_placed: Optional[PlacedPhoto] = None
        self._photo_placed_at = None    # the moment it was placed for
        self._photo_serial = 0          # goes up as a search under way loses its point
        self._photo_search = None       # "frame" waited for, or the "match" under way
        self._photo_shown = None        # (view, image) last drawn, for Z held again
        # Placing by hand: the places pointed out so far, as (pixel of the
        # photo, (lat, lon)), and one pointed out in the photo alone
        self._photo_by_hand = False
        self._photo_points = []
        self._photo_point = None
        self._photo_mark_items = []
        self._photo_mark_view = None
        self._photo_mark_timer = None

    @property
    def photo_window_open(self) -> bool:
        return self._photo_window is not None

    @property
    def photo_placed(self) -> bool:
        """Whether there is a photo for Z to show."""
        return self._photo_placed is not None

    # ---- the photo over the view ----

    def _photo_view(self) -> Optional[View]:
        """The camera as it is now, for the photo to be laid under or over it."""
        camera = self._locator_camera()
        if camera is None:
            return None
        eye, right, up, forward, tan_right, tan_up = camera
        to_body = self.moon_rotation.T
        return View(to_body @ eye / self.reference_radius, to_body @ right, to_body @ up,
                    to_body @ forward, tan_right, tan_up, self.rt._width, self.rt._height)

    def _photo_relief(self, ground: np.ndarray) -> np.ndarray:
        """The relief under points of the Moon (see moon_photo.Relief)."""
        lat = np.degrees(np.arcsin(np.clip(ground[:, 2] / np.linalg.norm(ground, axis=1), -1.0, 1.0)))
        lon = np.degrees(np.arctan2(ground[:, 0], -ground[:, 1]))
        return self._ground_factor(lat, lon) * self.elevation_radius_scale

    def _photo_relief_km(self) -> float:
        """How fine the relief is: the ground between two of its heights."""
        return np.pi * self.MOON_RADIUS_KM / self.elevation.shape[0]

    def photo_over_view(self) -> Optional[ImageTk.PhotoImage]:
        """
        The photo as the view on the screen sees it, clear where it shows
        nothing of it; None when it shows none of it at all.
        """
        state = self._overlay_view_state(extra=(self.rt._optix.get_camera_fov(0),
                                                self.rt._width, self.rt._height,
                                                self.rt._image_scale, id(self._photo_placed)))
        if self._photo_shown is None or self._photo_shown[0] != state:
            view = self._photo_view()
            drawn = None if view is None else self._photo_placed.over(view, self._photo_relief)
            image = None
            if drawn is not None and drawn[..., 3].any():
                picture = Image.fromarray(np.ascontiguousarray(self._as_on_screen(drawn)), "RGBA")
                scale = self.rt._image_scale
                if scale != 1.0:
                    picture = picture.resize((max(1, int(picture.width * scale)),
                                              max(1, int(picture.height * scale))))
                image = ImageTk.PhotoImage(picture)
            self._photo_shown = (state, image)
        return self._photo_shown[1]

    def photo_label(self) -> str:
        """
        What is written over the photo while it is shown: its name, and when it
        was taken, on the clock that was typed in on (see _photo_moment).
        """
        name = self._photo_name
        if len(name) > self.PHOTO_LABEL_CHARS:
            name = name[:self.PHOTO_LABEL_CHARS - 3] + "..."
        when = self._photo_placed_at
        taken = f"{when.strftime(self.PHOTO_TIME_FORMAT)} {self.PHOTO_UNIVERSAL}" \
            if when.tzinfo is timezone.utc else time_with_offset(when)
        return f"Photo: {name}  {taken}"

    # ---- choosing the photo and its moment ----

    def _photo_say(self, text: str):
        """Put a line under the photo in the window, and keep it for the next one."""
        self._photo_status = text
        if self._photo_window is not None:
            self._photo_window["say"](text)

    def _photo_changed(self):
        if self._photo_window is not None:
            self._photo_window["refresh"]()

    def _forget_photo_place(self):
        """The photo is not placed any more, and no search for its place matters."""
        self._photo_serial += 1
        self._photo_search = None
        self._photo_placed = None
        self._photo_placed_at = None
        self._photo_shown = None

    def _drop_photo_points(self):
        self._photo_points = []
        self._photo_point = None
        self._draw_photo_marks()

    def open_photo(self, path: str) -> bool:
        """
        Take up a photo from a file, with the moment the file tells - or, when it
        tells none, the one MoonRTX is at, to be corrected from there.
        """
        try:
            picture = read_photo(path)
        except (OSError, ValueError, MemoryError) as e:
            self._photo_say(f"{os.path.basename(path)} could not be opened: {e}")
            return False
        self._forget_photo_place()
        self._drop_photo_points()
        self._photo_by_hand = False
        self._photo_picture = picture
        self._photo_name = os.path.basename(path)
        taken = photo_time(path)
        if taken is not None:
            moment, self._photo_universal = taken
            self._photo_time_text = moment.strftime(self.PHOTO_TIME_FORMAT)
            told = "its name, as UTC" if self._photo_universal else "the camera's clock"
            self._photo_say(f"Time taken from {told}: check it. Then bring the ground the photo "
                            "shows onto the screen, about as large, and press Align.")
        else:
            self._photo_universal = False
            self._photo_time_text = self.dt_local.strftime(self.PHOTO_TIME_FORMAT)
            self._photo_say("The file does not say when it was taken, so this is MoonRTX's time: "
                            "correct it. Then bring the ground the photo shows onto the screen, "
                            "about as large, and press Align.")
        self._photo_changed()
        return True

    def remove_photo(self):
        """Put the photo away: Z shows the kept picture again."""
        self._forget_photo_place()
        self._drop_photo_points()
        self._photo_by_hand = False
        self._photo_picture = None
        self._photo_name = ""
        self._photo_time_text = ""
        self._photo_universal = True
        self._photo_say("")
        self._photo_changed()

    def _photo_moment(self) -> datetime:
        """The moment typed in; ValueError when it is not one."""
        text = self._photo_time_text.strip()
        if not text:
            raise ValueError("Type in when the photo was taken")
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            raise ValueError("The time has to be like 2026-12-21 21:07 or 2026-12-21 21:07:30") from None
        if moment.tzinfo is not None:
            return moment
        return moment.replace(tzinfo=timezone.utc) if self._photo_universal \
            else self.from_observer_clock(moment)

    def _photo_sight(self, moment: datetime) -> Sight:
        """The Moon as it was seen at that moment; ValueError for a date out of range."""
        ephem = astro.calculate_moon_ephemeris(self.in_observer_clock(moment), self.parallactic_mode)
        return Sight.of(ephem.rotation_matrix, ephem.distance,
                        self._unit_vectors(ephem.subsolar_lat, ephem.subsolar_lon)[0])

    # ---- finding its place ----

    def align_photo(self):
        """
        Turn the clock to the photo's moment and find the photo in the picture
        that shows it.
        """
        if self.rt is None or self._photo_picture is None or self._photo_search is not None:
            return
        if self._video_export is not None:
            self._photo_say("A video is being exported, which has the clock. Try again after it.")
            return
        try:
            moment = self._photo_moment()
            sight = self._photo_sight(moment)
            if abs((self.dt_local - moment).total_seconds()) >= 1.0:
                self._go_to_moment(moment)
        except (ValueError, OverflowError) as e:
            self._photo_say(str(e))
            return

        self._photo_serial += 1
        serial = self._photo_serial
        self._photo_search = {"stage": "settling", "moment": moment, "sight": sight}
        self._photo_say("Looking for the photo in the picture...")
        self._photo_changed()

        def ask_for_frame():
            if serial == self._photo_serial and self._photo_search is not None:
                self._photo_search["stage"] = "frame"
                self.rt.refresh_scene()

        def give_up():
            if (serial == self._photo_serial and self._photo_search is not None
                    and self._photo_search["stage"] != "match"):
                self._photo_search = None
                self._photo_say("The picture did not settle. Try again with the view at rest.")
                self._photo_changed()

        self.rt._root.after(self.PHOTO_FRAME_WAIT_MS, ask_for_frame)
        self.rt._root.after(self.PHOTO_FRAME_GIVE_UP_MS, give_up)

    def match_photo_after_frame(self):
        """
        Each frame put on the window: match the photo with it, if that is what
        is being waited for. Not with a preview frame, which is grain and is
        followed by a settled one.
        """
        search = self._photo_search
        if search is None or search["stage"] != "frame" or self._preview_active:
            return
        view = self._photo_view()
        if view is None or self.rt._img_rgba is None:
            return
        with self.rt._padlock:
            rendered = self.rt._img_rgba[..., :3].copy()
        search["stage"] = "match"
        picture, sight, moment = self._photo_picture, search["sight"], search["moment"]

        def work():
            found = register(picture, rendered, view, sight, self._photo_relief)
            closer = None
            if found is not None and worth_refining(found.photo, view, self._photo_relief_km()):
                closer = refine(found.photo, self._photo_relief, self._photo_relief_km())
            return closer or found, closer is not None

        def done(found: dict):
            self._photo_search = None
            self._photo_found(found, view, moment)
            self._photo_changed()

        self._photo_work(work, done)

    def _photo_work(self, work, done):
        """
        Do a few seconds of work on a thread of its own, to leave the window
        alive - it must touch nothing of Tk - and then call done with what came
        of it: a dict of the "result", or of the "error". Not called when the
        photo has been placed anew or put away meanwhile.
        """
        serial = self._photo_serial
        found = {}

        def run():
            try:
                found["result"] = work()
            except Exception as e:
                found["error"] = e

        worker = threading.Thread(target=run, daemon=True)
        worker.start()

        def look():
            if self.rt is None or serial != self._photo_serial:
                return
            if worker.is_alive():
                self.rt._root.after(self.PHOTO_POLL_MS, look)
                return
            done(found)

        self.rt._root.after(self.PHOTO_POLL_MS, look)

    def _photo_found(self, found: dict, view: View, moment: datetime):
        """Take up what the search came to."""
        if "error" in found:
            print(f"Photo not matched: {found['error']!r}")
            self._photo_say("Something went wrong in matching it; the console says what.")
            return
        registration, refined = found["result"]
        if registration is None:
            kept = " It stays where it was placed before." if self.photo_placed else ""
            self._photo_say("Not found in this view. Bring the ground it shows onto the screen, "
                            "about as large as in the photo, and align again - or match it by "
                            "hand." + kept)
            return
        self._photo_placed = registration.photo
        self._photo_placed_at = moment
        self._photo_shown = None
        text = (f"Aligned: {registration.agreeing} details agree, to {registration.error_km:.1f} km"
                f"{', the photo being mirrored' if registration.photo.mirrored else ''}. "
                "Hold Z to see it over the view.")
        if not refined and view.km_per_pixel() * registration.photo.pixels_per_km > self.PHOTO_COARSE_VIEW:
            text += " Zoom in on its ground and align again for a closer fit."
        self._photo_say(text)

    # ---- placing it by hand ----

    def set_photo_by_hand(self, on: bool):
        """Start or stop pointing places out."""
        self._photo_by_hand = on and self._photo_picture is not None
        self._photo_point = None
        self._draw_photo_marks()
        if self._photo_by_hand:
            self._say_hand_step()
        self._photo_changed()

    def _say_hand_step(self, before: str = ""):
        if self._photo_point is None:
            step = "Click a place in the photo - a small crater, a peak - then the same one on the Moon."
        else:
            step = "Now click the same place on the Moon."
        left = HAND_MIN_POINTS - len(self._photo_points)
        self._photo_say(" ".join(part for part in (
            before, step, f"{left} more needed." if left > 0 else "") if part))

    def _photo_clicked(self, pixel: tuple):
        """A place pointed out in the photo; the last one again if not yet found on the Moon."""
        if self._photo_by_hand:
            self._photo_point = pixel
            self._say_hand_step()
            self._photo_changed()

    def photo_click_on_moon(self, event) -> bool:
        """
        A click on the Moon: whether it was the counterpart of a place in the
        photo, and so not to name the feature there.
        """
        if not self._photo_by_hand or self._photo_window is None:
            return False
        if self._photo_point is None:
            return False
        place = self._selenographic_at(event)
        if place is None:
            return True
        self._photo_points.append((self._photo_point, place))
        self._photo_point = None
        self._place_photo_by_hand()
        return True

    def undo_photo_point(self):
        """Take back the last place pointed out."""
        if self._photo_point is not None:
            self._photo_point = None
        elif self._photo_points:
            self._photo_points.pop()
        self._place_photo_by_hand()

    def _place_photo_by_hand(self):
        """Lay the photo by the places pointed out so far, once they are enough."""
        said = ""
        if len(self._photo_points) >= HAND_MIN_POINTS:
            try:
                moment = self._photo_moment()
                pixels = np.array([pixel for pixel, _ in self._photo_points], dtype=float)
                lats, lons = np.array([place for _, place in self._photo_points], dtype=float).T
                ground = self._unit_vectors(lats, lons)
                ground *= self._photo_relief(ground)[:, None]
                placed = place_by_hand(self._photo_picture, pixels, ground, self._photo_sight(moment))
            except (ValueError, OverflowError) as e:
                said = f"{e}."
            else:
                if placed is None:
                    said = "These places are too close together."
                else:
                    self._forget_photo_place()
                    self._photo_placed, error_km = placed
                    self._photo_placed_at = moment
                    self._refine_photo_by_hand()
                    said = (f"Placed by {len(self._photo_points)} places, which agree to "
                            f"{error_km:.1f} km. Hold Z to see it over the view; more places "
                            "make it closer.")
        self._draw_photo_marks()
        self._say_hand_step(said)
        self._photo_changed()

    def _refine_photo_by_hand(self):
        """
        Fit the photo just placed by hand closer: clicks are a few pixels off,
        which from far away is kilometres. Until that is done, and where too few
        details agree for it, the photo stays as the places have it.
        """
        placed = self._photo_placed

        def done(found: dict):
            if "error" in found:
                print(f"Photo not fitted closer: {found['error']!r}")
            closer = found.get("result")
            if closer is None:
                return
            self._photo_placed = closer.photo
            self._photo_shown = None
            said = (f"Placed, and fitted closer: {closer.agreeing} details agree, to "
                    f"{closer.error_km:.1f} km. Hold Z to see it over the view.")
            if self._photo_by_hand and self._photo_point is None:
                self._say_hand_step(said)
            elif not self._photo_by_hand:
                self._photo_say(said)

        self._photo_work(lambda: refine(placed, self._photo_relief, self._photo_relief_km()), done)

    def _draw_photo_marks(self):
        """Mark the places pointed out on the Moon, by number, while they are being."""
        self._photo_mark_items = self._clear_overlay(self._photo_mark_items)
        canvas = self._overlay_canvas()
        if canvas is None or not self._photo_by_hand:
            return
        for number, (_, (lat, lon)) in enumerate(self._photo_points, start=1):
            at = self._canvas_xy_of(lat, lon) if self._faces_eye(lat, lon) else None
            if at is not None:
                self._photo_mark_items += self._photo_mark(canvas, *at, str(number))

    def _photo_mark(self, canvas, x: float, y: float, text: str) -> list:
        """A cross with its number, on the Moon or in the photo."""
        arm = self._overlay_px(self.PHOTO_MARK_PX)
        items = []
        for color, width in ((self.OVERLAY_HALO_COLOR, 3), (self.PHOTO_MARK_COLOR, 1)):
            width = max(1, round(self._overlay_px(width)))
            items.append(canvas.create_line(x - arm, y, x + arm, y, fill=color, width=width))
            items.append(canvas.create_line(x, y - arm, x, y + arm, fill=color, width=width))
        return items + self._rimmed_text(canvas, x + arm, y - arm, text, self.PHOTO_MARK_COLOR,
                                         self.PHOTO_MARK_FONT, anchor="sw")

    def _watch_photo_marks(self):
        """Keep the marks on their places as the view moves, while the window is open."""
        self._photo_mark_timer = None
        if self._photo_window is None or self.rt is None:
            return
        if self._photo_by_hand and self._photo_points:
            state = self._overlay_view_state(extra=(self.rt._optix.get_camera_fov(0),))
            if state != self._photo_mark_view:
                self._photo_mark_view = state
                self._draw_photo_marks()
        self._photo_mark_timer = self._schedule_overlay(self._watch_photo_marks)

    # ---- the window ----

    def photo_dialog(self):
        """
        Open the window. It is worked beside the Moon, so it takes neither the
        mouse nor the keys, but for those typed into its field (see
        moon_renderer.typed_into_window).
        """
        if self.rt is None:
            return
        if self._photo_window is not None:
            self._photo_window["raise"]()
            return

        def before_close():
            self._photo_window = None
            self._photo_mark_timer = self._cancel_overlay(self._photo_mark_timer)
            self._photo_by_hand = False
            self._photo_point = None
            self._draw_photo_marks()

        win, frame, close = self._dialog_window(
            "Compare with a photo", takes_keys=False, before_close=before_close,
            remember=self.PHOTO_WINDOW)

        # ---- the photo and its moment ----

        top = tk.Frame(frame)
        top.pack(fill=tk.X)

        def choose():
            path = filedialog.askopenfilename(parent=win, title="Choose a photo of the Moon",
                                              filetypes=self.PHOTO_FILE_TYPES)
            win.focus_set()
            if path:
                self.open_photo(path)

        tk.Button(top, text="Choose photo...", command=choose).pack(side=tk.LEFT)
        name_var = tk.StringVar(win)
        tk.Label(top, textvariable=name_var, anchor="w", width=48).pack(
            side=tk.LEFT, padx=(8, 0), fill=tk.X, expand=True)

        when = tk.Frame(frame)
        when.pack(fill=tk.X, pady=(8, 0))
        tk.Label(when, text="Taken at:").pack(side=tk.LEFT)
        time_var = tk.StringVar(win)
        entry = tk.Entry(when, textvariable=time_var, width=21)
        entry.pack(side=tk.LEFT, padx=(5, 5))
        own_clock = f"MoonRTX clock ({timezone_name(self.dt_local)})"
        clock_var = tk.StringVar(win)
        filling = {"in": False}

        def edited(*_):
            # Another moment is another Moon to have been seen: what was placed
            # for the old one stays on show until it is aligned again
            if not filling["in"]:
                self._photo_time_text = time_var.get()
                self._photo_universal = clock_var.get() == self.PHOTO_UNIVERSAL

        clock = tk.OptionMenu(when, clock_var, self.PHOTO_UNIVERSAL, own_clock)
        clock.pack(side=tk.LEFT)
        time_var.trace_add("write", edited)
        clock_var.trace_add("write", edited)
        tk.Label(when, text="year-month-day hour:minute", fg="gray").pack(side=tk.LEFT, padx=(8, 0))

        # ---- the photo itself ----

        width, height = (round(self._overlay_px(px)) for px in self.PHOTO_CANVAS_PX)
        canvas = tk.Canvas(frame, width=width, height=height, bg="black", highlightthickness=0)
        canvas.pack(pady=(8, 0))
        # The part shown: how large, and the photo's pixel in the canvas's corner
        shown = {"scale": None, "x": 0.0, "y": 0.0, "image": None, "of": None}

        def fit_scale() -> float:
            rows, columns = self._photo_picture.shape[:2]
            return min(width / columns, height / rows)

        def draw():
            canvas.delete("all")
            picture = self._photo_picture
            if picture is None:
                shown["image"] = shown["of"] = None
                return
            rows, columns = picture.shape[:2]
            if shown["of"] is not picture:
                shown.update(of=picture, scale=fit_scale(), x=0.0, y=0.0)
            scale = shown["scale"]
            # Never past its edges; in the middle where it is the smaller
            for key, size, room in (("x", columns, width / scale), ("y", rows, height / scale)):
                shown[key] = (size - room) / 2 if size <= room else min(max(shown[key], 0.0), size - room)
            left, upper = max(shown["x"], 0.0), max(shown["y"], 0.0)
            right = min(shown["x"] + width / scale, columns)
            lower = min(shown["y"] + height / scale, rows)
            part = Image.fromarray(picture).resize(
                (max(1, round((right - left) * scale)), max(1, round((lower - upper) * scale))),
                Image.Resampling.BILINEAR, box=(left, upper, right, lower))
            shown["image"] = ImageTk.PhotoImage(part, master=win)
            canvas.create_image((left - shown["x"]) * scale, (upper - shown["y"]) * scale,
                                image=shown["image"], anchor="nw")
            if self._photo_by_hand:
                marks = [(pixel, str(n)) for n, (pixel, _) in enumerate(self._photo_points, start=1)]
                if self._photo_point is not None:
                    marks.append((self._photo_point, str(len(marks) + 1)))
                for (px, py), text in marks:
                    self._photo_mark(canvas, (px + 0.5 - shown["x"]) * scale,
                                     (py + 0.5 - shown["y"]) * scale, text)

        def wheel(event):
            if self._photo_picture is None:
                return
            old = shown["scale"]
            new = min(max(old * 1.25 ** (event.delta / 120), fit_scale()), 8.0 * self._overlay_px(1))
            shown["x"] += event.x / old - event.x / new
            shown["y"] += event.y / old - event.y / new
            shown["scale"] = new
            draw()

        pressed = {"at": None, "last": None, "moved": False}

        def press(event):
            pressed.update(at=(event.x, event.y), last=(event.x, event.y), moved=False)

        def drag(event):
            if self._photo_picture is None or pressed["at"] is None:
                return
            slop = self._overlay_px(self.CLICK_SLOP_PX)
            if not pressed["moved"] and max(abs(event.x - pressed["at"][0]),
                                            abs(event.y - pressed["at"][1])) <= slop:
                return
            pressed["moved"] = True
            shown["x"] -= (event.x - pressed["last"][0]) / shown["scale"]
            shown["y"] -= (event.y - pressed["last"][1]) / shown["scale"]
            pressed["last"] = (event.x, event.y)
            draw()

        def release(event):
            clicked, pressed["at"] = pressed["at"] is not None and not pressed["moved"], None
            win.focus_set()
            if not clicked or self._photo_picture is None:
                return
            x = shown["x"] + event.x / shown["scale"] - 0.5
            y = shown["y"] + event.y / shown["scale"] - 0.5
            rows, columns = self._photo_picture.shape[:2]
            if -0.5 <= x <= columns - 0.5 and -0.5 <= y <= rows - 0.5:
                self._photo_clicked((x, y))

        canvas.bind("<MouseWheel>", wheel)
        canvas.bind("<ButtonPress-1>", press)
        canvas.bind("<B1-Motion>", drag)
        canvas.bind("<ButtonRelease-1>", release)

        # ---- what to do with it ----

        status_var = tk.StringVar(win)
        # Room for three lines from the start, so the window does not jump
        tk.Label(frame, textvariable=status_var, anchor="nw", justify="left", height=3,
                 wraplength=width).pack(fill=tk.X, pady=(6, 0))

        buttons = tk.Frame(frame)
        buttons.pack(fill=tk.X, pady=(6, 0))

        def align(_event=None):
            # The keyboard out of the field, for Z to be the Moon's again
            win.focus_set()
            self.align_photo()

        align_button = tk.Button(buttons, text="Align", width=10, command=align)
        align_button.pack(side=tk.LEFT)
        entry.bind("<Return>", align)
        hand_var = tk.BooleanVar(win)
        hand_box = ttk.Checkbutton(buttons, text="Match by hand", variable=hand_var,
                                   command=lambda: (win.focus_set(),
                                                    self.set_photo_by_hand(hand_var.get())))
        hand_box.pack(side=tk.LEFT, padx=(10, 0))
        undo_button = tk.Button(buttons, text="Take back last", command=self.undo_photo_point)
        undo_button.pack(side=tk.LEFT, padx=(6, 0))
        tk.Button(buttons, text="Close", width=8, command=close).pack(side=tk.RIGHT)
        remove_button = tk.Button(buttons, text="Remove photo", command=self.remove_photo)
        remove_button.pack(side=tk.RIGHT, padx=(0, 6))

        def refresh():
            filling["in"] = True
            name_var.set(self._photo_name or "No photo chosen")
            if time_var.get() != self._photo_time_text:
                time_var.set(self._photo_time_text)
            clock_var.set(self.PHOTO_UNIVERSAL if self._photo_universal else own_clock)
            filling["in"] = False
            hand_var.set(self._photo_by_hand)
            chosen, searching = self._photo_picture is not None, self._photo_search is not None
            align_button.config(state="normal" if chosen and not searching else "disabled")
            for button in (hand_box, remove_button):
                button.config(state="normal" if chosen else "disabled")
            undo_button.config(state="normal" if self._photo_by_hand and
                               (self._photo_points or self._photo_point) else "disabled")
            draw()

        self._photo_window = {"say": status_var.set, "refresh": refresh,
                              "raise": lambda: (win.deiconify(), win.lift(), win.focus_force())}
        if not self._photo_status and self._photo_picture is None:
            self._photo_status = "Choose a photo of the Moon to see over the view."
        status_var.set(self._photo_status)
        refresh()
        self._show_tool_window(win, self.PHOTO_WINDOW)
        self._watch_photo_marks()
