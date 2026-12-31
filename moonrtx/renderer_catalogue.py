"""
CatalogueMixin: naming what is in view, out of the whole feature table.

The table holds some four and a half thousand features, and the disk is about a
thousand pixels across at the default view: written all at once their names would
cover the Moon twice over in ink. What is drawn instead is the largest of them
that are in view and in daylight, a capped number of names at a time, so the
naming holds a readable density wherever the view is and whatever it is magnified
to. Zooming in does not add names on top of the ones already there; it drops the
craters that have left the picture and takes up smaller ones in their place.

The names are the ones the standard labels use, written across the feature they
belong to. A feature already named by the standard or the spot labels is left to
them while those are on, so no name is drawn twice.

The features the table marks for a spot label - Plato and the landing sites, the
last of them a tenth of a kilometre across - are named whenever they are in view,
over and above the count: ranking by size would never reach them. There are only
a couple of dozen in the table, so they cost little.

A feature can also be pinned - the one a feature graph plots, one chosen in the
Find window, or one clicked on the Moon - and stays named until Delete takes the
names off. It is named
on the same terms as every other, in view, in daylight and not already named by
another overlay, over and above the count, and whether or not the catalogue
itself is on: so the feature being studied is always named, and never twice. It
is named the way the table marks it: across the feature if it carries a standard
label, and otherwise beside it with an arrow, as a spot label is, since a name
written across a small crater hides the crater it names. A linear feature whose
direction the table gives is named along it either way, just clear of it.

A satellite crater the catalogue names of its own accord is named by its letter
alone - the A of Copernicus A - written across it as the rest are: the parent
is nearly always named beside it, and thousands of the table's features are
satellites, whose full names would fill the view with the same few words over
and over. A pinned one keeps its full name, being the one under study.

Only the chosen names are built, and only when the choice changes - forty of them
cost about seven milliseconds, against the eight hundred the whole table would.
The choice is looked at on the same poll that follows the lettering size, so it
keeps up with the wheel and with a dragged view, neither of which the renderer
sees any other way.
"""

import math
import re
from typing import Optional

import numpy as np

from moonrtx.moon_grid import create_spot_labels, create_standard_labels

# A satellite crater's name, as the IAU gives it: its parent's name and a capital
# letter, or two for a satellite of a satellite (Plato KA). Checked against the
# whole table: every name of that shape is a satellite crater, and no other name
# ends in a word of one or two capitals
SATELLITE_NAME = re.compile(r"(?P<parent>.+) (?P<letter>[A-Z]{1,2})")


def satellite_letter(name: str) -> Optional[str]:
    """The letter of a satellite crater (A for Copernicus A), or None for any other name."""
    match = SATELLITE_NAME.fullmatch(name)
    return match.group("letter") if match else None


class CatalogueMixin:
    """Mixin naming the features of the table that are in view."""

    CATALOGUE_GEOM = "catalogue_labels"
    CATALOGUE_LABEL_RADIUS = 0.008
    # How many names at once. Enough to be worth having, few enough to read: the
    # picture holds about this many at the density the standard labels are drawn.
    CATALOGUE_LIMIT = 40
    # A name whose feature is just off the edge is worth drawing, the name itself
    # reaching back into the picture, so the field is taken slightly wider than it is
    CATALOGUE_VIEW_MARGIN = 1.1

    def _init_catalogue(self):
        """Reset the catalogue state; called from MoonRenderer.__init__."""
        self.catalogue_visible = False
        self._catalogue_units = None
        self._catalogue_diameters = None
        self._catalogue_drawn = None        # what is on screen, to spot a change
        self._catalogue_pos = None
        # What each drawn name names, and how many vertices it has (see
        # LabelsMixin._aimed_to_scene)
        self._catalogue_places = None
        self._catalogue_counts = None
        self._catalogue_pinned = set()      # indices into moon_features

    def _catalogue_active(self) -> bool:
        """Whether there are names to keep up: the catalogue is on, or a feature is pinned."""
        return self.catalogue_visible or bool(self._catalogue_pinned)

    # ---- choosing ----

    def _catalogue_arrays(self):
        """
        Unit vectors and diameters of every feature in the table, built once.

        The table does not change while the app runs, so neither do these.
        """
        if self._catalogue_units is None:
            self._catalogue_units = self._features_unit_vectors(self.moon_features)
            self._catalogue_diameters = np.array([f.diameter_km for f in self.moon_features])
        return self._catalogue_units, self._catalogue_diameters

    def _catalogue_in_view(self, units: np.ndarray) -> np.ndarray:
        """
        Which features are turned towards the eye and fall inside the picture.

        The camera is a pinhole, so a point is in the picture when its offset from
        the axis is within the half-field its own depth gives. Being on the near
        side is asked separately: the far side projects into the disk just as the
        near side does, and a name written there would show through the Moon.
        """
        if self.rt is None or self.moon_rotation is None:
            return np.zeros(len(units), dtype=bool)

        cam = self.rt.get_camera(self.CAMERA_NAME)
        eye = np.array(cam["Eye"], dtype=float)
        target = np.array(cam["Target"], dtype=float)
        up = np.array(cam["Up"], dtype=float)

        forward = target - eye
        norm = np.linalg.norm(forward)
        eye_norm = np.linalg.norm(eye)
        fov = self.rt._optix.get_camera_fov(0)
        if norm == 0.0 or eye_norm == 0.0 or fov <= 0.0 or self.rt._height <= 0:
            return np.zeros(len(units), dtype=bool)
        forward = forward / norm

        right = np.cross(forward, up)
        norm = np.linalg.norm(right)
        if norm == 0.0:
            return np.zeros(len(units), dtype=bool)
        right = right / norm
        up = np.cross(right, forward)

        scene = (units @ self.moon_rotation.T) * self.MOON_RADIUS
        near = scene @ (eye / eye_norm) > 0.0

        from_eye = scene - eye
        depth = from_eye @ forward
        half_height = np.maximum(depth, 0.0) * math.tan(math.radians(fov) / 2)
        half_width = half_height * (self.rt._width / self.rt._height)
        margin = self.CATALOGUE_VIEW_MARGIN
        inside = ((np.abs(from_eye @ right) <= half_width * margin)
                  & (np.abs(from_eye @ up) <= half_height * margin)
                  & (depth > 0.0))
        return near & inside

    def _catalogue_selection(self) -> np.ndarray:
        """
        The features to name: those in view, lit, and not already named by another
        overlay - the largest CATALOGUE_LIMIT of them, and every spot-marked one
        besides.

        Taking the largest is what keeps the density even. The small craters
        outnumber the large ones, but not as fast as the view shrinks when it is
        magnified, so a rule on size alone would name fewer and fewer of them the
        further in the view went; a count names the same many, and they are finer
        ones each time.

        The spot-marked features are added rather than ranked with the rest: they
        are the ones size can never reach, and letting them compete would have
        them crowd out the craters at the wide view instead.
        """
        if not self.moon_features:
            return np.empty(0, dtype=int)

        units, diameters = self._catalogue_arrays()
        taken = np.array([
            (f.standard_label and self.standard_labels_visible)
            or (f.spot_label and self.spot_labels_visible)
            for f in self.moon_features])

        shown = ~taken & self._lit_mask(units) & self._catalogue_in_view(units)
        pinned = np.zeros(len(self.moon_features), dtype=bool)
        pinned[list(self._catalogue_pinned)] = True
        if not self.catalogue_visible:
            return np.flatnonzero(shown & pinned)

        marked = np.array([f.spot_label for f in self.moon_features])

        rest = np.flatnonzero(shown & ~marked)
        if rest.size > self.CATALOGUE_LIMIT:
            biggest = np.argsort(diameters[rest])[::-1][:self.CATALOGUE_LIMIT]
            rest = rest[biggest]
        # unique sorts too, and drops a pinned feature already chosen on its size
        return np.unique(np.concatenate((np.flatnonzero(shown & marked), rest,
                                         np.flatnonzero(shown & pinned))))

    # ---- drawing ----

    def update_catalogue(self, moved: bool = False):
        """
        Draw the names the view asks for, if they are not the ones already drawn.

        Touching the scene restarts the accumulation, and the picture is built up
        over many frames: an update on every poll, four times a second, was seen
        as a flicker even with the view standing still. So when the choice has not
        changed this does nothing at all - unless the Moon itself has moved, when
        the names that are drawn have to turn with it.

        Parameters
        ----------
        moved : bool
            The Moon has turned since the last call - a step in time - so the
            names need placing again even where the choice of them stands.
            update_overlays passes this; the poll that watches the view does not.
        """
        if self.rt is None or not self._catalogue_active():
            return

        chosen = self._catalogue_selection()
        drawn = (tuple(chosen), self.label_scale(), self.view_orientation,
                 self._along_turns([self.moon_features[i] for i in chosen]))
        if drawn == self._catalogue_drawn:
            if moved and self._catalogue_pos is not None:
                self.rt.update_graph(self.CATALOGUE_GEOM,
                                     pos=self._aimed_to_scene(self._catalogue_pos,
                                                              self._catalogue_places,
                                                              self._catalogue_counts))
            return

        self._catalogue_drawn = drawn
        if chosen.size == 0:
            # Nothing in view worth naming - a view over the night side, most
            # likely, where the names go out as every other overlay's do
            self._catalogue_pos = None
            self._hide_catalogue()
            return

        # A pinned feature is named as the table marks it (see the module note):
        # beside it with an arrow unless it carries a standard label. Every other
        # name is written across its feature, as the catalogue always has - a
        # satellite crater's as its letter alone
        across, beside = [], []
        for i in chosen:
            feature = self.moon_features[i]
            pinned = i in self._catalogue_pinned
            if (pinned and not feature.standard_label
                    and (feature.spot_label or feature.status_bar)):
                beside.append(feature)
            else:
                letter = None if pinned else satellite_letter(feature.name)
                across.append(feature if letter is None else feature._replace(name=letter))
        style = dict(moon_radius=self.MOON_RADIUS, offset=0.0,
                     flips_at=self._glyph_flips, scale=self.label_scale())
        labels = (create_standard_labels(across, **style)
                  + create_spot_labels(beside, **style))
        pos, edges, counts = self._label_graph_arrays(labels)
        self._catalogue_pos = pos
        # One label to a feature, in the order they were written
        self._catalogue_places = tuple(
            np.concatenate(parts) for parts in zip(self._features_places(across),
                                                   self._features_places(beside, beside=True)))
        self._catalogue_counts = counts

        self.rt.update_material("catalogue_material", self._no_shadow_flat_material())
        self.rt.set_graph(
            self.CATALOGUE_GEOM,
            pos=self._aimed_to_scene(pos, self._catalogue_places, counts),
            edges=edges,
            r=np.repeat(self.CATALOGUE_LABEL_RADIUS * self.label_scale(),
                        counts.sum()).astype(np.float32),
            # The yellow of the standard and spot labels (LabelsMixin): grey was
            # lost against the brightly lit middle of the disk
            c=self.SPOT_LABEL_COLOR,
            mat="catalogue_material")

    def show_catalogue(self, visible: bool = True):
        """Show or hide the names of everything else in view."""
        if self.rt is None:
            return

        self.catalogue_visible = visible
        self._refresh_catalogue()

    def _refresh_catalogue(self):
        """
        Draw the names afresh after what is wanted has changed, or take them all
        off when nothing is: turning the catalogue off leaves a pinned name up.
        """
        if self.rt is None:
            return
        if self._catalogue_active():
            self._catalogue_drawn = None    # nothing on screen to compare against
            self.update_catalogue()
        else:
            self._hide_catalogue()

    def pin_catalogue_feature(self, feature):
        """Keep a feature named, the catalogue on or off, until it is unpinned."""
        self._catalogue_pinned |= {i for i, f in enumerate(self.moon_features) if f == feature}
        self._refresh_catalogue()

    def is_catalogue_pinned(self, feature) -> bool:
        """Whether a feature is being kept named (see pin_catalogue_feature)."""
        return any(self.moon_features[i] == feature for i in self._catalogue_pinned)

    def unpin_catalogue_feature(self, feature):
        """Stop keeping a feature named that pin_catalogue_feature pinned."""
        self._catalogue_pinned -= {i for i, f in enumerate(self.moon_features) if f == feature}
        self._refresh_catalogue()

    def _hide_catalogue(self):
        """Take the names off, if any were ever drawn."""
        # update_graph on a graph never made logs an error rather than raising,
        # so ask PlotOptiX whether it exists first
        if self.CATALOGUE_GEOM in self.rt.geometry_data:
            self.rt.update_graph(self.CATALOGUE_GEOM, r=0.0)

    def toggle_catalogue(self):
        """Toggle the names of everything else in view."""
        self.show_catalogue(not self.catalogue_visible)
