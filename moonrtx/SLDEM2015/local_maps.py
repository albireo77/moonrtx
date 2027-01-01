"""
Local elevation maps from the command line: the ground around a place given by
its name or its selenographic coordinates, in the detail of the Kaguya survey,
as a map MoonRTX loads. The window doing the same is local_maps_gui.py.

The worker processes import this module again, so what it needs is imported in
main rather than here.
"""

import argparse
import sys


def parse_args():
    from moonrtx.SLDEM2015.builder import MAP_SIZES_GIB
    parser = argparse.ArgumentParser(
        prog="python -m moonrtx.SLDEM2015.local_maps",
        description="Make a high-resolution elevation map of the area around a place on the Moon, "
                    "from SLDEM2015 (Kaguya and LOLA heights, 60 S to 60 N), for use in MoonRTX")
    parser.add_argument("--feature", type=str, default=None,
                        help="The place by name, instead of --lat and --lon: a feature MoonRTX knows, "
                             "with or without its accents. Example: \"Rupes Recta\"")
    parser.add_argument("--lat", type=float, default=None,
                        help="Selenographic latitude of the place in degrees, north positive. "
                             "Example: -21.67 (Rupes Recta)")
    parser.add_argument("--lon", type=float, default=None,
                        help="Selenographic longitude of the place in degrees, east positive, "
                             "-180 to 180. Example: -7.70 (Rupes Recta)")
    parser.add_argument("--name", type=str, default=None,
                        help="Name for the map's file. Default: the feature the place is in, "
                             "or its coordinates.")
    parser.add_argument("--size", type=int, default=None, choices=MAP_SIZES_GIB,
                        help="Graphics memory the map may take, in GB. The larger, the wider the area "
                             "shown in full detail. Default: what suits this computer's graphics card.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Make the map again if there is one of the same name and size.")
    args = parser.parse_args()
    if args.feature is not None:
        if args.lat is not None or args.lon is not None:
            parser.error("give either --feature or --lat and --lon, not both")
    elif args.lat is None or args.lon is None:
        parser.error("give the place with --feature, or with --lat and --lon")
    return args


def find_feature(features: list, typed: str):
    """The one feature of that name, or the only one it is part of the name of."""
    from moonrtx.SLDEM2015 import builder
    from moonrtx.renderer_dialogs import _search_key
    found = builder.find_features(features, typed) if typed.strip() else []
    if not found:
        raise builder.LocalMapError(f"No feature between 60 S and 60 N is called {typed}.")
    # One named just so comes first
    if len(found) > 1 and _search_key(found[0].name) != _search_key(typed):
        names = ", ".join(f.name for f in found[:10])
        raise builder.LocalMapError(f"Several features have {typed} in their name: {names}"
                                    + (f" and {len(found) - 10} more." if len(found) > 10 else "."))
    return found[0]


class _Console:
    """Progress on one line, rewritten in place; into a file, a line to each tenth."""

    def __init__(self):
        self.in_place = sys.stdout is not None and sys.stdout.isatty()
        self.shown = None

    def __call__(self, text: str, share: float):
        # The downloads' text carries figures of its own, so the stage is what
        # comes before them
        stage, percent = text.split(":")[0], int(share * 100)
        step = percent if self.in_place else percent // 10
        if self.shown == (stage, step):
            return
        if self.in_place and self.shown is not None and self.shown[0] != stage:
            print()
        self.shown = (stage, step)
        line = f"{percent:3d}%  {text}"
        if self.in_place:
            print(f"\r  {line:<70}", end="", flush=True)
        else:
            print(f"  {line}", flush=True)

    def end(self):
        if self.in_place and self.shown is not None:
            print()


def main():
    args = parse_args()

    from moonrtx.SLDEM2015 import builder
    from moonrtx.data_loader import load_moon_features
    from moonrtx.main import MOON_FEATURES_FILE_LOCAL_PATH

    console = _Console()
    try:
        size = args.size
        if size is None:
            memory = builder.gpu_memory_mb()
            size = builder.suggested_size_gib(memory)
            print(f"Map size {size} GB, "
                  + (f"for a graphics card with {memory / 1024:.0f} GB." if memory else
                     "the card's memory being unknown. Use --size to choose another."))
        features = load_moon_features(MOON_FEATURES_FILE_LOCAL_PATH)
        lat, lon, name = args.lat, args.lon, args.name
        if args.feature is not None:
            feature = find_feature(features, args.feature)
            lat, lon, name = feature.lat, feature.lon, name or feature.name
        heights = builder.load_heights()
        plan = builder.plan_map(heights, features, lat, lon, size, name)
        print()
        for line in builder.describe(plan):
            print(line)
        print()
        if builder.map_exists(plan) and not args.overwrite:
            print(f"There is already a map {plan.file_name}.\n"
                  "Use --overwrite to make it again, or --name to give this one another name.")
            sys.exit(1)
        path = builder.create_map(plan, heights, console)
    except builder.LocalMapError as e:
        console.end()
        print(f"\n{e}")
        sys.exit(1)
    except KeyboardInterrupt:
        console.end()
        print("\nStopped. Downloaded tiles are kept.")
        sys.exit(1)
    console.end()
    print(f"\nThe map is ready: {path}\n"
          f"To use it, start MoonRTX with:  --elevation-file \"{path}\" --downscale 1\n"
          "or enter it in the launcher as the elevation file, with Elevation downscale 1.")


if __name__ == "__main__":
    main()
