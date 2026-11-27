"""Obtain public ONS district boundaries and draw the aggregate England exposure maps on CREATE."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch
import pandas as pd


ENDPOINT = ("https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/"
            "LAD_MAY_2025_UK_BUC/FeatureServer/0/query")


def acquire(root):
    dest = root / "raw/context/ons-lad25-england-buc.geojson"
    if not dest.is_file():
        params = {"where": "LAD25CD LIKE 'E%'", "outFields": "LAD25CD,LAD25NM", "returnGeometry": "true",
                  "orderByFields": "LAD25CD", "outSR": "4326", "f": "geojson"}
        with urlopen(ENDPOINT + "?" + urlencode(params), timeout=100) as response:
            data = response.read()
        features = json.loads(data)["features"]
        if len(features) != 296 or len({f["properties"]["LAD25CD"] for f in features}) != 296:
            raise ValueError("The national cartographic download did not return 296 English districts")
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
    return dest


def draw(root, results):
    src = acquire(root)
    outline = gpd.read_file(src).rename(columns={"LAD25CD": "ladcd"}).to_crs(27700)
    lad = pd.read_csv(results / "authorities.csv")
    if len(outline) != 296 or set(lad.ladcd) != set(outline.ladcd):
        raise ValueError("Map and analytical district boundaries disagree")
    geo = outline.merge(lad, on="ladcd", validate="one_to_one")
    geo["support"] = 100 * geo.assessable / geo.lsoas
    geo["hidden_fraction"] = 100 * geo.hidden / geo.high.where(geo.high.gt(0))
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,"axes.linewidth":.5})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 4.25))
    fig.subplots_adjust(left=.016, right=.984, top=.91, bottom=.19, wspace=.10)
    normal = Normalize(0, 100)
    for ax, (variable, title, tag, colours) in zip(axes, [
            ("support", "Neighbourhoods assessable", "a", "viridis"),
            ("hidden_fraction", "Hidden share of high-exposure areas", "b", "magma")]):
        geo.plot(ax=ax, color="#C5C5C5", linewidth=.19, edgecolor="white")
        ok = geo[geo[variable].notna()]
        ok.plot(ax=ax, column=variable, cmap=colours, vmin=0, vmax=100, linewidth=.19, edgecolor="white")
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(tag + "   " + title, fontweight="bold", fontsize=8.6, pad=5)
        cb = fig.colorbar(ScalarMappable(norm=normal, cmap=colours), ax=ax, orientation="horizontal",
                          fraction=.043, pad=.034, aspect=33, ticks=[0,25,50,75,100])
        cb.ax.tick_params(labelsize=7, length=2, width=.55, pad=1.8)
        cb.set_label("Share of all neighbourhoods (%)" if variable=="support" else "Share of high-exposure neighbourhoods (%)",
                     fontsize=7.6, labelpad=1.6)
    if geo.hidden_fraction.isna().any():
        fig.legend(handles=[Patch(facecolor="#C5C5C5", edgecolor="none", label="Local comparison unavailable")],
                   loc="lower left", bbox_to_anchor=(.12,.037), frameon=False, fontsize=7)
    fig.text(.5,.022,"May 2025 ONS boundaries. Contains OS data © Crown copyright and database right 2025.",
             ha="center", fontsize=6, color="#53585D")
    fig.savefig(results / "england-exposure-map.pdf", metadata={"Title":"Exposure and coverage across English local authorities",
                                                              "CreationDate":None, "ModDate":None})
    plt.close(fig)
    return {"endpoint": ENDPOINT, "geography": "ONS May 2025 UK BUC, English LADs", "districts":len(geo),
            "source_sha256":hashlib.sha256(src.read_bytes()).hexdigest()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    args = cli.parse_args()
    print(acquire(args.root))
