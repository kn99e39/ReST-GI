"""scout_costmap_tables.py as_it_is.npz small.npz [out.md]: the tables of scout_costmap.py's files (no device is used): the patches of the Dining Room by size, by
material group, by what the camera does on them, by what small=0.04 makes of them and by the kind of their chart: their number, the bytes of their states, the link
leaves and entries they have as receivers and as senders, their share of the flux that the composed state sends and of the image."""

import json
import sys

import numpy as np

NOMINAL = .8 ** 2
SIZES = ((0, 1 / 1024), (1 / 1024, 1 / 256), (1 / 256, 1 / 64), (1 / 64, 1 / 16), (1 / 16, 1 / 4), (1 / 4, 1), (1, 1e9))
KINDS = ("uv", "uv_part", "uv_axis", "geometry", "packed")


def table(title, d, classes, lines):
    """classes: [(name, [NP] bool)]."""
    area, numbers = d["area"], d["numbers"]
    flux, light = d["flux"].sum(1), d["read_light"].sum(1)
    total = dict(n=len(area), area=area.sum(), bytes=4 * numbers.sum(), lr=d["leaves_as_receiver"].sum(), ls=d["leaves_as_sender"].sum(), er=d["as_receiver"].sum(), es=d["as_sender"].sum(), flux=flux.sum(), first=d["first_hits"].sum() + int(d["first_hits_elsewhere"]),
                 reads=float(d["samples"]), light=float(d["state_mean"].sum()))
    lines += ["", f"**{title}**", "", "| class | patches | % of area | state MB (incident + outgoing) | % of state bytes | % of leaves as receiver / sender | % of entries as receiver / sender | entries a patch as receiver / sender | % of the flux sent | % of first hits | % of reads | % of the state's light in the image |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, m in classes:
        if not m.any():
            continue
        p = lambda x, whole: f"{100 * x[m].sum() / whole:.1f}"
        lines.append(f"| {name} | {int(m.sum()):,} | {p(area, total['area'])} | {4 * numbers[:, m].sum() / 1e6:,.0f} | {100 * 4 * numbers[:, m].sum() / total['bytes']:.1f} | {p(d['leaves_as_receiver'], total['lr'])} / {p(d['leaves_as_sender'], total['ls'])} | "
                     f"{p(d['as_receiver'], total['er'])} / {p(d['as_sender'], total['es'])} | {d['as_receiver'][m].mean():,.0f} / {d['as_sender'][m].mean():,.0f} | {p(flux, total['flux'])} | {p(d['first_hits'], total['first'])} | {p(d['reads'], total['reads'])} | "
                     f"{p(light, total['light'])} |")
    lines.append(f"| all | {total['n']:,} | 100 | {total['bytes'] / 1e6:,.0f} | 100 | {total['lr']:,} / {total['ls']:,} leaves | {total['er']:,} entries | {total['er'] / total['n']:,.0f} | 100 | {100 * d['first_hits'].sum() / total['first']:.1f} on the carrier | "
                 f"{100 * d['reads'].sum() / total['reads']:.1f} | {100 * light.sum() / total['light']:.1f} |")


def main():
    exact, small = (np.load(p, allow_pickle=False) for p in sys.argv[1:3])
    lines = []
    for name, d in (("as it is", exact), ("small=0.04", small)):
        P = json.loads(str(d["settings"]))
        area, rel = d["area"], d["area"] / NOMINAL
        parts = json.loads(str(d["parts"]))
        lines += ["", f"### {name}: {len(area):,} patches, {P['entries']:,} entries, {P['leaves']:,} leaves", "",
                  f"Parts of the lobed patches (patches, numbers a node): {', '.join(str(x['patches']) + ' x ' + str(x['numbers']) + (' (direction nodes)' if x['mirror'] else '') for x in parts)}. "
                  f"Image mean {d['image_mean'].mean():.5f}, of it read from the state {d['state_mean'].mean():.5f} ({100 * d['state_mean'].sum() / d['image_mean'].sum():.1f} %)."]
        table("by area (in nominal patch areas, 0.64)", d, [(f"{a:g} .. {b:g}" if b < 1e8 else f"{a:g} and more", (rel >= a) & (rel < b)) for a, b in SIZES], lines)
        made = small["flat"] & ~exact["flat"]
        table("by what small=0.04 makes of the patch", d, [("flat as it is", exact["flat"]), ("made flat by small=0.04", made), ("lobed in both", ~small["flat"])], lines)
        table("by the form of the patch's state here", d, [("flat (flux alone)", d["operator"] == 0), ("columns", d["operator"] == 1), ("direction nodes (a lobe narrower than a bin)", d["operator"] == 2)], lines)
        table("by what the camera does on the patch", d, [("reads the state", ~d["unread"]), ("continues its path (chain surface)", d["unread"])], lines)
        table("by material group (the BSDF of the surface)", d, [(str(g), d["group"] == k) for k, g in sorted(enumerate(d["groups"]), key=lambda x: -(area[d["group"] == x[0]].sum()))], lines)
        table("by the kind of chart in the atlas", d, [("analytic rectangle", d["chart_kind"] < 0)] + [(k, d["chart_kind"] == i) for i, k in enumerate(KINDS)], lines)
        table("by the smallest patches that hold 4 % of the area", d, [("among them", d["smallest"]), ("not", ~d["smallest"])], lines)
        pairs = d["pairs"]
        lines += ["", "**the coupling's kernel by the kinds of an entry's patches** (F flat, C columns, M direction nodes; receiver <- sender; one coupling over these entries alone, median of three)", "",
                  "| receiver <- sender | entries | % | kernel ms | ms a million entries | whole coupling on them, ms |", "| --- | --- | --- | --- | --- | --- |"]
        for k, (n, a, b) in enumerate(pairs):
            if n:
                lines.append(f"| {'FCM'[k // 3]} <- {'FCM'[k % 3]} | {int(n):,} | {100 * n / pairs[:, 0].sum():.1f} | {a:.2f} | {1e6 * a / n:.2f} | {b:.1f} |")
        lines.append(f"| all | {int(pairs[:, 0].sum()):,} | 100 | {d['all_entries_ms'][0]:.2f} | {1e6 * d['all_entries_ms'][0] / pairs[:, 0].sum():.2f} | {d['all_entries_ms'][1]:.1f} |")
        rl, sl = d["receiver_levels"].sum(1), d["sender_levels"].sum(1)
        lines += ["", "Entries by the level of their cells (a cell of level l is 4^-l of its patch): receiver cells " + ", ".join(f"l{l}: {100 * x / rl.sum():.1f} %" for l, x in enumerate(rl) if x)
                  + "; sender cells " + ", ".join(f"l{l}: {100 * x / sl.sum():.1f} %" for l, x in enumerate(sl) if x) + "."]
    # the surfaces with the most patches a unit of area
    d = exact
    charts = json.loads(str(d["charts"]))
    lines += ["", "### The surfaces, by patches", "", "| surface | material | area | charts | patches | patches under 1/64 of a nominal one | median patch area (nominal = 1) | entries as receiver | % of first hits |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    first = d["first_hits"].sum() + int(d["first_hits_elsewhere"])
    rows = []
    for i, name in enumerate(d["names"]):
        m = d["surface"] == i
        if m.any():
            rows.append((int(m.sum()), f"| {name} | {str(d['groups'][d['group'][m][0]]).split(':')[-1]} | {d['area'][m].sum():.2f} | {charts.get(str(name), {}).get('charts', 1)} | {int(m.sum())} | {int((d['area'][m] < NOMINAL / 64).sum())} | "
                         f"{np.median(d['area'][m]) / NOMINAL:.4f} | {int(d['as_receiver'][m].sum()):,} | {100 * d['first_hits'][m].sum() / first:.2f} |"))
    lines += [text for _, text in sorted(rows, key=lambda x: -x[0])]
    text = "\n".join(lines)
    print(text)
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w", encoding="utf8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
