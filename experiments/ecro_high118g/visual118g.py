"""Qualitative review plates from retained radiance, camera and mesh evidence."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analyze118g import ROOT, digest
from diagnose118g import pack

WIDTH = 1240
FRAME = (160, 90)
BMW_VIEWS = (3, 4)
INK, MUTED = "#172b39", "#456071"
BLUE, ORANGE = (70, 171, 240), (255, 153, 74)
COLORS = ("#008a9c", "#b94b16")
HISTORICAL = ROOT / "evaluation/118E"


def label(draw, xy, text, size=20, ink=INK, bold=False):
    font = Path("C:/Windows/Fonts") / ("segoeuib.ttf" if bold else "segoeui.ttf")
    face = ImageFont.truetype(str(font), size) if font.is_file() else ImageFont.load_default(size=size)
    draw.text(xy, text, font=face, fill=ink)


def plate(height, title, subtitle):
    image = Image.new("RGB", (WIDTH, height), "#f4f7f8")
    draw = ImageDraw.Draw(image)
    label(draw, (20, 12), title, 30, bold=True)
    label(draw, (20, 52), subtitle, 18, MUTED)
    return image, draw


def display(a, white, curve=0):
    linear = np.clip(a / white, 0., 1.)
    tone = np.arcsinh(curve * linear) / np.arcsinh(curve) if curve else np.where(
        linear <= .0031308, 12.92 * linear, 1.055 * linear**(1/2.4) - .055)
    return np.rint(255 * tone).astype(np.uint8)


def roi(pixels):
    y, x = np.divmod(pixels.astype(int), FRAME[0])
    w = min(FRAME[0], max(48, int(np.ceil(max(np.ptp(x)+9, (np.ptp(y)+9)*16/9)/16))*16))
    h = w * 9 // 16
    x0 = int(np.clip((x.min()+x.max()-w)//2, 0, FRAME[0]-w))
    y0 = int(np.clip((y.min()+y.max()-h)//2, 0, FRAME[1]-h))
    return x0, y0, x0+w, y0+h


def history(scene, identities):
    name = f"{scene}_candidate_raw_buffers.npz"
    archive = HISTORICAL / name
    expected = json.loads((HISTORICAL / "manifest.json").read_text())["files"][name]
    assert digest(archive) == expected
    camera_file = ROOT / "results/ecro_high118e/stageC69" / scene / "meta.json"
    metadata = json.loads(camera_file.read_text(encoding="utf-8"))
    assert metadata["xml_sha256"] == identities["xml_sha256"]
    assert metadata["cameras_sha256"] == identities["cameras_sha256"]
    matches = {i: metadata["cameras"].index(v) for i, (_, _, v) in enumerate(identities["views"])
               if v in metadata["cameras"]}
    return pack(archive), matches, dict(raw_path=f"evaluation/118E/{name}", raw_sha256=expected,
                                       camera_metadata_sha256=digest(camera_file), pose_matches=matches,
                                       scene_xml_sha256=identities["xml_sha256"])


def paste_frame(canvas, pixels, dest, size, crop=None):
    frame = Image.fromarray(pixels)
    if crop is not None:
        frame = frame.crop(crop)
    canvas.paste(frame.resize(size, Image.Resampling.NEAREST), dest)


def scene_context(out, data, hist, matches, view_labels):
    full = hist["ref_e1"] + hist["ref_e2"] + hist["ref_high"]
    indices = [matches[v] for v in BMW_VIEWS]
    high_white = float(np.quantile(hist["ref_high"][indices], .99))
    full_white = float(np.quantile(full[indices], .99))
    page, draw = plate(477, "BMW27 headlight and reflector in the full frame",
                       "WL118E retained renders at the exact WL118G camera poses. The HIGH crops share one exposure.")
    cols = (20, 350, 641, 932)
    for x, name in zip(cols, ("Physical full frame", "Physical HIGH", "Native HIGH", "WL118E 2 x 2 HIGH")):
        label(draw, (x, 83), name, 21, bold=True)
    for i, v in enumerate(BMW_VIEWS):
        h = matches[v]
        y = 117 + 172*i
        crop = roi(data["bmw_pixel"][(data["bmw_view"] == v) & (data["bmw_region"] == 0)])
        paste_frame(page, display(full[h], full_white), (20, y), (288, 162))
        a, b, c, d = crop
        draw.rectangle((20 + a*1.8, y + b*1.8, 20 + c*1.8-1, y+d*1.8-1), outline="#fbc66f", width=3)
        label(draw, (28, y+5), f"Yaw {view_labels[v]:+} deg", 16, "#ffe8b6", True)
        for x, field in zip(cols[1:], ("ref_high", "native", "candidate")):
            paste_frame(page, display(hist[field][h], high_white), (x, y), (273, 154), crop)
    page.save(out / "bmw_render_context.png", optimize=True)
    return dict(full_reference_display_white=full_white, high_crop_display_white=high_white,
                selected_wl118g_views=BMW_VIEWS)


def overlay(base, values, pixels, crop, size, white, signed=False):
    if base is None:
        bg = np.full((90, 160, 3), [29, 43, 53], dtype=np.uint8)
    else:
        shade = display(base, max(np.quantile(base, .99), 1e-12)).mean(axis=2)
        bg = np.rint(np.array([22, 31, 39]) + .27 * shade[:, :, None]).astype(np.uint8)
    bins = np.bincount(pixels, minlength=FRAME[0]*FRAME[1])
    use = np.flatnonzero(bins)
    tile = Image.fromarray(bg).crop(crop).resize(size, Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(tile)
    if signed:
        sums = np.bincount(pixels, weights=values.sum(1), minlength=len(bins))
        e = sums[use] / bins[use]
        magnitude = np.arcsinh(8 * np.minimum(abs(e)/white, 1.)) / np.arcsinh(8)
        tint = np.where(e[:, None] < 0, BLUE, ORANGE)
        rgb = np.rint((1-magnitude[:, None])*[48., 57., 65.] + magnitude[:, None]*tint).astype(np.uint8)
    else:
        sums = np.array([np.bincount(pixels, weights=c, minlength=len(bins)) for c in values.T]).T
        rgb = display(sums[use]/bins[use, None], white, 16)
    sx, sy = size[0]/(crop[2]-crop[0]), size[1]/(crop[3]-crop[1])
    for p, color in zip(use, rgb):
        v, u = divmod(int(p), FRAME[0])
        x, y = (u+.5-crop[0])*sx, (v+.5-crop[1])*sy
        half = max(2.2, min(sx, sy)*.53)
        draw.rectangle((x-half, y-half, x+half, y+half), fill=tuple(color), outline=(83, 111, 129))
    return tile


def query_arms(data, scene, source, selected):
    key = f"{scene}_source{source}"
    addresses = data[f"{scene}_row"][selected]
    assert (addresses >= 0).all()
    throughput = data[f"{scene}_throughput"][selected][None]
    live, target = data[f"{key}_refs_before_throughput"].mean(0)[:, selected] * throughput
    direct, _, reverse = data[f"{key}_value"].mean(0)[:, addresses] * throughput
    return live, target, reverse, direct, direct-target


def query_plate(out, data, metadata, histories, name, title, subtitle, rows, exposure_groups):
    canvas, draw = plate(135+167*len(rows), title, subtitle)
    cols = [(20 + 242*i, n) for i, n in enumerate(
        ("Live physical", "Bin-mean physical", "Reverse probe", "Direct projection", "Direct minus bin"))]
    for x, n in cols:
        label(draw, (x, 82), n, 21, bold=True)
    cases = []
    for scene, light, view, region, caption in rows:
        chosen = (data[f"{scene}_region"] == region) & (data[f"{scene}_view"] == view)
        px = data[f"{scene}_pixel"][chosen]
        cases.append((scene, view, caption, px, query_arms(data, scene, light, chosen)))
    scales = {}
    for group in set(exposure_groups):
        cohort = [c[-1] for c, g in zip(cases, exposure_groups) if g == group]
        a = float(np.quantile(np.concatenate([c[1].max(1) for c in cohort]), .99))
        b = float(np.quantile(np.concatenate([np.abs(c[-1].sum(1)) for c in cohort]), .98))
        scales[group] = (max(a, 1e-20), max(b, 1e-20))
    info = []
    for i, ((scene, view, caption, px, arms), group) in enumerate(zip(cases, exposure_groups)):
        y = 119 + 167*i
        cam_desc = metadata[scene]["views"][view][1]
        hist, matches = histories.get(scene, (None, {}))
        base = None
        if view in matches:
            j = matches[view]
            base = hist["ref_e1"][j] + hist["ref_e2"][j] + hist["ref_high"][j]
        area = roi(px)
        white, error_white = scales[group]
        for k, (x, _) in enumerate(cols):
            canvas.paste(overlay(base, arms[k], px, area, (222, 125), error_white if k==4 else white, k==4), (x, y))
        label(draw, (20, y+129), f"{caption}  |  {len(px)} query states, {len(np.unique(px))} image pixels", 19)
        info.append(dict(scene=scene, view=view, camera_label=cam_desc, states=len(px), pixels=len(np.unique(px)),
                         crop_xyxy=area, source=rows[i][1], region=rows[i][3], rgb_white=white,
                         signed_rgb_sum_limit=error_white, historical_underlay_index=matches.get(view)))
    ly = 125+167*len(rows)-21
    draw.rectangle((20, ly+3, 33, ly+16), fill=BLUE)
    label(draw, (39, ly), "underestimate", 16)
    draw.rectangle((175, ly+3, 188, ly+16), fill=ORANGE)
    label(draw, (194, ly), "overestimate", 16)
    label(draw, (353, ly), "Outlined cells mark sampled pixels. Background supplies orientation.", 16, MUTED)
    canvas.save(out / name, optimize=True)
    return info


def reflector_mesh():
    path = ROOT / "results/ecro_bmw118b/scene_v2/meshes/lightsReflector__00__HeadlightChrome.ply"
    previous = ROOT / "results/ecro_high118e/bmw/meta.json"
    record = json.loads(previous.read_text(encoding="utf-8"))
    value = digest(path)
    assert value == record["assets"][f"meshes/{path.name}"]
    with path.open("rb") as f:
        header = [line.strip() for line in iter(f.readline, b"end_header\n")]
        assert header[:2] == [b"ply", b"format binary_little_endian 1.0"]
        assert [x for x in header if x.startswith(b"property")] == [
            b"property float x", b"property float y", b"property float z", b"property list uchar int vertex_indices"]
        counts = [int(line.split()[-1]) for line in header if line.startswith(b"element ")]
        vertices = np.fromfile(f, "<f4", count=3*counts[0]).reshape(-1, 3).astype(np.float64)
        faces = np.fromfile(f, dtype=[("count", "u1"), ("vertex", "<i4", (3,))], count=counts[1])
        assert (faces["count"] == 3).all()
    return vertices[faces["vertex"]], record["shapes"].index(path.stem), value


def cut_segments(mesh, axis, value):
    visible = mesh[(mesh[:, :, axis].min(1) <= value) & (mesh[:, :, axis].max(1) >= value)]
    segments = []
    for tri in visible:
        edges = []
        for a, b in zip(tri, np.roll(tri, -1, axis=0)):
            if (a[axis] <= value < b[axis]) or (b[axis] <= value < a[axis]):
                edges.append(a + (b-a)*(value-a[axis])/(b[axis]-a[axis]))
        if len(edges) == 2:
            segments.append(edges)
    return np.asarray(segments)


def mesh_profile(canvas, draw, box, mesh, points, omitted):
    x0, y0, x1, y1 = box
    kept = [k for k in range(3) if k != omitted]
    axes = [kept[0], omitted]
    segments = cut_segments(mesh, kept[1], float(points[0, kept[1]]))[:, :, axes]*1000
    endpoints = points[:, axes] * 1000
    gap = abs(endpoints[1,1]-endpoints[0,1])
    scale = (y1-y0)/max(gap+32, 46)
    center = endpoints.mean(0)

    def to_px(xy):
        return (xy-center)*[scale, -scale]+[(x0+x1)/2, (y0+y1)/2]

    layer = Image.new("RGB", (x1-x0+1, y1-y0+1), "#e4edf0")
    ld = ImageDraw.Draw(layer)
    for seg in to_px(segments)-[x0, y0]:
        ld.line([tuple(x) for x in seg], fill="#8199a6", width=2)
    canvas.paste(layer, (x0, y0))
    places = to_px(endpoints)
    draw.line([tuple(x) for x in places], fill="#243e4b", width=3)
    for key, (x, y), color in zip("AB", places, COLORS):
        draw.ellipse((x-8, y-8, x+8, y+8), fill=color, outline="white", width=2)
        label(draw, (x+14, y-16), key, 21, color, True)
    return tuple("XYZ"[k] for k in axes)


def collision_plate(out, data, raw, hist, matches, view_labels):
    mesh, obj, mesh_hash = reflector_mesh()
    geometry = pack(raw / "bmw/geometry.npz")
    ids = data["bmw_source1_pairs"]
    endpoint = data["bmw_source1_endpoints"].astype(float)
    rgb = endpoint.mean(0)
    values = rgb.sum(2)
    se = endpoint.sum(3).std(axis=0, ddof=1)/2
    fit = np.isin(data["bmw_view"][ids], BMW_VIEWS) & (data["bmw_obs_obj"][ids] == obj)
    fit &= (values.min(axis=0) > 0.) & (np.max(se/np.maximum(values, 1e-30), axis=0) <= .12)
    criteria = (("Nearly equal geometric normals", data["bmw_normal_angle"][ids] < 1),
                ("Separate surface pieces inside the cell", data["bmw_disconnected"][ids]))
    canvas, draw = plate(581, "One 2D address, two physical HIGH responses",
                         "Point-source examples. Each mesh slice passes through both measured locations at the same projected coordinates.")
    info = []
    for i, (title, test) in enumerate(criteria):
        j = int(np.argmax(np.where(fit & test, abs(values[0]-values[1]), -1.)))
        assert fit[j] and test[j]
        q = int(ids[j])
        prims = [int(geometry[k][q]) for k in ("obs_prim", "alt_prim")]
        tri = mesh[prims]
        uv = np.asarray([geometry["obs_uv"][q], geometry["alt_uv"][q]])
        p = tri[:, 0] + np.einsum("ni,nij->nj", uv, tri[:, 1:]-tri[:, :1])
        np.testing.assert_allclose(p[0], data["bmw_position"][q], atol=3e-6, rtol=0)
        omitted = int(np.argmax(abs(p[1]-p[0])))
        kept = [k for k in range(3) if k != omitted]
        np.testing.assert_allclose(p[0, kept], p[1, kept], atol=3e-6, rtol=0)
        gap = 1000*abs(p[1, omitted]-p[0, omitted])
        np.testing.assert_allclose(gap, 1000*data["bmw_depth"][q], atol=.003, rtol=0)
        view = int(data["bmw_view"][q])
        y = 90+246*i
        label(draw, (20, y), title, 23, bold=True)
        h = matches[view]
        frame = hist["ref_e1"][h]+hist["ref_e2"][h]+hist["ref_high"][h]
        paste_frame(canvas, display(frame, np.quantile(frame, .99)), (20, y+38), (284, 160))
        v, u = divmod(int(data["bmw_pixel"][q]), FRAME[0])
        xmark, ymark = 20+(u+.5)*284/160, y+38+(v+.5)*160/90
        draw.ellipse((xmark-9, ymark-9, xmark+9, ymark+9), outline="#fff1b3", width=3)
        label(draw, (20, y+204), f"Yaw {view_labels[view]:+} deg   Pixel ({u}, {v})", 18, MUTED)
        horiz, vert = mesh_profile(canvas, draw, (328, y+38, 822, y+198), mesh, p, omitted)
        label(draw, (328, y+204), f"Mesh section  |  {horiz} horizontal, {vert} vertical (omitted)  |  gap {gap:.1f} mm", 16, MUTED)
        swatches = display(rgb[:, j], rgb[:, j].max())
        for k, color in enumerate(COLORS):
            sy = y+39 + k*75
            label(draw, (849, sy), "A  Camera-hit surface" if k==0 else "B  Other layer, same 2D address", 18, color, True)
            draw.rectangle((849, sy+29, 902, sy+56), fill=tuple(swatches[k]), outline="#617583")
            label(draw, (914, sy+30), f"{values[k,j]:.4g}  ± {se[k,j]:.1g}", 18)
        label(draw, (849, y+204), "Suffix RGB sum before throughput ± one SE", 16, MUTED)
        info.append(dict(query_index=q, view=view, pixel=[u, v], case_title=title,
                         world_positions_m=p.tolist(), omitted_axis=vert, depth_gap_mm=gap,
                         normal_angle_deg=float(data["bmw_normal_angle"][q]), native_slot=int(data["bmw_slot"][q]),
                         primitives=prims, rgb_sum=values[:,j].tolist(), rgb_sum_se=se[:,j].tolist(), rgb=rgb[:,j].tolist()))
    canvas.save(out / "bmw_surface_collisions.png", optimize=True)
    return dict(source=1, reflector_ply_sha256=mesh_hash, examples=info,
                selection="Within the named geometry condition, select the largest RGB-sum contrast among ±8° principal "
                          "pairs with positive values and at most 12% relative SE at each endpoint.")


def render_visuals(raw, out, witness):
    meta = {s: json.loads((raw / s / "identity.json").read_text(encoding="utf-8"))["previous"]
            for s in ("bmw", "lr3", "sharp")}
    bmw, bmw_match, bmw_identity = history("bmw", meta["bmw"])
    lr3, lr3_match, lr3_identity = history("lr3", meta["lr3"])
    labels = {i: v[1] for i, v in enumerate(meta["bmw"]["views"])}
    data = pack(witness)
    histories = {"bmw": (bmw, bmw_match), "lr3": (lr3, lr3_match)}
    result = dict(witness_sha256=digest(witness), historical=dict(bmw=bmw_identity, lr3=lr3_identity),
                  context=scene_context(out, data, bmw, bmw_match, labels))
    for source, name, title in ((0, "native", "BMW27 native light  |  Precision limited"),
                                (1, "point", "BMW27 point light  |  Precision qualified")):
        rows = [("bmw", source, v, 0, f"Independent yaw {labels[v]:+} deg") for v in BMW_VIEWS]
        result[name] = query_plate(out, data, meta, histories, f"bmw_projection_{name}.png", title,
                                   "Event-2 principal-reflector samples under one exposure per light", rows, (0, 0))
    result["collision"] = collision_plate(out, data, raw, bmw, bmw_match, labels)
    result["controls"] = query_plate(out, data, meta, histories, "lr3_sharp_controls.png",
        "LR3 and sharp-panel controls  |  Native light",
        "Independent samples at the sofa and floor, and on the untextured sharp panel",
        [("lr3", 0, 4, 0, "LR3 sofa/cushions, camera 3"), ("lr3", 0, 4, 1, "LR3 floor, camera 3"),
         ("sharp", 0, 3, 0, "Sharp panel, yaw -8 deg")], (0, 0, 1))
    return result
