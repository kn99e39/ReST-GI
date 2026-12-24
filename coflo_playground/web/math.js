// Camera and drag geometry of the viewport (pure functions; the same conventions as coflo_playground/camera.py).
// Image coordinates x, y in [-1, 1], x to the right, y up; a ray has direction forward + x right + y up.
(function (root) {
  "use strict";
  const UP = { x: [1, 0, 0], y: [0, 1, 0], z: [0, 0, 1] };
  // two horizontal axes per up axis, right-handed with it: h1 x h2 = up
  const HORIZONTAL = { z: [[1, 0, 0], [0, 1, 0]], y: [[0, 0, 1], [1, 0, 0]], x: [[0, 1, 0], [0, 0, 1]] };
  const AXIS_INDEX = { x: 0, y: 1, z: 2 };

  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = (a) => Math.sqrt(dot(a, a));
  const normalize = (a) => mul(a, 1 / norm(a));

  function basis(camera, up) {
    const o = camera.origin.slice();
    const f = normalize(sub(camera.target, o));
    const r = normalize(cross(f, UP[up]));
    const u = cross(r, f);
    const s = Math.tan((camera.fov_deg * Math.PI) / 360);
    return { o, f, r: mul(r, s), u: mul(u, s), s };
  }

  function project(p, b) {
    const v = sub(p, b.o);
    const depth = dot(v, b.f);
    if (depth <= 1e-9) return null;
    return { x: dot(v, b.r) / (dot(b.r, b.r) * depth), y: dot(v, b.u) / (dot(b.u, b.u) * depth), depth };
  }

  function pixelRay(b, x, y) {
    return { o: b.o, d: normalize(add(b.f, add(mul(b.r, x), mul(b.u, y)))) };
  }

  function intersectPlane(ray, point, normal) {
    const denom = dot(ray.d, normal);
    if (Math.abs(denom) < 1e-9) return null;
    const t = dot(sub(point, ray.o), normal) / denom;
    if (t <= 1e-9) return null;
    return add(ray.o, mul(ray.d, t));
  }

  // Orbit parameters of a camera around its target: azimuth in the horizontal plane, elevation toward up, distance.
  function toOrbit(camera, up) {
    const v = sub(camera.origin, camera.target);
    const dist = norm(v);
    const [h1, h2] = HORIZONTAL[up];
    return { az: Math.atan2(dot(v, h2), dot(v, h1)), el: Math.asin(Math.max(-1, Math.min(1, dot(v, UP[up]) / dist))), dist };
  }

  function fromOrbit(target, orbit, up) {
    const [h1, h2] = HORIZONTAL[up];
    const c = Math.cos(orbit.el);
    const dir = add(add(mul(h1, c * Math.cos(orbit.az)), mul(h2, c * Math.sin(orbit.az))), mul(UP[up], Math.sin(orbit.el)));
    return add(target, mul(dir, orbit.dist));
  }

  // Corners of a box rotated by yaw about the up axis (yaw 0: its axes are h1, h2, up). half = extents along them.
  function boxCorners(pos, half, yaw, up) {
    const [h1, h2] = HORIZONTAL[up];
    const c = Math.cos(yaw), s = Math.sin(yaw);
    const a0 = add(mul(h1, c), mul(h2, s));
    const a1 = add(mul(h1, -s), mul(h2, c));
    const a2 = UP[up];
    const out = [];
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) {
      out.push(add(pos, add(add(mul(a0, sx * half[0]), mul(a1, sy * half[1])), mul(a2, sz * half[2]))));
    }
    return out;
  }
  // corner index = 4 * (sx > 0) + 2 * (sy > 0) + (sz > 0); edges join corners that differ in one sign
  const BOX_EDGES = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];

  // Point under the pointer on the horizontal plane through `anchor`. Null when the ray is close to that plane
  // (within about 3 degrees), where the intersection runs away.
  function dragHorizontal(ray, anchor, up) {
    if (Math.abs(dot(ray.d, UP[up])) < 0.05) return null;
    return intersectPlane(ray, anchor, UP[up]);
  }

  // Whether the plane intersection is well conditioned for this ray (it leaves the horizontal by more than ~17 degrees).
  function steep(ray, up) {
    return Math.abs(dot(ray.d, UP[up])) > 0.3;
  }

  // Horizontal move for a pointer shift (dx, dy) in image coordinates when the view is too flat for the plane
  // intersection: dx moves along the camera's right, dy along its horizontal forward (pointer up = away), both by
  // the world size of that shift at the object's depth.
  function dragScreen(b, start, dx, dy, up) {
    const u = UP[up];
    const flat = (v) => sub(v, mul(u, dot(v, u)));
    const right = normalize(flat(b.r));
    let fwd = flat(b.f);
    if (norm(fwd) < 1e-6) fwd = flat(b.u);
    fwd = normalize(fwd);
    const k = Math.max(dot(sub(start, b.o), b.f), 1e-3) * b.s;
    return add(start, add(mul(right, dx * k), mul(fwd, dy * k)));
  }

  // Height (coordinate along up) under the pointer on the camera-facing vertical plane through `anchor`.
  function dragVertical(ray, anchor, up, b) {
    const u = UP[up];
    let n = sub(b.f, mul(u, dot(b.f, u)));
    if (norm(n) < 1e-6) return null;
    n = normalize(n);
    const hit = intersectPlane(ray, anchor, n);
    return hit ? dot(hit, u) : null;
  }

  function clampPosition(pos, bounds) {
    return pos.map((v, i) => Math.max(bounds.min[i], Math.min(bounds.max[i], v)));
  }

  function srgb(x) {
    if (!(x > 0)) return 0;
    if (x >= 1) return 1;
    return x <= 0.0031308 ? 12.92 * x : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
  }

  // Linear RGB float image -> RGBA bytes. exposure in stops; filmic: x / (1 + x) before the sRGB curve.
  function tonemap(src, dst, exposure, filmic) {
    const k = Math.pow(2, exposure);
    const n = src.length / 3;
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 3; c++) {
        let v = src[3 * i + c] * k;
        if (!(v > 0)) v = 0;
        if (filmic) v = v / (1 + v);
        dst[4 * i + c] = Math.round(255 * srgb(v));
      }
      dst[4 * i + 3] = 255;
    }
  }

  // sRGB bytes of a patch: hue steps by the golden ratio and three lightness levels, so that neighbouring indices differ.
  function patchColor(k) {
    const h = ((k * 0.6180339887498949) % 1) * 6, l = [0.62, 0.74, 0.5][k % 3];
    const c = (1 - Math.abs(2 * l - 1)) * 0.62, x = c * (1 - Math.abs((h % 2) - 1)), m = l - c / 2;
    const rgb = [[c, x, 0], [x, c, 0], [0, c, x], [0, x, c], [x, 0, c], [c, 0, x]][Math.floor(h) % 6];
    return rgb.map((v) => Math.round(255 * (v + m)));
  }

  // Patch view drawn into the RGBA bytes: 'colors' fills every patch and darkens its border, 'edges' draws only the
  // borders on what is there (black on bright pixels, white on dark ones). A border pixel is one whose right or lower
  // neighbour belongs to another patch. Pixels without a patch (index < 0) are grey in 'colors'.
  function drawPatches(patches, dst, w, h, mode) {
    const cache = new Map();
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x, k = patches[i];
        const border = (x + 1 < w && patches[i + 1] !== k) || (y + 1 < h && patches[i + w] !== k);
        let c = null;
        if (mode === "colors") {
          if (border) c = [16, 18, 22];
          else if (k < 0) c = [90, 90, 90];
          else { c = cache.get(k); if (!c) { c = patchColor(k); cache.set(k, c); } }
        } else if (border) {
          const lum = 0.2126 * dst[4 * i] + 0.7152 * dst[4 * i + 1] + 0.0722 * dst[4 * i + 2];
          c = lum > 110 ? [0, 0, 0] : [255, 255, 255];
        }
        if (c) { dst[4 * i] = c[0]; dst[4 * i + 1] = c[1]; dst[4 * i + 2] = c[2]; dst[4 * i + 3] = 255; }
      }
    }
  }

  // "cushion 17 / 106 (patch 40)" for a carrier patch index; surfaces: [[id, first patch, count], ...]
  function patchName(k, surfaces) {
    if (!(k >= 0)) return "no patch";
    for (const [id, first, count] of surfaces || []) {
      if (k >= first && k < first + count) return `${id} ${k - first + 1} / ${count} (patch ${k})`;
    }
    return `patch ${k}`;
  }

  // Exposure (stops) that maps the given luminance percentile of the image to `level`.
  function autoExposure(src, percentile, level) {
    const n = src.length / 3;
    const stride = Math.max(1, Math.floor(n / 16384));
    const lum = [];
    for (let i = 0; i < n; i += stride) {
      const y = 0.2126 * src[3 * i] + 0.7152 * src[3 * i + 1] + 0.0722 * src[3 * i + 2];
      if (y > 0 && isFinite(y)) lum.push(y);
    }
    if (lum.length < 16) return 0;
    lum.sort((a, b) => a - b);
    const v = lum[Math.min(lum.length - 1, Math.floor(percentile * lum.length))];
    return Math.log2(level / v);
  }

  const api = { UP, HORIZONTAL, AXIS_INDEX, add, sub, mul, dot, cross, norm, normalize, basis, project, pixelRay,
    intersectPlane, toOrbit, fromOrbit, boxCorners, BOX_EDGES, dragHorizontal, dragVertical, dragScreen, steep, clampPosition, srgb,
    tonemap, autoExposure, patchColor, drawPatches, patchName };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.PG = api;
})(typeof window !== "undefined" ? window : globalThis);
