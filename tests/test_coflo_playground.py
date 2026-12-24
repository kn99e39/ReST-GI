"""CPU tests of the playground (coflo_playground): camera geometry, pose rules, frame packing, the engine loop and the
HTTP front, all on the numpy stand-in backend. Nothing here needs CUDA or the trained components; the CoFLO backend
itself is checked on a GPU with `python -m coflo_playground --selfcheck`."""

import gzip
import json
import threading
import time
import unittest
import urllib.request
from unittest import mock

import numpy as np

from coflo_playground import camera as CAM
from coflo_playground import rules, tailnet
from coflo_playground.backend_mock import MockBackend
from coflo_playground.engine import Engine, Settings, half_frame, pack_frame, unpack_frame, unpack_patches
from coflo_playground.server import serve

SPHERE = dict(center=[0.9, 0.4, 0.4], radius=0.4)
PANEL = dict(center=[-1.5, 0.3, 1.0], half=[0.6, 0.7])
GEOM = dict(A=dict(c=[-0.05, -0.25, 1.75], h=[0.35, 0.35, 0.35], yaw=0.0),
            B=dict(c=[0.2, 1.45, 0.5], h=[0.22, 0.22, 0.5], yaw=0.349))
LIGHT = [dict(pos=[-0.6, -0.8, 2.4], rgb=[30.0] * 3)]


class Camera(unittest.TestCase):
    def test_projection_inverts_pixel_rays(self):
        cam = dict(origin=[0.4, -6.2, 1.7], target=[0.0, 0.5, 1.2], fov_deg=40.0)
        for up in ("z", "y"):
            c = cam if up == "z" else dict(origin=[0.0, 1.15, 3.3], target=[0.0, 0.45, -0.2], fov_deg=46.0)
            o, f, r, u = CAM.basis(c["origin"], c["target"], up, c["fov_deg"])
            self.assertAlmostEqual(float(np.linalg.norm(f)), 1.0)
            self.assertAlmostEqual(float(f @ r), 0.0)
            self.assertAlmostEqual(float(r @ u), 0.0)
            d = CAM.pixel_directions(c["origin"], c["target"], up, c["fov_deg"], 8)
            for row, col in ((0, 0), (3, 5), (7, 7)):
                x, y, depth = CAM.project(o + 2.5 * d[row, col], c["origin"], c["target"], up, c["fov_deg"])
                self.assertAlmostEqual(x, (col + .5) / 4 - 1)
                self.assertAlmostEqual(y, 1 - (row + .5) / 4)
                self.assertGreater(depth, 0)

    def test_degenerate_pose_raises(self):
        with self.assertRaises(ValueError):
            CAM.basis([0, 0, 1], [0, 0, 2], "z", 40)


class Rules(unittest.TestCase):
    def check(self, **edit):
        g = json.loads(json.dumps(GEOM))
        for k, v in edit.items():
            g[k[0]][k[1:]] = v
        return rules.check_room(g, LIGHT, SPHERE, PANEL)

    def test_admissible_and_rejections(self):
        self.assertEqual(self.check(), (True, ""))
        self.assertIn("leaves the room", self.check(Ac=[1.9, 0.0, 1.75])[1])
        self.assertIn("sphere", self.check(Ac=[0.9, 0.4, 1.0])[1])
        self.assertIn("panel", self.check(Ac=[-1.5, 0.3, 1.0])[1])
        self.assertIn("boxes intersect", self.check(Ac=[0.2, 1.3, 0.6])[1])
        self.assertTrue(self.check(Bc=[0.2, 1.45, 0.5])[0])                 # resting on the floor is admissible
        self.assertIn("floor", self.check(Bc=[0.2, 1.45, 0.4])[1])
        ok, why = rules.check_room(GEOM, [dict(pos=[0.9, 0.4, 0.5])], SPHERE, PANEL)
        self.assertFalse(ok)
        self.assertIn("inside the sphere", why)

    def test_sphere_pose(self):
        at = lambda c: rules.check_room(GEOM, [], dict(SPHERE, center=c), PANEL)
        self.assertTrue(at([0.9, -1.0, 0.4])[0])                            # resting on the floor elsewhere
        self.assertTrue(at([0.9, -1.0, 1.2])[0])
        self.assertIn("floor", at([0.9, -1.0, 0.3])[1])
        self.assertIn("leaves the room", at([1.7, -1.0, 0.4])[1])
        self.assertIn("panel", at([-1.3, 0.3, 1.0])[1])
        self.assertIn("intersects the sphere", at(list(GEOM["B"]["c"]))[1])
        self.assertIn("not finite", at([float("nan"), 0.0, 0.4])[1])


class Frames(unittest.TestCase):
    def test_pack_roundtrip(self):
        img = np.random.default_rng(0).random((6, 6, 3)).astype(np.float32)
        ids = np.arange(36, dtype=np.uint8).reshape(6, 6)
        for with_ids in (ids, None):
            data = pack_frame(dict(frame=3, width=6, height=6, note="x" * 5), img, with_ids)
            header, image, out_ids = unpack_frame(data)
            self.assertEqual(header["frame"], 3)
            self.assertEqual((len(data) - 4 - int.from_bytes(data[:4], "little")), 6 * 6 * 12 + (36 if with_ids is not None else 0))
            self.assertEqual(int.from_bytes(data[:4], "little") % 4, 0)
            np.testing.assert_array_equal(image, img)
            if with_ids is None:
                self.assertIsNone(out_ids)
            else:
                np.testing.assert_array_equal(out_ids, ids)

    def test_half_frame_keeps_ids_and_patches(self):
        rng = np.random.default_rng(0)
        img = rng.random((5, 7, 3)).astype(np.float32)          # odd size: the later blocks are not aligned
        ids = rng.integers(0, 9, (5, 7)).astype(np.uint8)
        patches = rng.integers(-1, 400, (5, 7)).astype(np.int32)
        for i in (ids, None):
            for p in (patches, None):
                data = half_frame(pack_frame(dict(frame=3, width=7, height=5), img, i, p))
                n = int.from_bytes(data[:4], "little")
                header, at = json.loads(data[4:4 + n]), 4 + n
                self.assertEqual((header["image"], header["ids"], header["patches"]), ("f2", i is not None, p is not None))
                np.testing.assert_allclose(np.frombuffer(data, "<f2", 105, at).reshape(5, 7, 3), img, atol=5e-4)
                at += 210
                if i is not None:
                    np.testing.assert_array_equal(np.frombuffer(data, np.uint8, 35, at).reshape(5, 7), i)
                    at += 35
                if p is not None:
                    np.testing.assert_array_equal(np.frombuffer(data, "<i4", 35, at).reshape(5, 7), p)
                    at += 140
                self.assertEqual(len(data), at)


class Channels(unittest.TestCase):
    def test_low_and_high_add_up_to_total(self):
        rng = np.random.default_rng(1)
        direct, low, high = (rng.random((8, 8, 3)).astype(np.float32) for _ in range(3))
        for state, parts in ((np.stack([low, high]), (direct + low, high)),      # state read with an n <= 2 part
                             (high, (direct, high))):                           # state that is all n >= 3
            class Fixed(MockBackend):
                def shade(self, sample):
                    return direct, state, {}

            engine = Engine(Fixed(8), Settings(resolution=8))
            engine._frame(2, "preview")
            engine._frame(2, "accumulate")
            images = {}
            for channel in ("total", "low", "high"):
                engine.settings.update(dict(channel=channel))
                images[channel] = engine._image()
            np.testing.assert_allclose(images["low"], parts[0], rtol=1e-6)
            np.testing.assert_allclose(images["high"], parts[1], rtol=1e-6)
            np.testing.assert_allclose(images["low"] + images["high"], images["total"], rtol=1e-6)
        with self.assertRaises(ValueError):
            Settings().update(dict(channel="direct"))


class Patches(unittest.TestCase):
    def test_sent_only_while_the_view_is_on_and_follow_the_scene(self):
        backend = MockBackend(40)
        calls = []
        compute = backend.patches
        backend.patches = lambda: calls.append(1) or compute()
        engine = Engine(backend, Settings(resolution=40, auto_update=False))
        engine.step()
        self.assertIsNone(unpack_patches(engine.frames.data))
        self.assertEqual(len(calls), 0)
        engine.post(dict(type="settings", values=dict(patch_view="colors")))
        engine._drain()
        spp = engine.spp
        engine.step()
        header, image, ids = unpack_frame(engine.frames.data)
        first = unpack_patches(engine.frames.data)
        np.testing.assert_array_equal(first, compute())
        np.testing.assert_array_equal(ids, backend.ids())           # the older parts of the frame stay where they were
        self.assertEqual(header["settings"]["patch_view"], "colors")
        self.assertGreaterEqual(engine.spp, spp)                    # the image is not restarted
        engine.step()
        self.assertEqual(len(calls), 1)                             # one lookup per scene, camera and size
        cfg = backend.default_config()
        cfg["boxA"]["pos"][0] += 0.4
        engine.post(dict(type="scene", config=cfg))
        engine._drain()
        engine.step()
        moved = unpack_patches(engine.frames.data)
        self.assertEqual(len(calls), 2)
        self.assertTrue((moved != first).any())
        np.testing.assert_array_equal(moved, compute())
        engine.post(dict(type="settings", values=dict(patch_view="edges", resolution=32)))
        engine._drain()
        engine.step()
        self.assertEqual(unpack_patches(engine.frames.data).shape, (32, 32))
        with self.assertRaises(ValueError):
            Settings().update(dict(patch_view="faces"))

    def test_surface_table_covers_the_patches(self):
        backend = MockBackend(48)
        scene, seen = backend.describe(), backend.patches()
        self.assertEqual(sum(n for _, _, n in scene["patch_surfaces"]), scene["patches"])
        self.assertLess(int(seen.max()), scene["patches"])
        ids = backend.ids()
        for k, (_, first, count) in enumerate(scene["patch_surfaces"][:2]):
            on = seen[ids == k]
            self.assertTrue(((on >= first) & (on < first + count)).all())


class Loop(unittest.TestCase):
    def setUp(self):
        self.backend = MockBackend(48, delay_scale=0.2)
        self.engine = Engine(self.backend, Settings(resolution=48, target_spp=8, debounce_ms=30))
        self.thread = threading.Thread(target=self.engine.run, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.engine.post(dict(type="stop"))
        self.thread.join(5)
        self.assertFalse(self.thread.is_alive())

    def wait(self, predicate, timeout=20.0):
        end = time.time() + timeout
        index = 0
        while time.time() < end:
            index, data = self.engine.frames.wait(index, 0.5)
            if data is not None:
                header, image, ids = unpack_frame(data)
                if predicate(header):
                    return header, image
        self.fail(f"no frame met the condition; status {self.engine.status}")

    def test_edit_preview_then_state(self):
        h, image = self.wait(lambda h: h["state"]["present"] and not h["state"]["stale"] and h["spp"] >= 8)
        self.assertEqual(image.shape, (48, 48, 3))
        self.assertGreater(float(image.sum()), 0)
        self.assertIsNone(self.engine.status["error"])
        cfg = self.backend.default_config()
        cfg["boxA"]["pos"][0] += 0.3
        self.engine.post(dict(type="scene", config=cfg, seq=7))
        h, _ = self.wait(lambda h: h["scene_seq"] == 7)
        self.assertEqual(h["geom_version"], 1)
        self.assertTrue(h["state"]["stale"])                    # first frame after the edit reads the previous state
        self.assertTrue(h["state"]["present"])
        self.assertIsNotNone(h["latency"]["edit_to_preview_ms"])
        self.assertAlmostEqual(h["config"]["boxA"]["pos"][0], cfg["boxA"]["pos"][0])
        h, _ = self.wait(lambda h: not h["state"]["stale"])
        self.assertEqual(h["state"]["version"], 1)
        self.assertGreaterEqual(h["latency"]["edit_to_state_ms"], h["latency"]["edit_to_preview_ms"])
        self.assertIn("source", h["timing"]["build"])

    def test_rejected_edit_keeps_configuration(self):
        self.wait(lambda h: h["spp"] > 0)
        cfg = self.backend.default_config()
        cfg["boxA"]["pos"] = [0.9, 0.4, 0.9]                    # inside the sphere
        self.engine.post(dict(type="scene", config=cfg, seq=1))
        h, _ = self.wait(lambda h: h["scene_seq"] == 1)
        self.assertEqual(h["rejected"]["kind"], "scene")
        self.assertEqual(h["geom_version"], 0)
        self.assertEqual(h["config"], self.backend.default_config())

    def test_newer_edit_aborts_build(self):
        self.wait(lambda h: h["state"]["present"] and not h["state"]["stale"])
        self.backend.delay_scale = 6.0                          # a build now takes about a second
        cfg = self.backend.default_config()
        for k in range(1, 4):
            cfg["boxB"]["pos"][0] = 0.2 + 0.1 * k
            self.engine.post(dict(type="scene", config=json.loads(json.dumps(cfg)), seq=k))
            time.sleep(0.4)                                     # past the debounce: a build is running
        h, _ = self.wait(lambda h: h["scene_seq"] == 3 and not h["state"]["stale"])
        self.assertGreaterEqual(h["timing"]["build_aborted"], 1)
        self.assertEqual(h["state"]["version"], h["geom_version"])

    def test_camera_and_settings(self):
        self.wait(lambda h: h["spp"] > 0)
        self.engine.post(dict(type="camera", camera=dict(origin=[3.0, -5.0, 2.0], target=[0.0, 0.5, 1.2], fov_deg=40.0)))
        h, _ = self.wait(lambda h: h["camera"]["origin"][0] == 3.0)
        self.engine.post(dict(type="settings", values=dict(resolution=32, channel="low", preset="low")))
        h, image = self.wait(lambda h: h["width"] == 32 and h["channel"] == "low")
        self.assertEqual(image.shape, (32, 32, 3))
        self.assertEqual((h["settings"]["launches"], h["settings"]["packets"]), (2, 1 << 21))
        self.engine.post(dict(type="settings", values=dict(launches=10 ** 6)))
        h, _ = self.wait(lambda h: h["rejected"] and h["rejected"]["kind"] == "settings")
        self.assertEqual(h["settings"]["launches"], 2)


class Http(unittest.TestCase):
    def test_endpoints(self):
        backend = MockBackend(32, delay_scale=0.1)
        engine = Engine(backend, Settings(resolution=32, target_spp=4, debounce_ms=10))
        thread = threading.Thread(target=engine.run, daemon=True)
        thread.start()
        httpd = serve(engine, "127.0.0.1", 0, names=["Desk.example.ts.net", "desk"])
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            info = json.loads(urllib.request.urlopen(base + "/info", timeout=10).read())
            self.assertEqual(info["scene"]["up"], "z")
            self.assertIn("draft", info["presets"])
            page = urllib.request.urlopen(base + "/", timeout=10).read().decode("utf8")
            self.assertIn("app.js", page)
            for name in ("/math.js", "/app.js"):
                self.assertGreater(len(urllib.request.urlopen(base + name, timeout=10).read()), 1000)
            data = urllib.request.urlopen(base + "/frame?after=0&timeout=10", timeout=20).read()
            header, image, ids = unpack_frame(data)
            self.assertEqual(image.shape, (32, 32, 3))
            self.assertIsNotNone(ids)
            req = urllib.request.Request(base + "/frame?after=0&timeout=10&enc=f2", headers={"Accept-Encoding": "gzip"})
            r = urllib.request.urlopen(req, timeout=20)
            self.assertEqual(r.headers["Content-Encoding"], "gzip")
            raw = gzip.decompress(r.read())
            n = int.from_bytes(raw[:4], "little")
            self.assertEqual(json.loads(raw[4:4 + n])["image"], "f2")
            half = np.frombuffer(raw, "<f2", 32 * 32 * 3, 4 + n)
            self.assertTrue(np.isfinite(half).all() and half.max() > 0)
            np.testing.assert_array_equal(np.frombuffer(raw, np.uint8, 32 * 32, 4 + n + half.nbytes), ids.ravel())
            cfg = info["config"]
            cfg["light0"]["pos"][2] = 2.0
            req = urllib.request.Request(base + "/cmd", json.dumps(dict(type="scene", config=cfg, seq=5)).encode(),
                                         {"Content-Type": "application/json"})
            self.assertTrue(json.loads(urllib.request.urlopen(req, timeout=10).read())["ok"])
            after = header["frame"]
            for _ in range(40):
                r = urllib.request.urlopen(f"{base}/frame?after={after}&timeout=5", timeout=20)
                if r.status != 200:
                    continue
                header, _, _ = unpack_frame(r.read())
                after = header["frame"]
                if header["scene_seq"] == 5:
                    break
            self.assertEqual(header["config"]["light0"]["pos"][2], 2.0)
            status = json.loads(urllib.request.urlopen(base + "/status", timeout=10).read())
            self.assertIn("stage", status)
            bad = urllib.request.Request(base + "/cmd", b'{"type": "nonsense"}', {"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError):
                urllib.request.urlopen(bad, timeout=10)
            for headers in ({"Host": "example.org"}, {"Host": "desk.example.org"}, {"Host": "[bad"},
                            {"Origin": "http://example.org"}):
                with self.assertRaises(urllib.error.HTTPError) as e:
                    urllib.request.urlopen(urllib.request.Request(base + "/info", headers=headers), timeout=10)
                self.assertEqual(e.exception.code, 403)
            named = {"Host": "desk.example.ts.net:8139", "Origin": "http://desk.example.ts.net:8139"}
            self.assertEqual(urllib.request.urlopen(urllib.request.Request(base + "/info", headers=named), timeout=10).status, 200)
        finally:
            engine.post(dict(type="stop"))
            thread.join(5)
            httpd.shutdown()


class Tailnet(unittest.TestCase):
    """The commands given to the Tailscale client; none of them is run."""

    def publish(self, serving):
        calls = []

        def run(*args, **kwargs):
            calls.append(args)
            if args[0] == "status":
                return json.dumps(dict(BackendState="Running", Self=dict(DNSName="desk.example.ts.net.")))
            return json.dumps(serving) if args[1] == "status" else ""

        with mock.patch.object(tailnet, "_run", run):
            return tailnet.publish(8139), calls

    def test_publish(self):
        ours = dict(TCP={"8139": dict(HTTP=True)},
                    Web={"desk.example.ts.net:8139": dict(Handlers={"/": dict(Proxy="http://127.0.0.1:8139")})})
        for serving in ({}, ours):
            url, calls = self.publish(serving)
            self.assertEqual(url, "http://desk.example.ts.net:8139/")
            self.assertIn(("serve", "--bg", "--http=8139", "http://127.0.0.1:8139"), calls)

    def test_foreign_entry_is_left_alone(self):
        with self.assertRaises(RuntimeError):
            self.publish(dict(TCP={"8139": dict(TCPForward="127.0.0.1:22")}))


class Failures(unittest.TestCase):
    def test_failed_build_is_reported_once_and_frames_continue(self):
        calls = []

        class Broken(MockBackend):
            def build(self, *args, **kwargs):
                calls.append(1)
                raise RuntimeError("no checkpoint")

        engine = Engine(Broken(32), Settings(resolution=32, target_spp=4, debounce_ms=0))
        thread = threading.Thread(target=engine.run, daemon=True)
        thread.start()
        try:
            end = time.time() + 10
            while not calls and time.time() < end:
                time.sleep(0.02)
            time.sleep(0.3)
            self.assertEqual(len(calls), 1)
            self.assertIn("no checkpoint", engine.status["error"])
            engine.post(dict(type="camera", camera=dict(origin=[1.0, -5.0, 2.0], target=[0.0, 0.5, 1.2], fov_deg=40.0)))
            index, header = 0, None
            while time.time() < end:
                index, data = engine.frames.wait(index, 0.5)
                if data is not None:
                    header = unpack_frame(data)[0]
                    if header["camera"]["origin"][0] == 1.0 and header["spp"] >= 4:
                        break
            self.assertEqual(header["camera"]["origin"][0], 1.0)
            self.assertEqual(len(calls), 1)                         # not repeated on its own
            self.assertIn("no checkpoint", header["status"]["error"])   # still reported
            engine.post(dict(type="action", name="build"))
            while len(calls) < 2 and time.time() < end:
                time.sleep(0.02)
            self.assertEqual(len(calls), 2)                         # repeated on request
        finally:
            engine.post(dict(type="stop"))
            thread.join(5)


if __name__ == "__main__":
    unittest.main()
