"""Interactive loop of the playground: one worker thread owns the backend (and with it the GPU); other threads only
post commands and wait for frames.

Order of work in every step, most urgent first:

  1. apply the newest pending commands (scene edit, camera, settings); older ones of the same kind are dropped
  2. no image yet for the current scene and camera  -> preview frame (few samples, resident state read as it is)
  3. resident state does not belong to the current scene (stale) and no edit arrived for `debounce_ms`
                                                    -> state build; a newer scene edit aborts it between its stages
  4. image below `target_spp`                       -> one more accumulation frame
  5. `refine_rounds` left                           -> one more state round, averaged in (aborted by any command)
  6. nothing to do                                  -> wait for a command

A backend (backend_coflo.CofloBackend, backend_mock.MockBackend) provides:

  describe()            static scene description for the client
  config()              current scene configuration {object id: {"pos": [x, y, z], "yaw": rad}}
  default_config(), default_camera()
  validate(config)      (ok, reason)
  apply_scene(config)   -> {stage: ms}
  set_camera(camera), camera(), set_resolution(res)
  ids()                 uint8 [res, res]: index of the movable object seen by each pixel (255: none)
  patches()             int32 [res, res]: index of the carrier patch seen by each pixel (-1: none); asked for only
                        while a patch view is on
  trace(spp, seed)      -> (sample, {stage: ms})           camera-side pass, keeps the records the state is read at.
                        A backend with ``sequenced = True`` also takes sequence=(key, samples so far): the frames
                        that are added to one image share stratified sample sequences. Times that are not known
                        yet, because the device is still at work, are told by shade()
  shade(sample)         -> (direct [res, res, 3], state or None, {stage: ms}); direct is the camera-side physical
                        part (emitters and n = 1; with the second-hit readout also n = 2). state is what was read
                        from the resident state: [res, res, 3] when all of it is of the orders the state owns
                        (n >= 2; second hit: n >= 3), or [2, res, res, 3] = (its part of the camera's orders, its
                        part of the state's orders) where the state itself is the camera-side response (a medium
                        boundary)
  has_state()
  build(settings, seed, round_index, abort, progress) -> {stage: ms}; abort() -> bool is polled between stages and
                        Aborted is raised when it returns True; round_index > 0 averages into the resident state
  drop_state()
  memory()              {name: bytes or text}
"""

import dataclasses
import json
import queue
import struct
import threading
import time
import traceback

import numpy as np

PRESETS = {
    "draft": dict(launches=1, packets=1 << 20),
    "low": dict(launches=2, packets=1 << 21),
    "medium": dict(launches=8, packets=1 << 22),
    "phase_d": dict(launches=32, packets=1 << 22),
}


CHANNELS = ("total", "low", "high")
PATCH_VIEWS = ("off", "edges", "colors")
CHOICES = dict(channel=CHANNELS, patch_view=PATCH_VIEWS)


def _orders(state):
    """A backend's state image as [2, res, res, 3] = (part of the camera's orders, part of the state's orders)."""
    if state is None:
        return None
    state = np.asarray(state)
    return state if state.ndim == 4 else np.stack([np.zeros_like(state), state])


class Aborted(Exception):
    """A state build stopped between two of its stages because newer work arrived."""


@dataclasses.dataclass
class Settings:
    launches: int = 1               # light-side launches per sampled coupling pass
    packets: int = 1 << 20          # packets per launch
    relation_rays: int = 4096       # rays per patch of the generator's patch relations (Phase C / D: 4096)
    spatial_per_node: int = 64      # samples per incident node of the spatial weights (Phase D: 64)
    preview_spp: int = 2            # camera samples of the first frame after a change
    spp_step: int = 4               # camera samples added per accumulation frame
    target_spp: int = 64            # accumulation stops here
    auto_update: bool = True        # rebuild the state when it is stale
    debounce_ms: int = 200          # quiet time after the last scene edit before a state build starts
    refine_rounds: int = 0          # further state rounds (new seeds) averaged in while idle
    channel: str = "total"          # total | low (the camera's orders: emitters and n = 1; second-hit readout:
                                    # and n = 2) | high (the state's orders)
    patch_view: str = "off"         # off | edges (patch borders over the image) | colors (one colour per patch)
    resolution: int = 256

    def update(self, values):
        """Applies a dict of changes and returns the set of changed field names. A bad value raises ValueError and
        nothing is applied. Names that are not settings are ignored."""
        if "preset" in values:
            if values["preset"] not in PRESETS:
                raise ValueError(f"unknown preset {values['preset']!r}")
            values = dict(values, **PRESETS[values["preset"]])
        new = {}
        for f in dataclasses.fields(self):
            if f.name not in values:
                continue
            try:
                v = type(getattr(self, f.name))(values[f.name])
            except (TypeError, ValueError):
                raise ValueError(f"{f.name}: bad value {values[f.name]!r}") from None
            if isinstance(v, int) and not isinstance(v, bool):
                lo, hi = LIMITS[f.name]
                if not lo <= v <= hi:
                    raise ValueError(f"{f.name} = {v} outside [{lo}, {hi}]")
            if f.name in CHOICES and v not in CHOICES[f.name]:
                raise ValueError(f"{f.name} {v!r}")
            new[f.name] = v
        changed = {k for k, v in new.items() if v != getattr(self, k)}
        for k in changed:
            setattr(self, k, new[k])
        return changed


LIMITS = dict(launches=(1, 64), packets=(1 << 14, 1 << 23), relation_rays=(64, 16384), spatial_per_node=(4, 256),
              preview_spp=(1, 16), spp_step=(1, 16), target_spp=(1, 4096), debounce_ms=(0, 5000), refine_rounds=(0, 256),
              resolution=(32, 1024))
STATE_SETTINGS = {"launches", "packets", "relation_rays", "spatial_per_node"}


class FrameStore:
    """Latest packed frame; waiters block until a newer one exists."""

    def __init__(self):
        self.cond = threading.Condition()
        self.index, self.data = 0, None

    def put(self, data, index):
        with self.cond:
            self.index, self.data = index, data
            self.cond.notify_all()

    def wait(self, after, timeout):
        with self.cond:
            if self.index <= after:
                self.cond.wait(timeout)
            return (self.index, self.data) if self.index > after else (after, None)


def pack_frame(header, image, ids=None, patches=None):
    """[u32 header bytes][header JSON, padded to 4 bytes][float32 RGB, h * w * 3][uint8 ids, h * w (optional)]
    [int32 patch indices, h * w (optional)]."""
    h = dict(header, ids=ids is not None, patches=patches is not None)
    text = json.dumps(h, separators=(",", ":"), default=_json).encode("utf8")
    text += b" " * (-len(text) % 4)
    parts = [struct.pack("<I", len(text)), text, np.ascontiguousarray(image, dtype="<f4").tobytes()]
    if ids is not None:
        parts.append(np.ascontiguousarray(ids, dtype=np.uint8).tobytes())
    if patches is not None:
        parts.append(np.ascontiguousarray(patches, dtype="<i4").tobytes())
    return b"".join(parts)


def half_frame(data):
    """The same frame with the image in float16 (header field "image": "f2"), for transport to the browser."""
    header, image, ids = unpack_frame(data)
    text = json.dumps(dict(header, image="f2"), separators=(",", ":")).encode("utf8")
    text += b" " * (-len(text) % 4)
    parts = [struct.pack("<I", len(text)), text, np.clip(image, -65504, 65504).astype("<f2").tobytes()]
    if ids is not None:
        parts.append(ids.tobytes())
    patches = unpack_patches(data)
    if patches is not None:
        parts.append(patches.tobytes())
    return b"".join(parts)


def unpack_frame(data):
    """Inverse of pack_frame: (header, image [h, w, 3] float32, ids [h, w] uint8 or None)."""
    n = struct.unpack_from("<I", data, 0)[0]
    header = json.loads(data[4:4 + n].decode("utf8"))
    h, w = header["height"], header["width"]
    image = np.frombuffer(data, "<f4", h * w * 3, 4 + n).reshape(h, w, 3)
    ids = np.frombuffer(data, np.uint8, h * w, 4 + n + h * w * 12).reshape(h, w) if header["ids"] else None
    return header, image, ids


def unpack_patches(data):
    """The patch indices of a packed frame: [h, w] int32, or None."""
    n = struct.unpack_from("<I", data, 0)[0]
    header = json.loads(data[4:4 + n].decode("utf8"))
    h, w = header["height"], header["width"]
    if not header["patches"]:
        return None
    return np.frombuffer(data, "<i4", h * w, 4 + n + h * w * (13 if header["ids"] else 12)).reshape(h, w)


def _json(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


class Engine:
    def __init__(self, backend, settings=None, clock=time.perf_counter):
        self.backend = backend
        self.settings = settings or Settings()
        self.clock = clock
        self.inbox = queue.Queue()
        self.frames = FrameStore()
        self.stop = False
        self.status = dict(stage="starting", detail="", error=None, trace=None)   # replaced as a whole; read by other threads
        self._error = None              # (what was running, message, traceback) of the last failure still in force
        self._doing = "command"
        # pending commands (worker thread only)
        self._scene = self._camera = None
        self._settings = {}
        self._actions = []
        # scene / state bookkeeping
        self.geom_version = 0           # increments with every applied scene edit
        self.state_version = None       # geom_version the resident state was built for
        self.state_rounds = 0
        self.state_budget = None
        self.build_seed = 139100
        self.frame_seed = 1
        self._sequence = 1
        self.frame_index = 0
        self.last_edit = 0.0            # clock time the last scene edit was applied
        self.rejected = None
        self.scene_seq = None           # client sequence number of the newest scene command that was processed
        self.timing = dict(apply={}, frame={}, build={}, build_aborted=0)
        self.latency = dict(edit_to_preview_ms=None, edit_to_state_ms=None)
        self._edit_received = None      # clock time the newest applied scene edit was received
        self._preview_due = False       # the next published frame is the first one after a scene edit
        self._state_due = False         # the next finished state build is the first one after a scene edit
        self._ids_dirty = True          # the pixel maps (object ids, patches) belong to an older scene, camera or size
        self._ids = self._patches = None
        self._failed = None             # _build_key() of a build that raised
        self._reset_image()
        self._sample = None

    # ------------------------------------------------------------------------------------- other threads
    def post(self, command):
        """command: {"type": "scene" | "camera" | "settings" | "action", ...}; returns at once."""
        self.inbox.put(dict(command, received=self.clock()))

    def info(self):
        return dict(scene=self.backend.describe(), settings=dataclasses.asdict(self.settings), presets=PRESETS,
                    limits=LIMITS, camera=self.backend.default_camera(), config=self.backend.default_config())

    # ------------------------------------------------------------------------------------- worker thread
    def run(self):
        self._set_status("ready")
        while not self.stop:
            if not self._has_work():
                if self.status["stage"] not in ("idle", "error"):
                    self._set_status("idle")
                self._drain(block=True)
            else:
                self._drain()
            if self.stop:
                break
            try:
                self.step()
            except Aborted:
                pass
            except Exception as e:                       # keep serving: report and wait for the next command
                self._error = (self._doing, f"{self._doing} failed: {type(e).__name__}: {e}", traceback.format_exc())
                self._set_status("error")
                print(self._error[2], flush=True)
                try:
                    self._publish()
                except Exception:
                    pass
                while not self._drain(block=True):   # retry only after the next command
                    pass

    def _set_status(self, stage, detail=""):
        """The last failure stays in the status until the same kind of work succeeds again."""
        e = self._error
        self.status = dict(stage=stage, detail=detail, error=e and e[1], trace=e and e[2])

    def _succeeded(self, kind):
        if self._error and self._error[0] == kind:
            self._error = None

    def _drain(self, block=False, timeout=1.0):
        """Moves queued commands into the pending slots (newest of each kind wins). Returns the kinds received."""
        kinds = set()
        while True:
            try:
                c = self.inbox.get(block and not kinds, timeout) if block else self.inbox.get_nowait()
            except queue.Empty:
                break
            k = c.get("type")
            kinds.add(k)
            if k == "scene":
                self._scene = c
            elif k == "camera":
                self._camera = c
            elif k == "settings":
                self._settings.update(c.get("values", {}))
            elif k == "action":
                self._actions.append(c)
            elif k == "stop":
                self.stop = True
        return kinds

    def _pending(self):
        return bool(self._scene or self._camera or self._settings or self._actions)

    def _stale(self):
        return self.state_version != self.geom_version

    def _build_key(self):
        s = self.settings
        return (self.geom_version, s.launches, s.packets, s.relation_rays, s.spatial_per_node)

    def _build_due(self):
        """A build that failed is not repeated on its own for the same scene and budget (only on request)."""
        s = self.settings
        return (self._stale() or not self.backend.has_state()) and s.auto_update and self._failed != self._build_key()

    def _has_work(self):
        if self._pending() or self.spp == 0:
            return True
        if self._build_due() or self._force_build:
            return True
        if self._acc_spp() < self.settings.target_spp:
            return True
        return not self._stale() and self.backend.has_state() and self.state_rounds < 1 + self.settings.refine_rounds

    def _acc_spp(self):
        """Samples accumulated in the displayed image (the state image restarts whenever the state changes)."""
        return min(self.spp, self.state_spp) if self.backend.has_state() else self.spp

    def _reset_image(self, state_only=False):
        if not state_only:
            self.direct, self.spp = None, 0
        self.state, self.state_spp = None, 0

    _force_build = False

    def step(self):
        s = self.settings
        self._doing = "command"
        # 1. pending commands
        for a in self._actions:
            name = a.get("name")
            if name == "build":
                self._force_build = True
            elif name == "reset_scene":
                self._scene = dict(type="scene", config=self.backend.default_config(), received=a["received"])
            elif name == "reset_camera":
                self._camera = dict(type="camera", camera=self.backend.default_camera())
            elif name == "drop_state":
                self.backend.drop_state()
                self.state_version, self.state_rounds = None, 0
                self._reset_image(state_only=True)
        self._actions = []
        if self._settings:
            values, self._settings = self._settings, {}
            try:
                changed = s.update(values)
                if self.rejected and self.rejected["kind"] == "settings":
                    self.rejected = None
            except ValueError as e:
                changed = set()
                self.rejected = dict(kind="settings", reason=str(e))
            if (self.rejected or changed & {"channel", "patch_view"}) and self.spp and "resolution" not in changed:
                self._publish()                      # a rejection or another channel shows without a new sample
            if "resolution" in changed:
                self.backend.set_resolution(s.resolution)
                self._reset_image()
                self._ids_dirty = True
            if changed & STATE_SETTINGS and self.backend.has_state():
                self.state_version = None            # the resident state was built with another budget: rebuild
        if self._scene:
            c, self._scene = self._scene, None
            self.scene_seq = c.get("seq", self.scene_seq)
            ok, reason = self.backend.validate(c["config"])
            if ok:
                t0 = self.clock()
                stages = self.backend.apply_scene(c["config"])
                self.timing["apply"] = dict(stages, total=_ms(self.clock() - t0))
                self.geom_version += 1
                self.last_edit = self.clock()
                self._edit_received = c.get("received", self.last_edit)
                self._preview_due = self._state_due = True
                self.rejected = None
                self._reset_image()
                self._ids_dirty = True
            else:
                self.rejected = dict(kind="scene", reason=reason, config=c["config"])
                if self.spp:
                    self._publish()                  # the client sees the rejection and the configuration in force
        if self._camera:
            c, self._camera = self._camera, None
            try:
                self.backend.set_camera(c["camera"])
                self._reset_image()
                self._ids_dirty = True
            except ValueError as e:
                self.rejected = dict(kind="camera", reason=str(e))
        # 2. preview
        if self.spp == 0:
            self._frame(s.preview_spp, "preview")
            return
        # 3. state build
        if self._force_build or self._build_due():
            wait = s.debounce_ms / 1000 - (self.clock() - self.last_edit)
            if self._force_build or wait <= 0:
                self._build(0)
                return
            if self._acc_spp() >= s.target_spp:      # nothing else to do until the build is due
                self._drain(block=True, timeout=wait)
                return
        # 4. accumulation
        if self._acc_spp() < s.target_spp:
            self._frame(min(s.spp_step, s.target_spp - self._acc_spp()), "accumulate")
            return
        # 5. further state rounds
        if not self._stale() and self.backend.has_state() and self.state_rounds < 1 + s.refine_rounds:
            self._build(self.state_rounds)

    # ------------------------------------------------------------------------------------- frames
    def _frame(self, spp, kind):
        t0 = self.clock()
        self._doing = "frame"
        self._set_status("frame", kind)
        self.frame_seed += 1
        if self.spp == 0:
            self._sequence = self.frame_seed        # the frames added to one image share stratified sample sequences
        more = dict(sequence=(self._sequence, self.spp)) if getattr(self.backend, "sequenced", False) else {}
        sample, t_trace = self.backend.trace(spp, self.frame_seed, **more)
        direct, state, t_shade = self.backend.shade(sample)
        state = _orders(state)
        self._sample = (sample, spp)
        self.direct = direct * spp if self.direct is None else self.direct + direct * spp
        self.spp += spp
        if state is not None:
            self.state = state * spp if self.state is None else self.state + state * spp
            self.state_spp += spp
        self.timing["frame"] = dict(kind=kind, spp=spp, **t_trace, **t_shade)
        self._succeeded("frame")
        self._publish(t0)

    def _reshade(self):
        """After a state change: the state image restarts from the newest camera sample."""
        self._reset_image(state_only=True)
        if self._sample is None or self.spp == 0:
            return
        sample, spp = self._sample
        state = _orders(self.backend.shade(sample)[1])
        if state is not None:
            self.state, self.state_spp = state * spp, spp

    def _image(self):
        res = self.settings.resolution
        out = np.zeros((res, res, 3), np.float32)
        low, high = (self.settings.channel in ("total", c) for c in ("low", "high"))
        if low and self.direct is not None and self.direct.shape[0] == res:
            out += (self.direct / max(self.spp, 1)).astype(np.float32)
        if self.state is not None and self.state.shape[1] == res:
            for on, part in ((low, self.state[0]), (high, self.state[1])):
                if on:
                    out += (part / max(self.state_spp, 1)).astype(np.float32)
        return out

    def _publish(self, t0=None):
        now = self.clock()
        if self._preview_due and self._edit_received is not None and self.spp > 0:
            self.latency["edit_to_preview_ms"] = _ms(now - self._edit_received)
            self._preview_due = False
        if t0 is not None:
            self.timing["frame"]["total"] = _ms(now - t0)
        if self._ids_dirty or self._ids is None:     # sent with every frame: a client only ever sees the newest one
            self._ids, self._patches = self.backend.ids(), None
            self._ids_dirty = False
        patches = None
        if self.settings.patch_view != "off":
            if self._patches is None:
                self._patches = self.backend.patches()
            patches = self._patches
        s = self.settings
        self.frame_index += 1
        header = dict(
            frame=self.frame_index, width=s.resolution, height=s.resolution, spp=self.spp, state_spp=self.state_spp,
            channel=s.channel, geom_version=self.geom_version,
            state=dict(present=self.backend.has_state(), stale=self._stale(), version=self.state_version,
                       rounds=self.state_rounds, budget=self.state_budget),
            timing=self.timing, latency=self.latency, config=self.backend.config(), camera=self.backend.camera(),
            rejected=self.rejected, scene_seq=self.scene_seq, settings=dataclasses.asdict(s), memory=self.backend.memory(), status=self.status)
        self.frames.put(pack_frame(header, self._image(), self._ids, patches), self.frame_index)

    # ------------------------------------------------------------------------------------- state builds
    def _build(self, round_index):
        """round_index 0: a new state for the current scene; > 0: a further round averaged into the resident one."""
        s = self.settings
        version = self.geom_version
        refine = round_index > 0
        self._force_build = False

        def abort():
            self._drain()
            return self.stop or bool(self._scene) or (refine and self._pending()) or \
                any(a.get("name") == "cancel" for a in self._actions)

        def progress(stage):
            self._set_status("build", stage)

        t0 = self.clock()
        self._doing = "build"
        self._set_status("build", "start")
        seed = self.build_seed + 1000 * round_index + 17 * version
        try:
            stages = self.backend.build(s, seed, round_index, abort, progress)
        except Aborted:
            self.timing["build_aborted"] += 1
            self._actions = [a for a in self._actions if a.get("name") != "cancel"]
            if not self.backend.has_state():
                self.state_version, self.state_rounds = None, 0
                self._reset_image(state_only=True)
            self._set_status("ready", "build aborted")
            self.last_edit = self.clock()            # a cancelled build is not restarted before the next quiet time
            raise
        except Exception:
            self._failed = self._build_key()
            raise
        self._failed = None
        self._succeeded("build")
        self.state_version, self.state_rounds = version, round_index + 1
        self.state_budget = dict(launches=s.launches, packets=s.packets)
        self.timing["build"] = dict(stages, total=_ms(self.clock() - t0), round=round_index)
        self._reshade()
        if self._state_due and not refine:
            self.latency["edit_to_state_ms"] = _ms(self.clock() - self._edit_received)
            self._state_due = False
        self._set_status("ready")
        self._publish()


def _ms(seconds):
    return round(seconds * 1000, 2)
