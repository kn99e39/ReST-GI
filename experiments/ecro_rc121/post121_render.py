"""WL121 post-run descriptive render (presentation only; no decision reads it). The frozen fixture renders of view V0 lose every room pixel:
V0 sits outside the open front of the room (z = 3.3) and geom121.room_hit assumes rays that start inside the room, so the opaque control's
V0 render is empty (the evidence is unaffected: read_V0 uses only through-sphere pixels, whose exit rays start inside the room). This
script re-runs the frozen fixture object job for one object, unchanged except for the render view list: view V0in = V0's direction
moved to just inside the open front (origin (0, 0.78, 1.45), V0's target, fov 70). Seeds depend only on (object, split, arm, level,
light), so every arm value equals the frozen fixture job's.
  python post121_render.py <obj> <out dir>     (out dir's parent must contain fit/ with the frozen G_fit)"""
import sys
import eval121 as E
import jobs121 as J

V0IN = {'o': [0.0, 0.78, 1.45], 't': [0.0, 0.45, -0.2], 'fov': 70.0}


def main(obj, out):
    cams = E.cameras()
    cams = dict(cams, V0in=V0IN)
    E.cameras = lambda: cams
    E.RENDERS = dict(E.RENDERS, **{obj: ('V0in',)})
    J.object_job(obj, 'fixture', out)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
