"""WL120 (OCQ v1) view, map and arm definitions (pure data; no Mitsuba / CUDA import, so the CPU analysis can read them).

VIEWS: view -> (fixture, camera, WL119B probe variants, record mode, maps ('full' / 'reuse' / None), class-1 diagnostic, role).
Probe variants are WL119B tracer_b.Ctx.probe_reads specs (name, level, m, kind, class)."""

K = 4                              # probe samples per recorded read (the WL119B Stage D budget)
LEVELS = (1, 2, 4, 8)              # external room-cell levels: 25 cm (ECRO layout), 12.5 cm, 6.25 cm, 3.125 cm
C1_LEVELS = (1, 4, 8)              # class-1 through-lens diagnostic levels
ROT = {'axis': [0.0, 0.0, 1.0], 'deg': 25.0}                         # LZ_rot: the lens rotated about z through its centre

SPH_G8 = [('pt', 1, 1, 'pt', 2), ('SA_coarse_m1', 1, 1, 'SA', 2), ('SA_coarse_m4', 1, 4, 'SA', 2), ('SA_spr_m1', 4, 1, 'SA', 2),
          ('SA_spr_m4', 4, 4, 'SA', 2), ('SA_f8_m1', 8, 1, 'SA', 2), ('SA_f8_m4', 8, 4, 'SA', 2), ('SA_coarse_m16', 1, 16, 'SA', 2),
          ('SA_spr_m16', 4, 16, 'SA', 2)]
SPH_G3 = [v for v in SPH_G8 if v[0] in ('pt', 'SA_coarse_m1', 'SA_spr_m4', 'SA_f8_m4')]
SPH_G2 = [v for v in SPH_G8 if v[0] in ('pt', 'SA_coarse_m1', 'SA_spr_m4')]
LENS_G4 = [('pt', 1, 1, 'pt', 2), ('SA_L72_m1', 1, 1, 'SA', 2), ('SA_L72_m4', 1, 4, 'SA', 2), ('SA_L72x4_m1', 4, 1, 'SA', 2),
           ('SA_L72x4_m4', 4, 4, 'SA', 2)]
LENS_G2 = [v for v in LENS_G4 if v[0] in ('pt', 'SA_L72_m1', 'SA_L72x4_m4')]
LENS_G1 = [v for v in LENS_G4 if v[0] in ('pt', 'SA_L72_m1')]

# correspondence maps (object, layout name -> (level, m)); orders: first order on every layout, zeroth order on two
SPH_LAYS = {'coarse_m1': (1, 1), 'coarse_m4': (1, 4), 'spr_m1': (4, 1), 'spr_m4': (4, 4), 'f8_m4': (8, 4)}
LENS_LAYS = {'L72_m1': (1, 1), 'L72_m4': (1, 4), 'L72x4_m1': (4, 1), 'L72x4_m4': (4, 4)}
MAPS_FULL = {'sph': [('m1', l, ()) for l in SPH_LAYS] + [('m0', 'coarse_m1', ()), ('m0', 'spr_m4', ())],
             'lens': [('m1', l, ()) for l in LENS_LAYS] + [('m0', 'L72_m1', ()), ('m0', 'L72x4_m4', ())]}
# map x external-level interaction arms '<map>_S<l>' on the 'full' views.  Every sphere map whose storage can lie within the largest
# tested G (m0_coarse_m1, m1_coarse_m1, m1_coarse_m4) is evaluated at every external level (the practical candidates of H_EFF and the
# practical form of the H_MAP-decisive map); the other entries are descriptive interaction probes (Stage C item 4)
INTERACT = {('sph', 'm1', 'coarse_m1'): LEVELS, ('sph', 'm1', 'coarse_m4'): LEVELS, ('sph', 'm0', 'coarse_m1'): LEVELS,
            ('sph', 'm1', 'spr_m4'): (4,), ('lens', 'm1', 'L72_m1'): (1,), ('lens', 'm1', 'L72x4_m4'): (4,)}
MAPS_REUSE = {'sph': [('m1', 'coarse_m4', ()), ('m1', 'spr_m4', ())], 'lens': [('m1', 'L72_m4', ()), ('m1', 'L72x4_m4', ())]}
# reuse control: the reuse maps rebuilt in the translated scenes (arms 'rb_<order>_<layout>' on that scene's views), compared on the
# same reads with the canonical-pose map used through the rigid transform (no rebuild).  A rebuilt map is not definable for the
# rotated lens (the WL119B lens slot layout has its axis fixed along +y), so rotation rests on the state-level tests T7.
MAPS_REBUILT = {'S_moved': [('m1', 'coarse_m4'), ('m1', 'spr_m4')], 'LZ_moved': [('m1', 'L72_m4'), ('m1', 'L72x4_m4')]}

VIEWS = {
    'S_V0':        ('S', 'V0', SPH_G8, 'c2', 'full', False, 'gated'),
    'S_VCS':       ('S', 'VCS', SPH_G8, 'c12', 'full', True, 'gated'),
    'S_VCC':       ('S', 'VCC', SPH_G8, 'c2', 'full', False, 'gated'),
    'S105_V0':     ('S105', 'V0', SPH_G3, 'c2', None, False, 'ior'),
    'S_moved_V0':  ('S_moved', 'V0', SPH_G3, 'c2', 'reuse', False, 'rigid'),
    'M_V0':        ('M', 'V0', SPH_G2, 'c2', None, False, 'null'),
    'O_V0':        ('O', 'V0', [], 'c2', None, False, 'opaque'),
    'L_V0':        ('L', 'V0', [], 'c2', None, False, 'slab'),
    'S_V0_l128':   ('S_l128', 'V0', SPH_G3, 'c2', 'reuse', False, 'source'),
    'S_V0_l129':   ('S_l129', 'V0', SPH_G3, 'c2', 'reuse', False, 'source'),
    'S_ZC_l128':   ('S_l128', 'ZC', SPH_G3, 'c2', 'reuse', False, 'source'),
    'S_ZC_l129':   ('S_l129', 'ZC', SPH_G3, 'c2', 'reuse', False, 'source'),
    'LZ_V0':       ('LZ', 'V0', LENS_G4, 'c2', 'full', False, 'lens'),
    'LZ_VCL':      ('LZ', 'VCL', LENS_G4, 'c12', 'full', True, 'lens'),
    'LZ_VTL':      ('LZ', 'VTL', LENS_G1, 'c12', None, True, 'through'),
    'LZ_P_VTL':    ('LZ_P', 'VTL', LENS_G1, 'c12', None, True, 'through'),
    'LZ_P_V0':     ('LZ_P', 'V0', LENS_G2, 'c2', 'reuse', False, 'external'),
    'LZ_M_VCL':    ('LZ_M', 'VCL', LENS_G2, 'c2', None, False, 'null'),
    'LZ_moved_VCL': ('LZ_moved', 'VCL', LENS_G2, 'c2', 'reuse', False, 'rigid'),
    'LZ_rot_VCL':  ('LZ_rot', 'VCL', [], 'c2', 'reuse', False, 'rigid'),
}
NEW_FV = {'LZ_rot_VCL'}            # fixture-views without a WL119A / WL119B path reference (new references in this batch)
GATED_VIEWS = ('S_V0', 'S_VCS', 'S_VCC')
SEED_BASE = {'cam': 11, 'probe': 12, 'ocq': 13, 'c1': 14, 'ref': 15, 'e1': 16, 'contract': 17, 'bench': 18}


def crc(s):
    import zlib
    return zlib.crc32(str(s).encode())


def _view_keys():
    """Per-view seed keys: crc32(view) % 997, linearly probed in VIEWS order so that no two views share a key (crc32 % 997 collides for
    S_VCS and S_ZC_l129)."""
    keys, used = {}, set()
    for v in VIEWS:
        k = crc(v) % 997
        while k in used:
            k = (k + 1) % 997
        keys[v] = k; used.add(k)
    return keys


VIEW_KEY = _view_keys()


def view_key(view):
    return VIEW_KEY[view]


def dev_regime():
    """OC120_DEV must be set explicitly: '1' = development seeds and lights, '0' = evidence; anything else refuses (a job run outside the
    chain cannot fall back to the evidence streams by accident)."""
    import os
    v = os.environ.get('OC120_DEV')
    if v not in ('0', '1'):
        raise SystemExit("OC120_DEV must be '0' (evidence) or '1' (development)")
    return v == '1'


def seed_of(kind, key, idx=0, dev=False):
    """seed120 formula: 1201000000 + base(kind) * 1e6 + (key % 997) * 1000 + idx; development streams add 80 to the base."""
    return 1201000000 + (SEED_BASE[kind] + (80 if dev else 0)) * 1000000 + (int(key) % 997) * 1000 + int(idx)
