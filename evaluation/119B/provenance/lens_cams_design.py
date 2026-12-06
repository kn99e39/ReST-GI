import numpy as np, math
def seg_sphere(o, t, c, r):
    o=np.array(o,float); t=np.array(t,float); c=np.array(c,float); d=t-o
    s=np.clip(np.dot(c-o,d)/np.dot(d,d),0,1); p=o+s*d; return np.linalg.norm(p-c)-r, s
k = np.array([0.0,0.45,0.0]) + (np.array([0.0,0.45,0.0])-np.array([0.45,1.65,-0.6]))*(0.45/1.2)
print('sphere caustic centre', k)
for o in [(-0.85,0.55,1.35),(-0.9,0.6,1.3),(-1.0,0.5,1.0),(-0.6,0.5,1.4)]:
    # rays to points around the caustic disc (radius 0.15)
    worst=1e9
    for a in np.linspace(0,2*math.pi,24,endpoint=False):
        for rr in (0,0.075,0.15,0.2):
            tgt=k+np.array([rr*math.cos(a),0,rr*math.sin(a)])
            dmin,_=seg_sphere(o,tgt,[0,0.45,0],0.3); worst=min(worst,dmin)
    dist=np.linalg.norm(np.array(o)-k)
    print('VCS cand',o,'min clearance to sphere',round(worst,3),'dist',round(dist,3),'half-width at fov24',round(dist*math.tan(math.radians(12)),3))
fc=np.array([0.45,0.0,-0.6])
def lens_block(o,tgt):
    o=np.array(o,float); t=np.array(tgt,float); d=t-o
    # check passes through slab |y-0.7|<0.056 within radius 0.2
    hits=[]
    for yy in np.linspace(0.644,0.756,9):
        s=(yy-o[1])/d[1]
        if 0<s<1:
            p=o+s*d; hits.append(math.hypot(p[0]-0.45,p[2]+0.6))
    return min(hits) if hits else 9
for o in [(1.25,0.95,0.45),(1.3,1.0,0.3),(1.1,0.9,0.5)]:
    worst=9
    for a in np.linspace(0,2*math.pi,24,endpoint=False):
        for rr in (0,0.1,0.2,0.3):
            worst=min(worst,lens_block(o,fc+np.array([rr*math.cos(a),0,rr*math.sin(a)])))
    dist=np.linalg.norm(np.array(o)-fc)
    print('VCL cand',o,'min radial distance at lens height',round(worst,3),'dist',round(dist,3),'half-width fov22',round(dist*math.tan(math.radians(11)),3))
for o in [(0.62,1.32,-0.42),(0.58,1.30,-0.45)]:
    r=[lens_block(o,fc+np.array([rr*math.cos(a),0,rr*math.sin(a)])) for a in np.linspace(0,2*math.pi,12,endpoint=False) for rr in (0,0.05,0.1)]
    print('VTL cand',o,'radial distance at lens height (through-lens if <0.2): max',round(max(r),3))
