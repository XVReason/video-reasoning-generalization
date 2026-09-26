"""Rigid, supported bowl sorting on source XY routes, including a crossed swap."""
import math
from itertools import combinations, permutations

S = 12 / 1024


def xy(p):
    return [(p[0]-512)*S, (512-p[1])*S]


def smooth(u):
    u = min(1., max(0., u))
    return u*u*(3-2*u)


def mix(a,b,u):
    return [x*(1-u)+y*u for x,y in zip(a,b)]


def verify(paths, radii, heights):
    """Exact swept cylinder check for every linear frame interval."""
    smallest = float('inf')
    for i,j in combinations(range(len(paths)),2):
        for f in range(len(paths[i])-1):
            a,b=paths[i][f],paths[j][f]
            c,d=paths[i][f+1],paths[j][f+1]
            dz=a[2]-b[2];vz=(c[2]-d[2])-dz
            lo,hi=0.,1.
            if abs(vz)<1e-10:
                if dz>=heights[j] or dz<=-heights[i]:continue
            else:
                t0=(-heights[i]-dz)/vz;t1=(heights[j]-dz)/vz
                lo=max(lo,min(t0,t1));hi=min(hi,max(t0,t1))
            if lo>=hi:continue
            p=[a[k]-b[k] for k in (0,1)]
            v=[c[k]-d[k]-p[k] for k in (0,1)]
            vv=sum(q*q for q in v)
            t=min(hi,max(lo,-sum(x*y for x,y in zip(p,v))/vv)) if vv else lo
            gap=math.hypot(*(p[k]+v[k]*t for k in (0,1)))-radii[i]-radii[j]
            smallest=min(smallest,gap)
            assert gap>.025,(i,j,f,gap)
    return smallest


def plan(P):
    objects=P['objects'];n=len(objects);frames=P['frames']
    assert frames==80 and n in (6,7)
    radii=[o['radius']*S for o in objects]
    heights=[r*.68 for r in radii]
    starts=[xy(o['path'][0]) for o in objects]
    ends=[xy(o['path'][-1]) for o in objects]
    for positions in (starts,ends):
        assert min(math.dist(positions[i],positions[j])-radii[i]-radii[j]
                   for i,j in combinations(range(n),2))>.06
    deps={i:{j for j in range(n) if j!=i and math.dist(ends[i],starts[j])<radii[i]+radii[j]+.035}
          for i in range(n)}

    def fingers_clear(i, position, others):
        bottom=heights[i]*.94-.045
        for j,q in others:
            if bottom>=heights[j]:continue
            for side in (-1,1):
                y0=position[1]+side*(radii[i]-.010)
                y1=position[1]+side*(radii[i]+.186)
                dx=max(0,abs(q[0]-position[0])-.055)
                dy=max(min(y0,y1)-q[1],0,q[1]-max(y0,y1))
                if math.hypot(dx,dy)<radii[j]+.015:return False
        return True

    def order_without(held):
        valid=[]
        for order in permutations(i for i in range(n) if i!=held):
            placed={held}
            for i in order:
                if not deps[i]<=placed:break
                others=[(j,ends[j] if j in placed else starts[j]) for j in range(n) if j not in (i,held)]
                if not all(fingers_clear(i,q,others) for q in (starts[i],ends[i])):break
                placed.add(i)
            else:
                cost=sum(math.dist(ends[i],starts[j]) for i,j in zip(order,order[1:]))
                valid.append((cost,order))
        return min(valid)[1] if valid else None
    held=None;order=order_without(None)
    if order is None:
        choices=[(radii[i],i,order_without(i)) for i in range(n)]
        _,held,order=min(q for q in choices if q[2] is not None)
    lift=max(heights)+.35
    mount=max(heights)+.24
    auxiliary_height=lift+mount+.25
    paths=[[None]*frames for _ in objects];arms=[];aux=[]
    beginning,ending=(12.,62.) if held is not None else (5.,73.)
    slot=(ending-beginning)/len(order)
    for f in range(frames):
        active=min(len(order)-1,max(0,int((f-beginning)/slot)))
        phase=(f-beginning-active*slot)/slot
        i=order[active]
        for position,j in enumerate(order):
            q=ends[j] if position<active else starts[j];z=0.
            if position==active:
                u=smooth((phase-.40)/.32)
                q=mix(starts[j],ends[j],u)
                if phase<.40:z=lift*smooth((phase-.27)/.13)
                elif phase<.72:z=lift
                else:z=lift*(1-smooth((phase-.72)/.14))
            paths[j][f]=[*q,z]
        q=paths[i][f]
        if phase<.15:
            previous=ends[order[active-1]] if active else starts[i]
            position=mix(previous,starts[i],smooth(phase/.15))
            arm_z=lift+mount
        elif phase<.27:
            position=starts[i];arm_z=mount+lift*(1-smooth((phase-.15)/.12))
        elif phase<.86:
            position=q[:2];arm_z=q[2]+mount
        else:
            position=ends[i];arm_z=mount+lift*smooth((phase-.86)/.14)
        if held is not None and f>ending:
            position=mix(ends[i],[ends[i][0],-5.0],smooth((f-ending)/5))
            arm_z=lift+mount
        arms.append(dict(position=[*position,arm_z],object=i,
                         engaged=.26<=phase<=.87,side=-1))
        if held is not None:
            u=smooth((f-63)/6)
            q=mix(starts[held],ends[held],u)
            z=auxiliary_height*smooth((f-4)/7) if f<63 else auxiliary_height*(1-smooth((f-69)/5))
            paths[held][f]=[*q,z]
            arm_z=z+mount if f<=74 else mount+auxiliary_height*smooth((f-74)/5)
            aux.append(dict(position=[*q,arm_z],object=held,engaged=f<=74,side=1))
    gap=verify(paths,radii,heights)
    for i,o in enumerate(objects):
        assert math.dist(paths[i][0],[*starts[i],0])<1e-9
        assert math.dist(paths[i][-1],[*ends[i],0])<1e-9
    for f,arm in enumerate(arms):
        i=arm['object']
        if paths[i][f][2]>.001:
            assert arm['engaged'] and math.dist(arm['position'][:2],paths[i][f][:2])<1e-9
            assert abs(arm['position'][2]-paths[i][f][2]-mount)<1e-9
    return dict(order=list(order),auxiliary_object=held,bowl_paths=paths,
        main_arm=arms,auxiliary_arm=aux,radii=radii,heights=heights,
        mount_height=mount,lift_height=lift,auxiliary_height=auxiliary_height,
        minimum_swept_horizontal_clearance=gap,
        timing_note='Same starts, straight XY routes and destinations; pickups are staggered within the native eight seconds. One crossing swap uses an auxiliary gripper that holds a bowl above the primary arm.')
