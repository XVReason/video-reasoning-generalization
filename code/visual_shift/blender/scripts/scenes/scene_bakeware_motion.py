"""Collision-free pick-and-place timing over the original bakeware routes."""
from itertools import combinations, permutations
import math

S = 12 / 1024


def xy(point):
    return ((point[0] - 512) * S, (512 - point[1]) * S)


def extent(obj):
    rim = 1.04 if obj['shape'] in ('disc', 'circle') else 1
    return [v * S * rim for v in obj['size']]


def plan(source):
    objects = source['objects']
    sizes = [extent(o) for o in objects]
    height = [max(o['size']) * S * .33 for o in objects]
    start = [xy(o['path'][0]) for o in objects]
    end = [xy(o['path'][-1]) for o in objects]
    clearance = .045

    def overlaps(i, j, a, b):
        return all(abs(a[k] - b[k]) < (sizes[i][k] + sizes[j][k]) / 2 + clearance for k in (0, 1))

    orders = []
    for order in permutations(range(len(objects))):
        placed = set()
        for i in order:
            if any(overlaps(i, j, end[i], end[j] if j in placed else start[j])
                   for j in range(len(objects)) if i != j):
                break
            placed.add(i)
        else:
            cost = sum(math.dist(end[a], start[b]) for a, b in zip(order, order[1:]))
            orders.append((cost, order))
    assert orders, 'No safe placement order; do not render interpenetrating dishes'
    order = min(orders)[1]
    slot = (source['frames'] - 12) / len(objects)
    lift_z = max(height) + .32
    dish_paths = [[None] * source['frames'] for _ in objects]
    arm = []
    top = 3.6
    for frame in range(source['frames']):
        active = min(len(objects) - 1, max(0, int((frame - 5) / slot)))
        phase = (frame - 5 - active * slot) / slot
        i = order[active]
        a, z = start[i], top
        for position, j in enumerate(order):
            q = end[j] if position < active else start[j]
            dz = .02
            if position == active:
                if phase >= .82:
                    q = end[j]
                elif phase >= .38:
                    u = max(0., min(1., (phase - .38) / .32))
                    u = u * u * (3 - 2 * u)
                    route = objects[j]['path']
                    moving = [k for k in range(1, len(route)) if route[k] != route[k-1]]
                    cursor = moving[0]-1 + u * (moving[-1] - moving[0]+1)
                    lo = int(cursor);hi = min(lo+1,len(route)-1);mix=cursor-lo
                    q = xy([route[lo][k]*(1-mix)+route[hi][k]*mix for k in (0,1)])
                if .24 <= phase < .38:
                    dz += lift_z * (phase-.24)/.14
                elif .38 <= phase < .70:
                    dz += lift_z
                elif .70 <= phase < .82:
                    dz += lift_z * (1-(phase-.70)/.12)
                a = q
                rim_z = dz + height[j] + .17
                if phase < .12:
                    previous = end[order[active-1]] if active else start[j]
                    u = max(0,min(1,phase/.12))
                    a = tuple(previous[k]*(1-u)+start[j][k]*u for k in (0,1))
                elif phase < .24:
                    u = (phase-.12)/.12
                    z = top*(1-u)+rim_z*u
                elif phase <= .82:
                    z = rim_z
                else:
                    u = min(1,(phase-.82)/.18)
                    z = rim_z*(1-u)+top*u
            dish_paths[j][frame] = [*q,dz]
        arm.append(dict(position=[*a,z],dish=i,engaged=.24 <= phase <= .82))
    for f in range(source['frames']-1):
        for i,j in combinations(range(len(objects)),2):
            low,high=0.,1.
            for axis in range(3):
                center_offset=(height[i]-height[j])/2 if axis==2 else 0.
                delta0=dish_paths[i][f][axis]-dish_paths[j][f][axis]+center_offset
                delta1=dish_paths[i][f+1][axis]-dish_paths[j][f+1][axis]+center_offset
                radius=(height[i]+height[j])/2 if axis==2 else (sizes[i][axis]+sizes[j][axis])/2
                velocity=delta1-delta0
                if abs(velocity)<1e-10:
                    if abs(delta0)>=radius:low,high=1.,0.;break
                else:
                    t0=(-radius-delta0)/velocity;t1=(radius-delta0)/velocity
                    low=max(low,min(t0,t1));high=min(high,max(t0,t1))
            assert low>=high, f'Dishes {i},{j} intersect between frames {f},{f+1}'
    minimum = float('inf')
    for f in range(source['frames']-1):
        for sub in range(11):
            u=sub/10
            positions=[[a*(1-u)+b*u for a,b in zip(path[f],path[f+1])] for path in dish_paths]
            for i,j in combinations(range(len(objects)),2):
                a,b=positions[i],positions[j]
                gaps=[abs(a[k]-b[k])-(sizes[i][k]+sizes[j][k])/2 for k in (0,1)]
                gaps.append(max(a[2]-(b[2]+height[j]),b[2]-(a[2]+height[i])))
                minimum=min(minimum,max(gaps))
    assert minimum >= .01, f'Unsafe dish sweep: clearance {minimum}'
    return dict(order=list(order),dish_paths=dish_paths,arm=arm,lift_height=lift_z,
                minimum_clearance=minimum,extent=sizes,heights=height,
                timing_note='Sequential supported lifts; original XY routes and endpoints retained. Timing is staggered to avoid physical collisions.')
