"""Rigid O-29 ball groups: source event order, first-contact stops, no overlap."""
import math

S = 12 / 1024
RADIUS = 16.5 * S


def xy(p):
    return [(p[0] - 512) * S, (512 - p[1]) * S]


def mean(points):
    return [sum(p[k] for p in points) / len(points) for k in (0, 1)]


def first_contact(moving, fixed, direction, diameter):
    """Translation distance along a unit vector to the first sphere contact."""
    distances = []
    for a in moving:
        for b in fixed:
            delta = [a[k] - b[k] for k in (0, 1)]
            dot = sum(delta[k] * direction[k] for k in (0, 1))
            discriminant = dot * dot - sum(v*v for v in delta) + diameter**2
            if discriminant >= -1e-10:
                t = -dot - math.sqrt(max(0, discriminant))
                if t >= -1e-8:
                    distances.append(max(0, t))
    assert distances, 'Approach has no contact'
    return min(distances)


def verify(paths, radius=RADIUS):
    clearance = float('inf')
    # Minimise relative squared distance over each complete linear segment.
    for i, left in enumerate(paths):
        for right in paths[i+1:]:
            for a, b, c, d in zip(left, left[1:], right, right[1:]):
                q = [a[k]-c[k] for k in (0, 1)]
                v = [(b[k]-a[k])-(d[k]-c[k]) for k in (0, 1)]
                vv = sum(t*t for t in v)
                t = max(0, min(1, -sum(q[k]*v[k] for k in (0, 1))/vv)) if vv else 0
                distance = math.hypot(*(q[k]+t*v[k] for k in (0, 1)))
                clearance = min(clearance, distance-2*radius)
    assert clearance >= -1e-7, ('Interpenetrating billiard balls', clearance)
    return clearance


def plan(P):
    batches = P['parcel_batches']
    leader = next(b for b in batches if b['moving'])
    ordered = [leader] + sorted((b for b in batches if not b['moving']), key=lambda b:b['pickup_frame'])
    balls=[]; groups=[]
    for bi, batch in enumerate(ordered):
        ids=[]
        assert len(batch['objects']) == batch['count']
        for j, obj in enumerate(batch['objects']):
            ids.append(len(balls))
            balls.append(dict(id=f'{"A" if bi==0 else chr(65+bi)}-{j+1}',
                source_rgb=batch['rgb'], rgb=[190,24,24] if bi==0 else [26,130,54],
                source_center=obj['center'], initial=xy(obj['center']), group=bi))
        groups.append(ids)
    n=P['frames']; current=[o['initial'][:] for o in balls]
    paths=[[p[:] for _ in range(n)] for p in current]
    active=groups[0][:]; events=[]; previous=0
    counts=[len(active)]*n
    for gi, batch in enumerate(ordered[1:],1):
        end=batch['pickup_frame']
        native_start=leader['path'][previous]
        start=next((f-1 for f in range(previous+1,end+1)
                    if math.dist(leader['path'][f],native_start)>3),previous)
        start=max(previous,start)
        centroid=mean([current[i] for i in active]); target=mean([current[i] for i in groups[gi]])
        delta=[target[k]-centroid[k] for k in (0,1)];length=math.hypot(*delta)
        direction=[v/length for v in delta]
        travel=first_contact([current[i] for i in active], [current[i] for i in groups[gi]],
                             direction,2*RADIUS+.004)
        native_end=leader['path'][end]
        native_length=math.dist(native_start,native_end)
        progress=[]
        for f in range(start,end+1):
            u=min(1,math.dist(leader['path'][f],native_start)/native_length)
            if f==end:u=1
            progress.append(u)
            for i in active:
                paths[i][f]=[current[i][k]+direction[k]*travel*u for k in (0,1)]
        for i in active:
            current[i]=paths[i][end][:]
            for f in range(end,n):paths[i][f]=current[i][:]
        distance=min(math.dist(current[i],current[j]) for i in active for j in groups[gi])
        assert abs(distance-(2*RADIUS+.004))<1e-7
        events.append(dict(frame=end, source_center=batch['center'], source_count=batch['count'],
                           incoming_ids=groups[gi], start_frame=start, progress=progress,
                           translation=[v*travel for v in direction],contact_gap=distance-2*RADIUS))
        active+=groups[gi]
        for f in range(end,n):counts[f]=len(active)
        previous=end
    clearance=verify(paths)
    return dict(balls=balls,paths=paths,radius=RADIUS,events=events,counts=counts,
                total=len(balls),minimum_clearance=clearance,source_group_path=leader['path'],
                source_measured_counts=leader['counts'],fixed_geometry=True,
                adaptation='Source counts, pickup order and event frames retained. Balls keep their colours and join at first physical contact. Source centroid teleports are replaced by continuous approaches; subsequent legs aim toward the same target. Staged grouping, not a free-dynamics pool shot.')
