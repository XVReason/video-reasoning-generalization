"""O-34: numbered real sprinkler heads in a detailed residential backyard."""
import math
import random
import render_designs as b
from scene_objects import surface,xy


def scene(P,m,api):
    rng=random.Random(34);anchors=sorted(P['anchors'],key=lambda a:a['number'])
    grass=b.pbr('Grass004',(65,97,36),1.2)
    b.box('Backyard lawn soil',(0,0,-.18),(17,18,.36),m['walnut'])
    b.box('Mown lawn turf',(0,0,.005),(14.4,14.4,.04),grass,bevel=0)
    # Batched individual blades give actual surface depth under the sunlight.
    verts=[];faces=[]
    for j in range(13500):
        x=rng.uniform(-7.15,7.15);y=rng.uniform(-7.15,7.15)
        if any(math.dist((x,y),xy(a['center']))<.36 for a in anchors):continue
        z=.026;h=rng.uniform(.025,.085);w=rng.uniform(.004,.011);angle=rng.random()*math.tau
        dx,dy=w*math.cos(angle),w*math.sin(angle);i=len(verts)
        verts.extend([(x-dx,y-dy,z),(x+dx,y+dy,z),(x+.016*math.cos(angle),y+.016*math.sin(angle),z+h)])
        faces.append((i,i+1,i+2))
    blade=b.mesh('Individual clipped grass blades',verts,faces,surface('Living grass blades',(57,103,29),.92,170,.003))
    # Stone patio and the rear of a real house remain close behind the lawn.
    stone=surface('Weathered patio limestone',(164,158,143),.91,80,.009)
    for ix in range(13):
        for iy in range(3):b.box('Patio paving slab',(-7.2+ix*1.2,7.65+iy*1.15,.025),(1.17,1.12,.10),stone,bevel=.018)
    siding=surface('Painted house clapboard',(193,193,178),.83,65,.005)
    b.box('House rear wall',(0,11.0,3.1),(22,.4,6.3),siding,bevel=.02)
    for i in range(24):b.box('Horizontal clapboard seam',(0,10.785,.18+i*.25),(22,.035,.014),m['cream_ptd'],bevel=0)
    b.box('French patio door frame',(0,10.70,1.8),(2.65,.18,3.6),m['paperwhite'],bevel=.025)
    for x in (-.61,.61):
        b.box('Patio door glass',(x,10.59,1.85),(1.10,.04,3.20),b.mat('Window sky reflection',(121,163,177),.19,metal=.35))
        for z in (.84,1.85,2.86):b.box('Door glass muntin',(x,10.55,z),(1.12,.05,.045),m['cream_ptd'])
        b.cyl('Door lever handle',(x*.16,10.49,1.67),.033,.21,m['brass'],axis='X')
    for x in (-5.4,5.4):
        b.box('House window trim',(x,10.66,2.75),(2.45,.22,2.10),m['paperwhite'],bevel=.02)
        b.box('Reflective house window',(x,10.51,2.75),(2.19,.045,1.85),m['glassy'])
        b.box('Window central mullion',(x,10.46,2.75),(.06,.07,1.88),m['cream_ptd'])
        b.box('Window sill',(x,10.48,1.66),(2.63,.40,.09),m['paperwhite'],bevel=.02)
    # Wood privacy fence, flower borders and a garden hose complete the yard.
    for side in (-1,1):
        for j in range(26):b.box('Cedar fence board',(side*7.9,-6.8+j*.67,.92),(.10,.63,1.9),m['walnut'],bevel=.012)
        for z in (.45,1.35):b.box('Fence support rail',(side*7.81,1.5,z),(.12,17,.10),m['maple'])
        b.box('Garden flowerbed soil',(side*7.45,1.0,.05),(.48,13,.12),surface('Garden dark soil',(69,48,30),.99,90,.02))
        for j in range(17):
            x=side*7.43;y=-5.3+j*.72
            for k in range(5):
                a=k*math.tau/5;leaf=b.sphere('Border plant leaf',(x+.16*math.cos(a),y+.16*math.sin(a),.20),.20,m['green'],scale=(.4,1,.20));leaf.rotation_euler.z=a
            col=[(184,72,97),(225,199,87),(179,148,198)][j%3]
            b.sphere('Small garden flower',(x,y,.35),.075,b.mat('Garden flower '+str(j%3),col,.82))
    terracotta=surface('Terracotta garden pots',(158,78,44),.88,85,.01)
    for x in (-3.35,3.35):
        b.cyl('Patio terracotta planter',(x,9.65,.40),.43,.78,terracotta)
        b.torus('Planter rolled rim',(x,9.65,.80),.44,.055,terracotta)
        b.cyl('Dark planter soil',(x,9.65,.78),.38,.05,m['walnut'])
        for j in range(12):
            a=j*math.tau/12;b.sphere('Planter leaves',(x+.27*math.cos(a),9.65+.27*math.sin(a),1.01),.25,m['green'],scale=(.4,1,.22))
    for j in range(4):b.torus('Coiled garden hose',(5.9,9.4,.085+j*.04),.54+j*.045,.036,m['green'])
    b.cyl('Garden hose brass connector',(6.6,9.4,.12),.058,.22,m['brass'],axis='X')
    records=[]
    blue=surface('Blue sprinkler identification cap',(34,73,151),.44,140,.004)
    for a in anchors:
        x,y=xy(a['center']);radius=.30
        b.cyl('Sprinkler recessed ground collar',(x,y,.036),.34,.06,m['black'],vertices=64)
        b.cyl('Pop-up irrigation sprinkler barrel',(x,y,.235),.22,.42,m['black_ptd'],vertices=48)
        b.cyl('Exposed sprinkler riser',(x,y,.56),.10,.29,m['steel'],vertices=48)
        b.cyl('Numbered rotary sprinkler head',(x,y,.72),radius,.10,blue,vertices=64)
        b.torus('Sprinkler head molded seal',(x,y,.72),.294,.016,m['black'])
        for j in range(16):
            t=j*math.tau/16;b.box('Sprinkler adjustment grip',(x+.284*math.cos(t),y+.284*math.sin(t),.715),(.023,.023,.09),m['black_ptd'],bevel=.004)
        b.text('White engraved sprinkler number',str(a['number']),(x,y,.775),.40,m['paperwhite'])
        b.cyl('Brass directional spray nozzle',(x,y-.29,.725),.050,.22,m['brass'],axis='Y')
        b.cyl('Dark sprinkler nozzle aperture',(x,y-.409,.725),.025,.009,m['black'],axis='Y')
        b.cyl('Sprinkler arc adjustment screw',(x+.18,y+.16,.790),.035,.032,m['steel'])
        records.append(dict(number=a['number'],source_center=a['center'],world_center=[x,y,.775],static=True))
    red=b.mat('Irrigation-route annotation red',(226,28,22),.55,emission=.28)
    segments=[]
    for segment in P['irrigation_segments']:
        aa=xy(anchors[segment['start']-1]['center']);bb=xy(anchors[segment['end']-1]['center'])
        line=b.tube('Numbered irrigation planning route',[(*aa,.115),(*bb,.115)],.024,red)
        for f,v in enumerate(segment['growth'],1):api.set_visible(line,bool(v),f)
        segments.append(dict(**segment,start_world=aa,end_world=bb))
    return ((-6.65,-6.5,6.65,10.25,2.0),dict(perspective_elevation=55,outdoor_landscape=True,frame_cache='all',
        numbered_sprinklers=records,irrigation_segments=segments,
        rendered_prompt='In a sunlit house backyard, five real rotary sprinkler heads rise just above a textured mown lawn. Large white numbers on blue identification caps label heads 1 to 5 at the native positions. Red irrigation-plan annotations connect the centres in strict order 1 to 2 to 3 to 4 to 5 at the source reveal frames. The house has clapboard siding, glazed patio doors and windows, with limestone paving, a cedar fence, flower borders, planters and a coiled garden hose. Keep all sprinkler heads still and every number readable.',
        fidelity_note='Whole native circle centres and visually checked labels replace incorrect fragmented detections. Red lines are visible planning annotations; they are not spontaneously materialising hoses.'),'farmland_overcast_2k.hdr',.8)


BUILDERS={'backyard_numbered_sprinklers':scene}
