"""G-174: glazed prep bowls, marked counter and supported, rigid sorting."""
import math
import random

import bpy
import render_designs as b
import stage as st
from scene_kitchen_motion import S, plan, xy


def bowl(name, r, h, rgb, parent, m):
    glaze = b.mat(name + ' colored ceramic glaze', rgb, .24)
    lining = b.mat('Warm ivory ceramic glaze', (239, 234, 217), .28)
    # Closed cross-section with a substantial rim and a genuinely hollow interior.
    profile = [(0, 0), (0, .52), (.06, .54), (.14, .55), (.28, .70),
               (.52, .86), (.80, .96), (.94, 1), (1, .99),
               (1, .94), (.93, .91), (.75, .88), (.48, .76),
               (.29, .57), (.23, .40), (.23, 0)]
    ob = b.lathe(name, [(z*h, x*r) for z,x in profile], glaze, parent, n=96)
    ob.data.materials.append(lining)
    for face in ob.data.polygons:
        if face.index >= 9*96: face.material_index = 1
    # The food stays below the rim and is part of the same rigid assembly.
    rng = random.Random(name)
    foods = [((217,185,111), 'Couscous grains'), ((106,67,38), 'Lentils'),
             ((164,182,84), 'Split peas'), ((237,224,186), 'Rice grains'),
             ((177,102,54), 'Red lentils'), ((214,196,163), 'Oat flakes')]
    color, label = foods[int(name.split()[-1]) % len(foods)]
    food = b.mat(label, color, .83, noise=.16)
    b.lathe(label + ' lower filling', [(h*.235,0),(h*.24,r*.44),
            (h*.34,r*.55),(h*.37,r*.42),(h*.38,0)], food,parent,n=48)
    for k in range(65):
        a=rng.random()*math.tau; d=math.sqrt(rng.random())*r*.49
        grain=b.sphere(label,(d*math.cos(a),d*math.sin(a),h*.38-r*.025*(d/r)),
                       r*.033,food,parent,scale=(1.3,.80,.50))
        grain.rotation_euler.z=rng.random()*math.pi
    return ob


def kitchen(m):
    stone=st.a.surface('Warm honed stone counter',(185,178,158),.58,18,.012)
    b.box('Solid stone kitchen countertop',(0,.8,-.18),(16,13,.36),stone,bevel=.065)
    b.box('Sage kitchen cabinet carcass',(0,.9,-1.7),(15.6,12.4,2.7),
          b.mat('Sage cabinetry',(101,123,111),.58),bevel=.04)
    for x in range(-6,7,2):
        b.box('Inset cabinet door',(x,-5.32,-1.6),(1.89,.09,2.5),m['cream_ptd'])
        b.cyl('Cabinet bar handle',(x,-5.43,-.80),.035,.64,m['steel'],axis='X')
    b.box('Kitchen tiled backsplash',(0,7.0,2.0),(22,.18,4.0),m['tile'],bevel=0)
    for x in range(-10,11):
        b.box('Backsplash vertical grout',(x,6.90,2),(.018,.008,4),m['paperwhite'],bevel=0)
    for z in range(1,5):
        b.box('Backsplash horizontal grout',(0,6.89,z),(22,.008,.018),m['paperwhite'],bevel=0)
    # A sink with a recessed bowl, folded towel and an unmistakable curved tap.
    b.box('Sink rim',(-4.7,5.65,.025),(2.7,1.60,.05),m['steel'],bevel=.09)
    b.box('Sink dark basin',(-4.7,5.65,.062),(2.35,1.26,.025),m['black_ptd'],bevel=.08)
    b.box('Sink basin floor',(-4.7,5.65,.079),(2.01,.94,.012),m['alu'],bevel=.10)
    b.cyl('Sink drain',(-4.65,5.6,.09),.12,.015,m['black_ptd'])
    b.tube('Gooseneck kitchen faucet',[(-4.7,6.48,0),(-4.7,6.48,.9),
           (-4.7,6.40,1.20),(-4.7,6.17,1.33),(-4.7,5.94,1.2),(-4.7,5.94,1.05)],.055,m['chrome'])
    b.cyl('Faucet mixer control',(-4.15,6.43,.14),.10,.28,m['chrome'])
    b.box('Folded linen kitchen towel',(-2.5,5.55,.055),(1.2,.93,.11),
          st.a.surface('Woven oat linen',(219,210,187),.98,160,.018),bevel=.04)
    for x in (-2.92,-2.84):
        b.box('Towel woven blue stripe',(x,5.55,.115),(.024,.87,.006),m['blue'],bevel=0)
    # Cooking and pantry props are outside all source trajectories.
    b.box('Induction hob',(4.2,5.62,.055),(3.1,1.85,.11),m['black_ptd'],bevel=.07)
    for x in (3.48,4.92):
        b.torus('Hob cooking zone',(x,5.68,.12),.55,.012,m['steel'])
    pot=b.root('Saucepan on induction hob',(4.92,5.68,.12))
    b.lathe('Steel saucepan',[(0,0),(0,.38),(.08,.48),(.54,.50),
            (.56,.48),(.10,.44),(.08,0)],m['steel'],pot,n=64)
    b.box('Saucepan handle',(5.87,5.68,.56),(1.1,.14,.14),m['black_ptd'])
    crock=b.root('Utensil crock',(1.5,6.0,0))
    b.lathe('Stoneware utensil holder',[(0,0),(0,.32),(.70,.35),
            (.72,.32),(.10,.28),(.08,0)],m['cream_ptd'],crock)
    for k in range(3):
        handle=b.root('Wooden spoon',((k-1)*.17,0,.25),crock)
        handle.rotation_euler.y=(k-1)*.14
        b.cyl('Spoon handle',(0,0,.60),.035,1.2,m['maple'],handle)
        b.sphere('Carved spoon bowl',(0,0,1.29),.16,m['maple'],handle,scale=(.85,.27,1.4))
    for j in range(2):
        x=-.70+j*.75
        b.cyl('Pantry storage jar',(x,6.13,.38),.27,.76,m['glassy'])
        b.cyl('Jar lentils',(x,6.13,.27),.24,.51,b.mat('Dry pantry ingredients',(181,146,80),.88))
        b.cyl('Wooden jar lid',(x,6.13,.79),.29,.08,m['maple'])
    b.box('Kitchen wall shelf',(0,6.48,3.1),(14,.75,.12),m['maple'])


def arm_scene(name, trace, motion, m):
    """A rail-supported cantilever: no rod through the middle of another bowl."""
    if not trace: return
    side=trace[0]['side'];rail_x=side*6.15
    b.box(name+' linear guide rail',(rail_x,0,.055),(.16,10.5,.11),m['steel'])
    carriage=b.box(name+' motor carriage',(0,0,0),(.40,.48,.23),m['cream_ptd'])
    post=b.box(name+' telescoping upright',(0,0,0),(.10,.12,1),m['steel'],bevel=.008)
    beam=b.box(name+' horizontal cantilever',(0,0,0),(1,.09,.09),m['steel'],bevel=.012)
    cross=b.box(name+' gripper spreader',(0,0,0),(.11,1,.10),m['alu'],bevel=.012)
    jaws=[b.box(name+' rim finger',(0,0,0),(.070,.075,1),m['steel'],bevel=.010) for _ in range(2)]
    pads=[b.box(name+' silicone rim pad',(0,0,0),(.11,.075,.09),m['black_ptd'],bevel=.015) for _ in range(2)]
    hmount=motion['mount_height']
    for f,t in enumerate(trace,1):
        x,y,z=t['position'];r=motion['radii'][t['object']];h=motion['heights'][t['object']]
        gap=0 if t['engaged'] else .12
        jaw_y=r+.028+gap
        bottom=z-hmount+h*.94
        carriage.location=(rail_x,y,.17)
        post.location=(rail_x,y,(z+.25)/2);post.scale.z=z-.25
        beam.location=((x+rail_x)/2,y,z);beam.scale.x=abs(x-rail_x)+.08
        cross.location=(x,y,z);cross.scale.y=2*jaw_y+.08
        for sign,jaw,pad in zip((-1,1),jaws,pads):
            jaw.location=(x,y+sign*jaw_y,(z+bottom)/2);jaw.scale.z=z-bottom
            pad.location=(x,y+sign*jaw_y,bottom)
        for ob in [carriage,post,beam,cross,*jaws,*pads]:
            ob.keyframe_insert('location',frame=f)
            ob.keyframe_insert('scale',frame=f)


def scene(P,m,api):
    motion=plan(P)
    kitchen(m)
    destinations=[];objects=[];points=[]
    ink=b.mat('Counter layout ink',(76,91,85),.8)
    for i,(o,path,r,h) in enumerate(zip(P['objects'],motion['bowl_paths'],motion['radii'],motion['heights'])):
        root=b.root('Rigid prep bowl '+str(i))
        bowl('Prep bowl '+str(i),r,h,o['rgb'],root,m)
        for f,q in enumerate(path,1):
            root.location=q;root.keyframe_insert('location',frame=f)
        x,y=xy(o['path'][-1]); rr=r+.025
        b.tube('Printed destination outline '+str(i),[(x+rr*math.cos(j*math.tau/96),
            y+rr*math.sin(j*math.tau/96),.008) for j in range(97)],.009,ink)
        b.text('Destination order '+str(i),str(i+1),(x,y-r-.17,.012),.17,ink)
        destinations.append(dict(center=[x,y],radius=rr,label=i+1))
        objects.append(dict(id=o['id'],rgb=o['rgb'],radius_source=o['radius'],
            source_path=o['path'],path=path,height=h,radius=r,geometry_scale=1,
            real_object='hollow glazed ceramic ingredient bowl'))
        for p in (path[0],path[-1]):points.extend([(p[0]-r,p[1]-r),(p[0]+r,p[1]+r)])
    b.text('Counter sorting instruction','PREP BOWLS  /  LARGEST TO SMALLEST',
           (0,-1.45,.012),.16,ink)
    arm_scene('Main prep gripper',motion['main_arm'],motion,m)
    arm_scene('Auxiliary prep gripper',motion['auxiliary_arm'],motion,m)
    # Tight perspective frame: fixtures provide context around the task.
    bounds=(min(p[0] for p in points)-.75,min(p[1] for p in points)-.6,
            max(p[0] for p in points)+.75,max(5.35,max(p[1] for p in points)+.5),
            motion['lift_height']+motion['mount_height']+.10)
    if motion['auxiliary_object'] is not None:
        bounds=(*bounds[:4],motion['auxiliary_height']+motion['mount_height']+.10)
    return (bounds,dict(units_per_px=S,perspective_elevation=58,frame_cache='all',
        rendered_prompt='On a detailed kitchen counter, a rim gripper lifts and places separate ceramic ingredient bowls in the marked row from largest circumference to smallest. Keep every bowl rigid and follow its original straight plan-view route.',
        objects=objects,destinations=destinations,motion=motion,
        input_audit=P['input_audit'],initial_count=len(objects),final_count=len(objects),
        fixed_geometry=True,supported_motion=True), 'art_studio_2k.hdr',.65)


BUILDERS={'kitchen_bowl_sort':scene}
