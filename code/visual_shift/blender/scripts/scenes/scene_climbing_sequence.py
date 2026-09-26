"""O-61: close perspective route-setting study using physical climbing holds."""
import math
import random
import bpy
import render_designs as b
from scene_objects import surface
from scene_props import cutout


def scene(P,m,api):
    scale=.021;coords=[((q[0]-512)*scale,(512-q[1])*scale) for o in P['objects'] for q in o['path']]
    xs,zs=zip(*coords);cx=(min(xs)+max(xs))/2;cz=3.7+(min(zs)+max(zs))/2;width=max(xs)-min(xs)+1.7
    wall=surface('Textured birch climbing wall',(166,159,139),.88,90,.014)
    b.box('Bouldering wall panel',(cx,.10,6.0),(max(20,width+4),.28,12.0),wall,bevel=.025)
    for x in range(-10,11,3):b.box('Wall panel joint',(x,-.045,6.0),(.016,.009,12.0),m['walnut'],bevel=0)
    for x in range(-20,21):
        for z in range(1,17):
            xx=x*.5;zz=z*.5
            b.cyl('Recessed climbing wall T-nut',(xx,-.056,zz),.020,.008,m['black'],axis='Y',vertices=12)
    b.box('Padded gym floor',(0,-6,-.2),(40,30,.38),surface('Textured rubber gym mat',(43,49,54),.93,130,.012),bevel=.025)
    b.box('Blue bouldering crash pad',(cx,-1.1,.14),(max(width+1,14),2.3,.28),surface('Woven crash-pad nylon',(38,68,97),.84,170,.005),bevel=.10)
    for x in range(-6,8,2):b.box('Crash pad stitched panel seam',(x,-1.1,.285),(.012,2.1,.009),m['blue'],bevel=.002)
    b.box('Gym side wall',(-11,-4,5),(.2,16,10),m['pale_concrete'])
    b.box('Climbing room ceiling',(0,-3,10),(40,30,.16),m['cream_ptd'])
    # Visible perimeter equipment establishes the gym, outside the task band.
    rope=surface('Braided climbing rope',(206,117,47),.88,180,.008)
    for j in range(5):
        b.tube('Coiled belay rope',[(width*.42+.44*math.cos(t*math.tau/96),-1.2+.31*math.sin(t*math.tau/96),.34+j*.045) for t in range(97)],.025,rope)
    bag=b.root('Climber chalk bag',(-width*.39,-1.15,.30))
    b.lathe('Fabric chalk bag',[(0,0),(0,.25),(.12,.34),(.63,.31),(.66,.29),(.20,.24),(.18,0)],surface('Worn blue chalk bag',(64,94,111),.95,180,.016),bag)
    b.torus('Chalk bag drawstring',(0,0,.65),.29,.022,m['black'],bag)
    b.cyl('Chalk powder in bag',(0,0,.51),.24,.04,m['paperwhite'],bag)
    b.box('Wood gym bench',(width*.45,-2.5,.65),(2.3,.75,.16),m['maple'],bevel=.04)
    for x in (width*.45-.8,width*.45+.8):b.box('Gym bench steel leg',(x,-2.5,.33),(.12,.65,.66),m['black_ptd'])
    b.text('Route planning title','ROUTE SETTING', (cx,-.08,5.8),.25,m['black_ptd'],plane='XZ')
    b.text('Route planning caption','HOLD ORDER STUDY', (cx,-.08,5.4),.15,m['black_ptd'],plane='XZ')
    records=[];dissolves=[]
    for o in P['objects']:
        root=b.root('Rigid climbing hold '+o['id']);root.rotation_euler.x=math.pi/2
        poly=[(x*scale,-y*scale) for x,y in o['review_local_polygon']]
        holes=[[(x*scale,-y*scale) for x,y in h] for h in o['review_holes']]
        resin=surface('Sand-textured polyurethane hold '+o['id'],o['rgb'],.77,140,.009)
        grip=cutout('Shaped polyurethane climbing grip',poly,holes,.015,.23,resin,root)
        bevel=grip.modifiers.new('Rounded climbing grip edges','BEVEL');bevel.width=.014;bevel.segments=4
        # Recessed mounting hardware sits on solid grip material, not inside a hole.
        if holes:
            outer=poly[0];inner=min(holes[0],key=lambda q:math.dist(q,outer));bolt=[(outer[k]+inner[k])/2 for k in (0,1)];r=.009
        else:
            bolt=[sum(p[k] for p in poly)/len(poly) for k in (0,1)];r=.026
        b.cyl('Recessed mounting bolt seat',(*bolt,.232),r*1.5,.010,m['black'],root)
        b.cyl('Stainless climbing bolt',(*bolt,.239),r,.012,m['steel'],root,vertices=24)
        b.cyl('Hex bolt socket',(*bolt,.246),r*.50,.002,m['black'],root,vertices=6)
        # Chalk at the upper grip edge is subtle, and never replaces source color.
        lip=sorted(poly,key=lambda q:-q[1])[:max(2,len(poly)//5)]
        if len(lip)>2:b.tube('Chalk rub on grip lip',[(x,y,.232) for x,y in lip],.006,m['paperwhite'],root)
        for f,q in enumerate(o['path'],1):
            root.location=((q[0]-512)*scale,-.064,3.7+(512-q[1])*scale);root.keyframe_insert('location',frame=f)
        dissolves.append(dict(root=root.name,alpha=o['review_alpha']))
        records.append(dict(id=o['id'],source_polygon=o['review_local_polygon'],holes=o['review_holes'],path=o['path'],rgb=o['rgb'],
                            alpha=o['review_alpha'],geometry_scale=scale,constant_geometry=True))
    # Shallow oblique perspective reveals polyurethane depth and bolt recesses.
    distance=max(12,width*1.40)
    return ((min(xs)-.8,-3,max(xs)+.8,2,6.1),dict(camera_spec=dict(location=[cx+.45,-distance,6.3],target=[cx,0,3.5],projection='PERSP',lens=50),
        frame_cache='all',objects=records,dissolve_objects=dissolves,units_per_px=scale,fixed_geometry=True,
        initial_count=sum(o['review_alpha'][0]>0 for o in P['objects']),final_count=sum(o['review_alpha'][-1]>0 for o in P['objects']),
        native_edit_timing=P['review_edit_timing'],
        rendered_prompt='Close perspective view of a bouldering gym route-setting study. Clearly separated, source-shaped polyurethane climbing holds have rounded gripping edges, abrasive texture, recessed steel bolts and subtle chalk wear. Show the source insertion count, order and planar routes exactly as a stop-motion route-layout edit. A textured wall with T-nut holes, panel seams, crash pad, chalk bag, coiled rope and bench supplies natural climbing-gym context. Preserve the rigid holds and the perspective depth throughout.',
        visibility_note='The source insertion is a route-setting editing demonstration, not holds moving spontaneously during a climb. Whole-image fades include mounting hardware and shadows.'),
        'art_studio_2k.hdr',.6)

BUILDERS={'climbing_route_sequence':scene}
