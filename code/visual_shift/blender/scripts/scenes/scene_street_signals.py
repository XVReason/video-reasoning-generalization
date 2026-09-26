"""O-52: timed signals and countdowns in a detailed street intersection."""
import math
import bpy
import render_designs as b
from scene_objects import surface


def sedan(name,position,heading,color,m):
    root=b.root(name,position);root.rotation_euler.z=heading
    paint=b.mat(name+' metallic paint',color,.23,.48)
    b.box('Car underbody',(0,0,.39),(4.18,1.71,.33),m['black'],root,bevel=.12)
    body=b.box('Rounded sedan body',(0,0,.78),(4.35,1.81,.73),paint,root,bevel=.24)
    glass=b.mat('Tinted automotive glass',(39,61,71),.12,.38)
    # A raked cabin with windscreen and rear glass, not a rectangular toy block.
    vertices=[(-1.32,-.81,.98),(-1.32,.81,.98),(1.12,.81,.98),(1.12,-.81,.98),
              (-.80,-.65,1.57),(-.80,.65,1.57),(.48,.65,1.57),(.48,-.65,1.57)]
    b.mesh('Raked glazed sedan cabin',vertices,[(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7),(4,5,6,7)],glass,root)
    b.box('Painted sedan roof',(-.16,0,1.60),(1.36,1.38,.07),paint,root,bevel=.05)
    for side in (-1,1):
        b.box('Central window pillar',(-.20,side*.73,1.30),(.105,.04,.58),paint,root,bevel=.018)
        for x in (-.60,.58):b.box('Chrome door handle',(x,side*.909,.93),(.20,.025,.035),m['chrome'],root,bevel=.009)
        b.box('Door seam',(-.22,side*.915,.70),(.012,.006,.56),m['black'],root,bevel=0)
        b.box('Side mirror',(1.06,side*.96,1.08),(.26,.18,.14),paint,root,bevel=.045)
    for x in (-1.40,1.37):
        for side in (-1,1):
            wheel=b.root('Wheel assembly',(x,side*.91,.39),root)
            b.cyl('Road tyre',(0,0,0),.38,.22,m['black'],wheel,axis='Y',vertices=48)
            b.cyl('Alloy wheel rim',(0,side*.12,0),.255,.022,m['alu'],wheel,axis='Y',vertices=48)
            b.cyl('Wheel hub',(0,side*.14,0),.085,.028,m['chrome'],wheel,axis='Y')
            for k in range(5):
                a=k*math.tau/5;b.tube('Alloy wheel spoke',[(.08*math.cos(a),side*.145,.08*math.sin(a)),(.23*math.cos(a),side*.145,.23*math.sin(a))],.028,m['steel'],wheel)
    for side in (-1,1):
        b.box('LED headlight',(2.155,side*.58,.83),(.045,.46,.17),m['paperwhite'],root,bevel=.025)
        b.box('Rear tail light',(-2.155,side*.62,.85),(.035,.33,.16),b.mat('Car tail lamp red',(125,17,15),.21),root,bevel=.025)
    b.box('Front grille',(2.185,0,.55),(.025,.90,.20),m['black'],root,bevel=.025)
    for z in (.50,.55,.60):b.box('Grille chrome bar',(2.205,0,z),(.009,.80,.013),m['chrome'],root,bevel=.004)
    b.box('Rear license plate',(-2.195,0,.57),(.012,.55,.15),m['paperwhite'],root,bevel=.01)
    return root


def signal_unit(label,location,rotation,states,m,api):
    root=b.root('Traffic signal '+label,location);root.rotation_euler.z=rotation
    metal=surface('Galvanized signal mast',(103,115,116),.38,90,.002)
    b.cyl('Signal pole',(2.65,0,2.95),.085,5.90,metal,root,vertices=48)
    b.cyl('Anchored pole base',(2.65,0,.24),.20,.48,metal,root)
    for x in (-.11,.11):
        for y in (-.11,.11):b.cyl('Pole base anchor bolt',(2.65+x,y,.50),.028,.06,m['steel'],root,vertices=6)
    b.tube('Signal mast arm',[(2.65,0,5.72),(2.53,0,5.96),(.03,0,5.96)],.073,metal,root)
    b.box('Traffic light backplate',(0,.10,5.20),(1.04,.10,2.14),m['black_ptd'],root,bevel=.075)
    b.box('Weatherproof signal housing',(0,-.09,5.20),(.75,.38,1.92),m['black'],root,bevel=.10)
    for lamp,z,color,active in [('red',5.76,(237,22,12),states['red']),
                              ('amber',5.20,(226,147,12),[False]*len(states['red'])),
                              ('green',4.64,(28,215,68),[not v for v in states['red']])]:
        mat=b.mat('Signal '+label+' '+lamp,color,.22)
        node=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
        for f,on in enumerate(active,1):
            node.inputs['Base Color'].default_value=b.rgba(color if on else tuple(int(v*.13) for v in color))
            node.inputs['Emission Color'].default_value=b.rgba(color)
            node.inputs['Emission Strength'].default_value=2.3 if on else 0
            node.inputs['Base Color'].keyframe_insert('default_value',frame=f)
            node.inputs['Emission Strength'].keyframe_insert('default_value',frame=f)
        b.cyl('Prismatic '+lamp+' signal lens',(0,-.306,z),.237,.045,mat,root,axis='Y',vertices=64)
        b.torus('Black signal lens rim',(0,-.335,z),.252,.022,m['black'],root,axis='Y')
        for radius in (.07,.13,.19):b.torus('Fresnel lens moulding',(0,-.334,z),radius,.0035,mat,root,axis='Y')
        pts=[]
        for y in (-.32,-.48):
            pts.extend([(.285*math.cos(t*math.pi/24),y,z+.285*math.sin(t*math.pi/24)) for t in range(25)])
        b.mesh('Deep traffic signal sun visor',pts,[(j,j+1,j+26,j+25) for j in range(24)],m['black_ptd'],root)
    b.box('Countdown display weatherproof case',(0,-.09,3.74),(1.52,.38,1.10),m['black_ptd'],root,bevel=.07)
    b.box('Countdown display glass',(0,-.294,3.74),(1.34,.026,.92),m['black'],root,bevel=.020)
    b.box('Countdown display hood',(0,-.20,4.32),(1.52,.34,.07),m['black_ptd'],root,bevel=.02)
    amber=b.mat('LED countdown amber',(255,176,28),.35,emission=3.2)
    for number in sorted({v for v in states['digits'] if v is not None}):
        ob=b.text('Signal '+label+' countdown '+str(number),str(number),(0,-.318,3.72),.86,amber,root,plane='XZ')
        for f,value in enumerate(states['digits'],1):api.set_visible(ob,value==number,f)
    b.box('Signal identification plate',(0,-.14,2.92),(.44,.10,.36),m['paperwhite'],root,bevel=.018)
    b.text('Traffic signal ID',label,(0,-.198,2.92),.25,m['black'],root,plane='XZ')
    return root


def scene(P,m,api):
    asphalt=m['asphalt']
    b.box('Continuous asphalt street surface',(0,0,-.10),(60,60,.20),asphalt,bevel=0)
    concrete=surface('Sidewalk concrete',(154,157,149),.92,45,.009)
    for sx in (-1,1):
        for sy in (-1,1):
            b.box('Raised corner sidewalk',(sx*11.3,sy*11.3,.085),(14,14,.17),concrete,bevel=.035)
            for j in range(9):
                b.box('Concrete paving joint',(sx*(4.38+j*1.55),sy*11.3,.174),(.014,13.9,.003),m['walnut'],bevel=0)
                b.box('Concrete paving joint',(sx*11.3,sy*(4.38+j*1.55),.174),(13.9,.014,.003),m['walnut'],bevel=0)
            for axis in (0,1):
                for j in range(13):
                    pos=(sx*4.33,sy*(4.6+j*1.0),.105) if axis==0 else (sx*(4.6+j*1.0),sy*4.33,.105)
                    b.box('Granite curb block',pos,(.20,.98,.25) if axis==0 else (.98,.20,.25),m['pale_concrete'],bevel=.015)
    white=surface('Weathered thermoplastic lane paint',(219,220,204),.86,180,.004)
    yellow=surface('Street centreline yellow',(222,178,46),.88,150,.003)
    for axis in (0,1):
        for side in (-1,1):
            for lane in (-.11,.11):
                b.box('Double yellow centreline',(lane,side*12,.006) if axis==0 else (side*12,lane,.006),(.075,15,.01) if axis==0 else (15,.075,.01),yellow,bevel=0)
            for j in range(8):
                pos=(-3.5+j,side*5.0,.007) if axis==0 else (side*5.0,-3.5+j,.007)
                b.box('Zebra crossing stripe',pos,(.56,1.3,.013) if axis==0 else (1.3,.56,.013),white,bevel=0)
            b.box('Traffic stop line',(side*2.10,-side*6.05,.01) if axis==0 else (-side*6.05,-side*2.10,.01),
                  (3.85,.19,.014) if axis==0 else (.19,3.85,.014),white,bevel=0)
    # Urban facades, windows, shopfronts and drainpipes, beyond the clear roads.
    for bx,by,w,d,height,color in [(-10,11,8,7,10,(181,169,148)),(10,11,8,7,14,(148,164,158)),(12,-11,7,8,9,(172,139,111))]:
        stucco=surface('Facade '+str((bx,by)),color,.88,40,.007)
        b.box('Street building',(bx,by,height/2),(w,d,height),stucco,bevel=.04)
        front=by-d/2-.03
        for level in range(1,int(height/2.3)):
            for k in range(3):
                x=bx-w*.32+k*w*.32;z=level*2.25+1.1
                b.box('Window stone surround',(x,front,z),(1.58,.14,1.88),m['cream_ptd'],bevel=.02)
                b.box('Reflective building glazing',(x,front-.09,z),(1.35,.025,1.61),b.mat('Street window blue grey',(86,111,126),.12,.58))
                b.box('Window mullion',(x,front-.12,z),(.045,.055,1.65),m['alu'])
                b.box('Window projecting sill',(x,front-.16,z-.97),(1.70,.34,.10),m['cream_ptd'])
        b.box('Shopfront glass',(bx,front-.03,1.45),(w-.75,.07,2.5),b.mat('Shopfront reflection',(72,95,105),.15,.48))
        for dx in (-w*.35,0,w*.35):b.box('Shopfront frame',(bx+dx,front-.10,1.5),(.075,.07,2.65),m['black_ptd'])
        b.box('Shop awning',(bx,front-.55,3.02),(w+.1,1.1,.18),m['green'],bevel=.03)
        b.cyl('Facade rainwater downpipe',(bx+w/2-.2,front-.11,height/2),.055,height,m['steel'])
    for x,y in [(-6.5,7.3),(7.2,10.7)]:
        b.cyl('Street tree trunk',(x,y,1.4),.16,2.8,m['walnut'])
        for dx,dy,z,r in [(-.6,0,3.1,1.0),(.55,.25,3.35,1.0),(0,-.35,3.8,1.1)]:
            leaf=b.sphere('Street tree leafy crown',(x+dx,y+dy,z),r,surface('Urban tree leaves',(57,86,34),.94,40,.10),scale=(1,1,1.2))
        b.box('Street tree grate',(x,y,.19),(1.25,1.25,.025),m['black_ptd'],bevel=.015)
    signal_unit('A',(1.65,5.9,0),0,P['signals'][0],m,api)
    signal_unit('B',(5.9,-1.65,0),-math.pi/2,P['signals'][1],m,api)
    b.box('Signal controller cabinet',(6.8,6.7,.79),(.80,.62,1.28),m['alu'],bevel=.035)
    b.box('Controller cabinet door',(6.8,6.365,.79),(.70,.025,1.14),m['steel'],bevel=.015)
    b.cyl('Street sign pole',(-4.8,5.0,2.6),.050,5.2,m['steel'])
    b.box('Street name sign',(-4.8,5.0,4.82),(1.8,.06,.34),m['green'],bevel=.018)
    b.text('Street name','OAK STREET',(-4.8,4.958,4.82),.16,m['paperwhite'],plane='XZ')
    north=sedan('Northbound silver car',(1.75,-8.7,0),math.pi/2,(133,149,158),m)
    east=sedan('Eastbound burgundy car',(-12,-1.75,0),0,(119,40,36),m)
    sedan('Waiting cream car',(1.75,-14.0,0),math.pi/2,(184,179,158),m)
    sedan('North street parked car',(-1.75,13.5,0),-math.pi/2,(47,69,91),m)
    switch=next(i for i,v in enumerate(P['signals'][0]['red']) if not v);paths=[]
    for f in range(P['frames']):
        t=max(0,(f-switch)/P['fps']);north.location=(1.75,-8.7+min(11,1.8*t*t),0)
        # The cross-traffic car clears the crossing well before its signal turns red.
        east.location=(-12+min(28,f/P['fps']*7),-1.75,0)
        north.keyframe_insert('location',frame=f+1);east.keyframe_insert('location',frame=f+1)
        for car,distance in [(north,north.location.y+8.7),(east,east.location.x+12)]:
            for wheel in car.children:
                if wheel.name.startswith('Wheel assembly'):
                    wheel.rotation_euler.y=distance/.38;wheel.keyframe_insert('rotation_euler',frame=f+1)
        paths.append(dict(north=list(north.location),east=list(east.location)))
    return ((-10,-11,11,12,8),dict(camera_spec=dict(location=[-15,-20,10.5],target=[1.5,1.5,3.0],projection='PERSP',lens=49),
        outdoor_landscape=True,camera_background_rgb=[168,184,193],frame_cache='all',signals=P['signals'],countdown_start=P['countdown_start'],
        lamp_switch_frame=switch,car_paths=paths,
        rendered_prompt='A detailed daylight street intersection seen from a close three-quarter perspective. Real traffic lights have galvanized masts, black backplates, deep sun visors, prismatic lenses and bright countdown displays mounted directly underneath. Signal A and perpendicular signal B retain the exact native red/green states and every visible countdown value. Asphalt grain, worn centre lines, zebra crossings, curbs, paved sidewalks, glazed shopfronts, street signs, trees and detailed cars establish a real street. Cross traffic clears while B is green; the waiting northbound car begins moving only after A turns green.',
        fidelity_note='Native lamp and countdown states are retained frame for frame, including the source initial hold and hidden countdown displays after switching. The inactive amber lenses add recognizable signal hardware without introducing an unobserved traffic phase.'),'leadenhall_market_2k.hdr',.75)


BUILDERS={'street_signal_countdown':scene}
