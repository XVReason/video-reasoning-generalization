"""O-18: glass refraction on a real optical breadboard with measured ray trace."""
import math
import bpy
import render_designs as b
from scene_objects import surface, xy


def scene(P,m,api):
    start=xy(P['ray_start']);hit=xy(P['ray_hit']);n=P['optical_coefficient']
    distance=math.dist(start,hit);incoming=[(hit[k]-start[k])/distance for k in (0,1)]
    outgoing=[incoming[0]/n,-math.sqrt(1-(incoming[0]/n)**2)]
    ts=[(v-hit[k])/outgoing[k] for k in (0,1) if abs(outgoing[k])>1e-9
        for v in (-6,6) if (v-hit[k])/outgoing[k]>0]
    end=[hit[k]+outgoing[k]*min(ts) for k in (0,1)]
    b.box('Optics laboratory workbench',(0,0,-.37),(17,17,.46),m['cream_ptd'],bevel=.06)
    bread=surface('Brushed anodized optical breadboard',(56,66,73),.46,90,.002)
    b.box('Optical breadboard',(0,0,-.06),(14.0,14.2,.20),bread,bevel=.045)
    for ix in range(-13,14):
        for iy in range(-13,14):
            x=ix*.5;y=iy*.5
            if abs(x)>6.05 or abs(y)>6.05:b.cyl('Tapped breadboard socket',(x,y,.043),.029,.007,m['black'],vertices=12)
    paper=surface('Matte ray measurement sheet',(218,222,214),.96,160,.001)
    b.box('Ray measurement sheet',(0,0,.047),(12.15,12.15,.012),paper,bevel=0)
    fine=surface('Measurement grid ink',(167,183,178),.95,180,.0004)
    for j in range(-12,13):
        b.tube('Half-unit scale',[(-6,j*.5,.055),(6,j*.5,.055)],.0025,fine)
        b.tube('Half-unit scale',[(j*.5,-6,.055),(j*.5,6,.055)],.0025,fine)
    # A solid glass specimen, visibly thicker than its printed measurement sheet.
    glass=b.mat('Laboratory glass n='+str(n),(211,233,228),.075,transmission=.97)
    bsdf=next(node for node in glass.node_tree.nodes if node.type=='BSDF_PRINCIPLED')
    bsdf.inputs['IOR'].default_value=n;bsdf.inputs['Specular IOR Level'].default_value=0
    nodes=glass.node_tree.nodes;links=glass.node_tree.links
    transmission=nodes.new('ShaderNodeBsdfRefraction');transmission.inputs['Color'].default_value=(.98,1,.99,1)
    transmission.inputs['IOR'].default_value=n;transmission.inputs['Roughness'].default_value=.004
    reflect=nodes.new('ShaderNodeBsdfGlossy');reflect.inputs['Roughness'].default_value=.10
    coated=nodes.new('ShaderNodeMixShader');coated.inputs[0].default_value=.012
    links.new(transmission.outputs[0],coated.inputs[1]);links.new(reflect.outputs[0],coated.inputs[2])
    links.new(coated.outputs[0],next(v for v in nodes if v.type=='OUTPUT_MATERIAL').inputs['Surface'])
    b.box('Thick polished glass demonstration block',(0,(hit[1]-6)/2,.28),
          (12,hit[1]+6,.44),glass,bevel=.012)
    for x in (-5.85,5.85):
        b.box('Glass retaining shoe',(x,-5.9,.19),(.40,.42,.29),m['black_ptd'],bevel=.025)
        b.cyl('Knurled clamp screw',(x,-5.9,.38),.095,.15,m['steel'])
        b.box('Slotted clamp screw head',(x,-5.9,.462),(.13,.015,.003),m['black'])
    # The physical laser points exactly toward the measured interface location.
    laser=b.root('Collimated ray-box laser');laser.location=(start[0]-.40*incoming[0],start[1]-.40*incoming[1],.28)
    laser.rotation_euler.z=math.atan2(incoming[1],incoming[0])
    b.cyl('Laser aluminium barrel',(-.28,0,0),.145,.80,m['black_ptd'],laser,axis='X',vertices=48)
    b.cyl('Laser focusing ring',(.07,0,0),.153,.13,m['alu'],laser,axis='X')
    b.cyl('Laser collimator lens',(.143,0,0),.095,.015,m['glassy'],laser,axis='X')
    b.box('Laser optical mount',(-.27,0,-.14),(.45,.43,.15),m['steel'],laser,bevel=.025)
    b.text('Laser serial label','LASER',(-.25,0,.15),.10,m['paperwhite'],laser)
    laser_mat=b.mat('Visible red laser scattering',(227,32,24),.3,emission=2.3)
    b.tube('Incident laser path',[(*start,.28),(*hit,.28)],.016,laser_mat)
    guide=b.mat('Projected prediction annotation',(239,62,26),.48,emission=1.1)
    prediction=b.tube('Progressive refracted ray trace',[(*hit,.515),(*end,.515)],.022,guide)
    progress=[]
    for f in range(P['frames']):
        u=max(0,min(1,(f-5)/(P['frames']-11)));progress.append(u)
        prediction.data.bevel_factor_end=u;prediction.data.keyframe_insert('bevel_factor_end',frame=f+1)
        api.set_visible(prediction,f>5,f+1)
    # Draw the same line inside the transparent specimen as it is measured.
    beam=b.tube('Measured refracted ray within glass',[(*hit,.28),(*end,.28)],.012,laser_mat)
    for f in range(P['frames']):api.set_visible(beam,f==P['frames']-1,f+1)
    for k in range(-6,7):
        y=hit[1]+k*.23
        b.tube('Printed dashed interface normal',[(hit[0],y,.522),(hit[0],y+.11,.522)],.007,m['black_ptd'])
    # Degree arc is printed on the specimen's removable measurement film.
    arc=[(hit[0]+1.4*math.sin(j*math.pi/180),hit[1]+1.4*math.cos(j*math.pi/180),.523) for j in range(-85,86)]
    b.tube('Protractor arc',arc,.008,m['black_ptd'])
    for deg in range(-80,81,10):
        angle=math.radians(deg)
        b.tube('Protractor angle tick',[(hit[0]+v*math.sin(angle),hit[1]+v*math.cos(angle),.524) for v in (1.32,1.47)],.008,m['black_ptd'])
    b.text('Air medium label','AIR  n = 1.00',(3.8,2.9,.06),.20,m['black_ptd'])
    b.text('Glass sample index','GLASS  n = '+str(n),(-3.9,-5.5,.525),.25,m['black_ptd'])
    b.box('Ray endpoint measurement scale',(6.23,-3.1,.28),(.20,5.8,.48),m['cream_ptd'])
    for j in range(26):b.box('Scale graduation',(6.125,-5.7+j*.2,.535),(.16 if j%5==0 else .09,.012,.01),m['black_ptd'],bevel=0)
    # Recognizable equipment at the back of the bench gives the apparatus context.
    b.box('Lab power supply',(3.75,7.0,.69),(2.3,1.15,1.4),m['cream_ptd'],bevel=.08)
    b.box('Power supply display',(3.48,6.40,.89),(1.1,.035,.48),m['black'])
    b.text('Laser supply voltage','5.00 V',(3.48,6.367,.89),.19,b.mat('Green supply digits',(92,194,111),.5,emission=.5),plane='XZ')
    for x in (4.32,4.61):b.cyl('Power supply knob',(x,6.36,.49),.11,.10,m['black'],axis='Y')
    b.tube('Laser power lead',[(4.55,6.39,.35),(4.8,6.0,.14),(-5.9,6.2,.12),(laser.location.x-.3,laser.location.y,.15)],.023,m['black'])
    b.box('Closed laboratory notebook',(-3.4,7.0,.09),(2.4,1.6,.12),m['black_ptd'],bevel=.035)
    b.box('Notebook page block',(-3.4,7,.16),(2.3,1.5,.05),m['paperwhite'])
    b.text('Optical bench title','GLASS REFRACTION',(-3.4,7,.19),.16,m['black'])
    b.box('Laboratory rear wall',(0,9.0,3),(25,.20,6.5),m['cream_ptd'])
    return ((-7.0,-6.7,7.0,7.8,1.5),dict(perspective_elevation=61,frame_cache='all',
        optical_coefficient=n,source_ray_start=P['ray_start'],source_ray_hit=P['ray_hit'],
        incident_direction=incoming,outgoing_direction=outgoing,outgoing_endpoint_world=end,
        medium='solid laboratory glass specimen',law='Snell',ray_progress=progress,glass_ior=n,
        rendered_prompt='A real optics laboratory bench with a drilled optical breadboard, mounted collimated laser, thick polished glass specimen, printed protractor, endpoint scale and power supply. The glass is labelled with its sample-specific refractive index. Extend the predicted transmitted-ray annotation from the measured interface toward the edge, bending toward the normal according to Snell law. The laser colour stays red on both sides; the growing trace is a measurement annotation. A perspective camera reveals the glass thickness and mounting hardware.'),
        'art_studio_2k.hdr',.48)


BUILDERS={'optical_breadboard_refraction':scene}
