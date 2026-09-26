"""A source-faithful mountain ridgeline in a natural alpine landscape."""
import hashlib
import json
import math
import random
import bpy
from mathutils import Vector
import kits as K
import render_designs as b
import stage as st


def mountain_scene(P,m,api):
    profile=P['profile'];scale=12/(profile[-1][0]-profile[0][0]);cx=(profile[0][0]+profile[-1][0])/2
    base=max(q[1] for q in profile)+45
    def xz(q):return ((q[0]-cx)*scale,(base-q[1])*scale+.18)
    ridge=[xz(q) for q in profile];maxh=max(z for x,z in ridge)
    # Keep annotated summit landmarks fixed; relief grows down front and back.
    xs=[q[0] for q in ridge];hs=[q[1] for q in ridge]
    peaks=[]
    for frame in P['red_annotations']:
        for item in frame or []:
            point=xz(item['center'])
            if all(abs(point[0]-other[0])>.08 for other in peaks):peaks.append(point)
    landmarks=sorted([ridge[0]]+peaks+[ridge[-1]])
    def height_at(x):
        if x<landmarks[0][0]:return max(.08,landmarks[0][1]*(1-(landmarks[0][0]-x)/14))
        if x>landmarks[-1][0]:return max(.08,landmarks[-1][1]*(1-(x-landmarks[-1][0])/14))
        for a,c in zip(landmarks,landmarks[1:]):
            if a[0]<=x<=c[0]:
                midpoint=(a[0]+c[0])/2
                valley=max(.10,min(a[1],c[1])-.24*(c[0]-a[0]))
                if x<=midpoint:
                    u=(x-a[0])/max(1e-9,midpoint-a[0]);u=u*u*(3-2*u)
                    return a[1]*(1-u)+valley*u
                u=(x-midpoint)/max(1e-9,c[0]-midpoint);u=u*u*(3-2*u)
                return valley*(1-u)+c[1]*u
        return ridge[-1][1]
    def terrain_z(x,y):
        u=max(0,1-abs(y)/13)
        sigma=abs(y)*.14
        x=x+.24*math.sin(y*.83)*min(1,abs(y))
        weights=[math.exp(-.5*k*k/2.0) for k in range(-3,4)]
        blurred=sum(height_at(x+k*sigma)*weight for k,weight in zip(range(-3,4),weights))/sum(weights)
        relief=(.14*math.sin(x*3.1+y*2)+.09*math.sin(x*9-y*3.3))*math.sin(math.pi*u)
        return .08+(blurred-.08)*u**1.35+relief
    rock=b.mat('Weathered alpine limestone',(117,120,111),.94)
    n,links=rock.node_tree.nodes,rock.node_tree.links
    tc=n.new('ShaderNodeTexCoord');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=8;noise.inputs['Detail'].default_value=5;noise.inputs['Roughness'].default_value=.8
    links.new(tc.outputs['Object'],noise.inputs['Vector'])
    ramp=n.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=b.rgba((24,28,26));ramp.color_ramp.elements[0].position=.24
    ramp.color_ramp.elements[1].color=b.rgba((102,108,94));ramp.color_ramp.elements[1].position=.78
    links.new(noise.outputs['Fac'],ramp.inputs['Fac']);links.new(ramp.outputs['Color'],n.get('Principled BSDF').inputs['Base Color'])
    bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.72;bump.inputs['Distance'].default_value=.065
    links.new(noise.outputs['Fac'],bump.inputs['Height']);links.new(bump.outputs['Normal'],n.get('Principled BSDF').inputs['Normal'])
    grass=b.pbr('Grass004',(66,86,35),.75)
    b.box('Continuous alpine valley ground',(0,-13,-.075),(200,170,.20),grass)
    snow=b.pbr('Snow011',(226,237,239),.65)
    xx=sorted(set([-18+i*.15 for i in range(80)]+xs+[x for x,z in peaks]+[6.15+i*.15 for i in range(80)]))
    yy=[-13+j*.325 for j in range(81)]
    vertices=[(x,y,terrain_z(x,y)) for y in yy for x in xx];faces=[];width=len(xx)
    for j in range(len(yy)-1):
        for i in range(width-1):
            a=j*width+i;faces.extend(((a,a+1,a+width),(a+1,a+width+1,a+width)))
    terrain=b.mesh('Continuous alpine ridge and valley',vertices,faces,rock)
    terrain.data.materials.append(grass);terrain.data.materials.append(snow)
    for face in terrain.data.polygons:
        z=sum(vertices[v][2] for v in face.vertices)/len(face.vertices)
        x=sum(vertices[v][0] for v in face.vertices)/len(face.vertices)
        y=sum(vertices[v][1] for v in face.vertices)/len(face.vertices)
        # Irregular snow patches above the treeline; avoid a uniform painted cap.
        line=.87*maxh+.11*math.sin(x*5+y*3)
        snow_patch=math.sin(x*3.4+y*1.3)+.5*math.sin(x*7.2-y*3.2)>.5
        face.material_index=2 if z>line and face.normal.z>.60 and snow_patch else 1 if z<maxh*.32+.13*math.sin(x*4+y) and face.normal.z>.40 else 0
    rng=random.Random(202)
    bark=st.a.surface('Alpine pine bark',(75,58,40),.93,36,.3)
    needles=[st.a.surface('Pine needles '+str(i),c,.93,65,.25) for i,c in enumerate(((32,55,29),(42,64,34),(51,74,37)))]
    for i in range(120):
        x=rng.uniform(-9,9);y=rng.uniform(-10,-4.8);z=terrain_z(x,y);height=rng.uniform(.25,.70)
        b.cyl('Pine trunk',(x,y,z+height*.46),height*.035,height*.93,bark)
        verts=[];faces=[]
        for layer in range(7):
            h=height*(.18+layer*.11);radius=height*(.26-layer*.025)
            for branch in range(9):
                angle=math.tau*(branch/9+layer*.03);length=radius*rng.uniform(.75,1.12)
                center=(x+length*.55*math.cos(angle),y+length*.55*math.sin(angle),z+h)
                base_i=len(verts)
                verts.extend([(x,y,z+h+.10*height),(x+length*math.cos(angle-.24),y+length*math.sin(angle-.24),z+h-.08*height),(x+length*1.08*math.cos(angle),y+length*1.08*math.sin(angle),z+h-.04*height),(x+length*math.cos(angle+.24),y+length*math.sin(angle+.24),z+h-.08*height)])
                faces.extend(((base_i,base_i+1,base_i+2),(base_i,base_i+2,base_i+3)))
        b.mesh('Layered evergreen branches',verts,faces,needles[i%3])
    for i in range(45):
        x=rng.uniform(-9,9);y=rng.uniform(-10,-5);z=terrain_z(x,y);radius=rng.uniform(.025,.09)
        b.sphere('Weathered valley boulder',(x,y,z+radius*.3),radius,rock,scale=(1.4,.8,.7))
    # Native marker timing and locations, placed directly on the measured ridge.
    markers=[]
    for f,items in enumerate(P['red_annotations']):
        for item in items or []:
            q=item['center'];found=next((v for v in markers if math.dist(v['center'],q)<8),None)
            if found is None:found=dict(center=q,size=item['size'],first_frame=f+1,frames=[]);markers.append(found)
            found['frames'].append(f+1)
    red=b.mat('Mountain peak annotation red',(238,22,12),.4,emission=.75)
    target=Vector((0,0,maxh*.60));distance=max(19,maxh*2.2)
    location=Vector((0,-distance,maxh*.60+distance*.13))
    for i,marker in enumerate(markers):
        x,z=xz(marker['center']);center=Vector((x,-.012,z));radius=max(max(marker['size'])*scale/2,.15)
        ring=b.torus('Local peak annotation '+str(i),center,radius,.018,red,axis='Y')
        # Camera-facing ring centered at the true crest prevents perspective offsets.
        ring.rotation_euler=(location-center).to_track_quat('Z','Y').to_euler()
        dot=b.sphere('Peak center '+str(i),center,.025,red)
        marker['world_center']=list(center)
        for f in range(P['frames']):
            for ob in (ring,dot):api.set_visible(ob,f+1 in marker['frames'],f+1)
    return ((-6.5,-11,6.5,5,maxh+.5),dict(camera_spec=dict(location=list(location),target=list(target),projection='PERSP',lens=50),
        outdoor_landscape=True,profile=profile,profile_sha256=hashlib.sha256(json.dumps(profile).encode()).hexdigest(),
        mountain_static=True,mesh_vertex_count=len(vertices),peak_markers=markers,units_per_px=scale,
        rendered_prompt='A fixed view across a natural alpine valley shows weathered rock faces, patches of snow, forested lower slopes, meadow vegetation, scattered boulders and distant mountains under open sky. Red circles appear at every local peak of the foreground ridgeline, centered on the exact measured summit. The mountains remain completely still.',
        ridge_landmarks=landmarks,
        fidelity_note='Exact native summit positions, count, relative heights and marker timing are preserved. Broad natural saddles replace the deep graph-shaped gaps; this static adaptation changes the intervening valley profile without moving the marked peaks.'),
        'alps_field_2k.hdr',1.1)
