"""O-9: scaling is an image-editing operation on a physical bakery tablet."""
import hashlib
import math
import random
from pathlib import Path
import bpy
import render_designs as b
from scene_objects import surface
from scene_props import cutout


def inside(point,polygon):
    x,y=point;hit=False
    for a,c in zip(polygon,polygon[1:]+polygon[:1]):
        if (a[1]>y)!=(c[1]>y) and x<(c[0]-a[0])*(y-a[1])/(c[1]-a[1])+a[0]:hit=not hit
    return hit


def photograph(o,m,source_hash):
    scene=bpy.context.scene
    before=set(scene.objects)
    old_camera=scene.camera
    settings=dict(resolution_x=scene.render.resolution_x,resolution_y=scene.render.resolution_y,
        filepath=scene.render.filepath,film_transparent=scene.render.film_transparent)
    spp=scene.cycles.samples;world=scene.world
    color=scene.render.image_settings.color_mode
    scale=.018
    points=[(x*scale,-y*scale) for x,y in o['review_local_polygon']]
    holes=[[(x*scale,-y*scale) for x,y in h] for h in o['review_holes']]
    root=b.root('Cookie for still photograph')
    dough=surface('Golden sugar cookie crumb',(195,140,72),.86,90,.010)
    body=cutout('Baked cookie with native silhouette',points,holes,.01,.145,dough,root)
    mod=body.modifiers.new('Soft baked edges','BEVEL');mod.width=.018;mod.segments=3
    icing=surface('Blue royal icing',o['rgb'],.38,130,.004)
    top=cutout('Hand iced cookie',[(x*.96,y*.96) for x,y in points],holes,.143,.170,icing,root)
    mod=top.modifiers.new('Rounded icing edge','BEVEL');mod.width=.018;mod.segments=3
    pipe=b.mat('Piped blue sugar icing',(94,160,195),.44)
    b.tube('Piped icing perimeter',[(x*.92,y*.92,.181) for x,y in points+[points[0]]],.012,pipe,root)
    rng=random.Random(o['id']+source_hash)
    sugar=b.mat('Sugar crystals',(190,214,224),.64)
    for _ in range(150):
        x=rng.uniform(min(q[0] for q in points),max(q[0] for q in points))*.90
        y=rng.uniform(min(q[1] for q in points),max(q[1] for q in points))*.90
        if inside((x,y),points) and not any(inside((x,y),h) for h in holes):
            b.sphere('Icing sugar grain',(x,y,.174),rng.uniform(.004,.008),sugar,root,scale=(1,.8,.5))
    width=max(max(abs(q[0]),abs(q[1])) for q in points)*2.22
    cam=b.camera((0,0,8),(0,0,0),50);cam.data.type='ORTHO';cam.data.ortho_scale=width
    b.area('Cookie photo softbox',(-3,-2,7),500,4,(0,0,0))
    scene.world=bpy.data.worlds.new('Cookie photo soft fill');scene.world.use_nodes=True
    scene.world.node_tree.nodes.get('Background').inputs['Color'].default_value=(.7,.7,.7,1)
    scene.world.node_tree.nodes.get('Background').inputs['Strength'].default_value=.30
    scene.render.resolution_x=scene.render.resolution_y=384
    scene.render.film_transparent=True;scene.render.image_settings.color_mode='RGBA';scene.cycles.samples=32
    output=Path('/tmp')/('vbvr-cookie-'+source_hash[:12]+'-'+o['id']+'.png')
    scene.render.filepath=str(output);bpy.ops.render.render(write_still=True)
    photo_sha=hashlib.sha256(output.read_bytes()).hexdigest()
    for ob in set(scene.objects)-before:bpy.data.objects.remove(ob,do_unlink=True)
    scene.camera=old_camera;scene.world=world;scene.cycles.samples=spp
    for key,value in settings.items():setattr(scene.render,key,value)
    scene.render.image_settings.color_mode=color
    return output,width/scale,photo_sha


def photo_material(path,name):
    material=bpy.data.materials.new(name);material.use_nodes=True
    n=material.node_tree.nodes;l=material.node_tree.links;n.clear()
    out=n.new('ShaderNodeOutputMaterial');mix=n.new('ShaderNodeMixShader')
    transparent=n.new('ShaderNodeBsdfTransparent');emission=n.new('ShaderNodeEmission')
    image=n.new('ShaderNodeTexImage');image.image=bpy.data.images.load(str(path));image.interpolation='Linear'
    l.new(image.outputs['Color'],emission.inputs['Color']);emission.inputs['Strength'].default_value=.8
    l.new(image.outputs['Alpha'],mix.inputs[0]);l.new(transparent.outputs[0],mix.inputs[1]);l.new(emission.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface'])
    return material


def scene(P,m,api):
    # Bake faithful photographs before placing the tablet or background props.
    photos={i:photograph(P['objects'][i],m,P['source_sha256']) for i in (0,2)}
    b.box('Maple bakery countertop',(0,0,-.25),(17,15,.50),m['maple'],bevel=.08)
    b.box('Protective tablet cover',(0,0,.04),(12.1,10.25,.12),m['leather'],bevel=.16)
    b.box('Physical tablet aluminium body',(0,0,.17),(11.95,10.1,.20),m['alu'],bevel=.15)
    b.box('Tablet black bezel',(0,0,.278),(11.79,9.95,.035),m['black_ptd'],bevel=.12)
    white=b.mat('Matte tablet display white',(234,235,229),.58,emission=.25)
    b.box('Fixed tablet display',(0,0,.301),(11.26,9.32,.010),white,bevel=.03)
    b.cyl('Tablet front camera',(0,4.82,.301),.036,.014,m['black'])
    b.text('Tablet photo editing title','COOKIE PHOTO SIZING',(0,4.18,.313),.25,m['black_ptd'])
    b.text('Tablet row label','EXAMPLE',(0,3.60,.313),.16,m['black_ptd'])
    b.text('Tablet task row label','APPLY THE SAME SIZE CHANGE',(0,-.37,.313),.15,m['black_ptd'])
    b.text('Tablet footer','BAKERY  /  PHOTO EDITOR',(0,-4.15,.313),.13,m['black_ptd'])
    for y in (2.0,-2.15):
        b.tube('Onscreen scaling arrow',[(-.70,y,.319),(.70,y,.319)],.025,m['black_ptd'])
        b.mesh('Onscreen arrow head',[(.70,y,.32),(.47,y+.13,.32),(.47,y-.13,.32)],[(0,1,2)],m['black_ptd'])
    records=[];S=.017
    for i,o in enumerate(P['objects']):
        canonical=0 if i<2 else 2;original=P['objects'][canonical]
        path,span,sha=photos[canonical]
        size=span*S
        bpy.ops.mesh.primitive_plane_add(size=size,location=(-3.15 if i%2==0 else 3.15,2.0 if i<2 else -2.15,.322))
        plane=bpy.context.object;plane.name='Cookie photograph cell '+str(i)
        plane.data.materials.append(photo_material(path,plane.name))
        scales=[]
        for f,(dimensions,alpha) in enumerate(zip(o['sizes'],o['alpha']),1):
            # The image changes size on the screen; no physical cookie morphs.
            scale_x=dimensions[0]/original['review_size'][0]
            scale_y=dimensions[1]/original['review_size'][1]
            plane.scale=(scale_x,scale_y,1);plane.keyframe_insert('scale',frame=f)
            api.set_visible(plane,alpha>0,f);scales.append([scale_x,scale_y])
        records.append(dict(id=o['id'],source_polygon=o['review_local_polygon'],holes=o['review_holes'],
            photo_source_id=original['id'],photo_sha256=sha,sizes=o['sizes'],alpha=o['alpha'],
            display_scales=scales,center=list(plane.location),image_base_span=size))
    # Real bakery objects give context without obscuring the source comparison.
    b.cyl('Wooden rolling pin',(0,5.9,.20),.20,3.0,m['maple'],axis='X')
    for x in (-1.82,1.82):b.cyl('Rolling pin handle',(x,5.9,.20),.075,.64,m['walnut'],axis='X')
    b.box('Folded baker linen',(-6.8,1.9,.075),(1.05,2.5,.15),m['paperwhite'],bevel=.05)
    b.cyl('Flour storage jar',(6.70,3.65,.48),.55,.96,m['glassy'])
    b.cyl('Flour in jar',(6.70,3.65,.32),.50,.60,surface('White flour',(219,211,191),.95,90,.009))
    b.cyl('Flour jar wood lid',(6.70,3.65,1.0),.57,.09,m['maple'])
    b.cyl('Tablet stylus',(6.55,-1.7,.045),.045,2.1,m['paperwhite'],axis='Y')
    return ((-7.15,-5.3,7.35,6.3,1.0),dict(frame_cache='all',perspective_elevation=74,
        screen_image_scaling=True,objects=records,source_shape_audit=P['input_audit'],
        rendered_prompt='On a real tablet on a detailed bakery counter, blue-iced cookie photographs demonstrate a size-scaling analogy. The top row shows the example; the bottom-right cookie photograph appears and resizes to match the source sequence. All cutouts and concave edges remain intact. The tablet and kitchen props remain rigid and stationary.',
        fidelity_note='Source visibility and image width/height traces are replayed exactly. Real cookie photographs are resized within separate tablet cells; physical objects never shrink or merge. The four-cell display is arranged more closely for legibility.'),
        'art_studio_2k.hdr',.65)


BUILDERS={'cookie_photo_scaling':scene}
