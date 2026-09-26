"""Whole-image dissolves of rigid opaque objects, including their contact shadows."""
import hashlib
import json
import bpy
import numpy as np


def render(scene, records, frame, dest, cache):
    values={r['root']:r['alpha'][frame-1] for r in records}
    partial=[name for name,a in values.items() if 0<a<1]
    on={name:a==1 for name,a in values.items()}
    if not partial:states=[(1.0,on)]
    elif len(partial)==2 and any(r.get('exclusive') for r in records) and abs(sum(values[n] for n in partial)-1)<1e-9:
        a,c=partial;left=dict(on);right=dict(on);left[a]=True;right[c]=True
        states=[(values[a],left),(values[c],right)]
    else:
        from itertools import product
        states=[]
        for bits in product((False,True),repeat=len(partial)):
            visibility=dict(on);weight=1.0
            for name,active in zip(partial,bits):
                visibility[name]=active;weight*=values[name] if active else 1-values[name]
            if weight>0:states.append((weight,visibility))
    buffer=None
    scene.render.image_settings.file_format='OPEN_EXR';scene.render.image_settings.color_depth='32'
    temporary=dest.parent.parent/'dissolve-passes';temporary.mkdir(exist_ok=True)
    for weight,visibility in states:
        state=[]
        for r in records:
            root=bpy.data.objects[r['root']];active=visibility[root.name]
            for ob in [root,*root.children_recursive]:ob.hide_render=not active
            state.append([root.name,active,[round(v,7) for row in root.matrix_world for v in row] if active else None])
        key=hashlib.sha256(json.dumps(state).encode()).hexdigest()
        path=temporary/(key+'.exr')
        if key not in cache:
            scene.render.filepath=str(path);bpy.ops.render.render(write_still=True);cache[key]=path
        im=bpy.data.images.load(str(path),check_existing=False)
        pixels=np.empty(len(im.pixels),dtype=np.float32);im.pixels.foreach_get(pixels)
        buffer=pixels*weight if buffer is None else buffer+pixels*weight
        bpy.data.images.remove(im)
    scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_depth='8'
    output=bpy.data.images.new('Whole-object dissolve output',scene.render.resolution_x,scene.render.resolution_y,alpha=True,float_buffer=True)
    output.pixels.foreach_set(buffer);output.save_render(str(dest),scene=scene);bpy.data.images.remove(output)
