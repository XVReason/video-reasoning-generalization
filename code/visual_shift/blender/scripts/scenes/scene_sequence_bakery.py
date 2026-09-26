"""O-58/59/60: source-shaped iced shortbread in a close perspective bakery."""
import math
import random
import bpy
import numpy as np
import render_designs as b
from scene_props import cutout
from scene_objects import surface


def food(root,poly,holes,color,m,seed):
    dough=surface('Baked shortbread crumb '+seed,(185,119,55),.82,110,.012)
    nodes=dough.node_tree.nodes;links=dough.node_tree.links
    shader=next(n for n in nodes if n.type=='BSDF_PRINCIPLED')
    noise=nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=21;noise.inputs['Detail'].default_value=3
    ramp=nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].position=.22;ramp.color_ramp.elements[0].color=b.rgba((127,67,24))
    ramp.color_ramp.elements[1].position=.79;ramp.color_ramp.elements[1].color=b.rgba((230,178,107))
    links.new(noise.outputs['Fac'],ramp.inputs[0]);links.new(ramp.outputs[0],shader.inputs['Base Color'])
    body=cutout('Golden baked biscuit with open cutouts',poly,holes,.017,.135,dough,root)
    bevel=body.modifiers.new('Soft baked edge','BEVEL');bevel.width=.0035;bevel.segments=2
    icing=surface('Royal icing '+seed,color,.34,180,.0018)
    cap=cutout('Piped royal icing',poly,holes,.129,.150,icing,root)
    bevel=cap.modifiers.new('Rounded icing surface','BEVEL');bevel.width=.0018;bevel.segments=2
    for loop in [poly,*holes]:
        b.tube('Rounded piped icing rim',[(x,y,.150) for x,y in loop+[loop[0]]],.0035,icing,root)
    rng=random.Random(seed)
    # Tiny shallow pores on the baked edge, all attached to the same biscuit.
    for j in range(22):
        i=rng.randrange(len(poly));a=poly[i];c=poly[(i+1)%len(poly)];t=rng.random()
        x=a[0]+t*(c[0]-a[0]);y=a[1]+t*(c[1]-a[1])
        b.sphere('Biscuit toasted crumb',(x,y,rng.uniform(.028,.112)),.004,dough,root,scale=(1,1,.7))


def bakery(m,width,cy):
    b.box('Baker solid maple counter',(0,cy,-.23),(max(14,width+3),10,.46),m['maple'],bevel=.07)
    linen=surface('Cream woven pastry linen',(216,204,180),.98,230,.008)
    b.box('Folded linen beside pastries',(-width*.37,cy-1.55,.06),(1.55,.78,.12),linen,bevel=.04)
    for j in range(6):b.tube('Woven towel stripe',[(-width*.37-.70+j*.26,cy-1.88,.125),(-width*.37-.70+j*.26,cy-1.22,.125)],.007,m['blue'])
    b.cyl('Floured maple rolling pin',(-width*.26,cy+2.08,.21),.21,2.15,m['maple'],axis='X')
    for x in (-width*.26-1.31,-width*.26+1.31):b.cyl('Rolling pin walnut grip',(x,cy+2.08,.21),.077,.50,m['walnut'],axis='X')
    bowl=b.root('Ceramic bowl of flour',(width*.37,cy+2.15,.01))
    b.lathe('Deep white ceramic bowl',[(0,0),(0,.34),(.13,.46),(.55,.73),(.62,.74),(.64,.71),(.57,.66),(.20,.38),(.15,0)],m['cream_ptd'],bowl)
    flour=surface('Powdered flour',(224,212,187),.97,150,.009)
    b.lathe('Flour mound',[(.17,0),(.20,.35),(.39,.55),(.44,.26),(.46,0)],flour,bowl)
    b.box('Stainless steel bench scraper',(width*.36,cy-1.57,.07),(1.23,.60,.025),m['steel'],bevel=.014)
    b.cyl('Scraper wooden handle',(width*.36,cy-1.85,.13),.075,1.27,m['walnut'],axis='X')
    rng=random.Random(13)
    for j in range(80):
        x=rng.uniform(width*.24,width*.46);y=rng.uniform(cy+1.2,cy+2.9)
        b.sphere('Flour dust beside bowl',(x,y,.01),rng.uniform(.004,.018),flour,scale=(1,1,.25))
    b.box('Bakery tiled wall',(0,cy+4.6,7.0),(40,.14,15),m['cream_ptd'])
    b.box('Kitchen floor',(0,0,-3.3),(60,60,.2),m['walnut'])
    b.box('Counterfront cabinetry',(0,cy,-1.8),(max(14,width+3)-.15,9.8,3.1),m['cream_ptd'],bevel=.05)
    for x in np.arange(-7,8,1.5):
        b.box('Cabinet door seam',(x,cy-4.92,-1.8),(.025,.02,2.8),m['walnut'],bevel=0)
        b.box('Cabinet drawer pull',(x+.7,cy-5.01,-.8),(.6,.10,.06),m['steel'],bevel=.02)
    for x in range(-15,16):b.box('Subway tile vertical joint',(x,cy+4.52,2.4),(.015,.009,5.2),m['paperwhite'],bevel=0)
    for z in np.arange(.2,5,.52):b.box('Subway tile horizontal joint',(0,cy+4.51,z),(30,.009,.015),m['paperwhite'],bevel=0)
    b.box('Oak kitchen shelf',(0,cy+4.1,2.8),(11,.85,.16),m['walnut'],bevel=.025)
    for i,(x,h) in enumerate([(-3.8,.72),(-2.5,.91),(2.9,.83),(4,.63)]):
        b.cyl('Glazed pantry canister',(x,cy+4.08,2.88+h/2),.37,h,m['cream_ptd'])
        b.cyl('Canister wooden lid',(x,cy+4.08,2.91+h),.395,.07,m['maple'])
        b.text('Pantry label',['FLOUR','SUGAR','COCOA','TEA'][i],(x,cy+3.70,2.94+h/2),.105,m['black_ptd'],plane='XZ')


def scene(P,m,api):
    # One uniform world transform applies equally to each silhouette and route.
    scale=.022;GEOM=scale*1.55;ptsall=[]
    for o in P['objects']:
        for x,y in o['path']:ptsall.append(((x-512)*scale,(512-y)*scale))
    xs,ys=zip(*ptsall);cx=(min(xs)+max(xs))/2;cy=(min(ys)+max(ys))/2
    width=max(xs)-min(xs)+1.75;bakery(m,width,cy)
    b.box('Walnut pastry serving board',(cx,cy,.003),(width,2.70,.035),m['walnut'],bevel=.055)
    parchment=surface('Natural baking parchment',(222,212,184),.92,210,.002)
    b.box('Baking parchment on serving board',(cx,cy,.026),(width-.17,2.53,.011),parchment,bevel=.020)
    records=[];dissolves=[]
    for o in P['objects']:
        root=b.root('Rigid iced biscuit '+o['id']);poly=[(x*GEOM,-y*GEOM) for x,y in o['review_local_polygon']]
        holes=[[(x*GEOM,-y*GEOM) for x,y in h] for h in o['review_holes']]
        food(root,poly,holes,o['rgb'],m,P['family']+P['sample']+o['id'])
        for f,q in enumerate(o['path'],1):
            root.location=((q[0]-512)*scale,(512-q[1])*scale,.034);root.keyframe_insert('location',frame=f)
        dissolves.append(dict(root=root.name,alpha=o['review_alpha'],exclusive=P['family']=='O-60'))
        records.append(dict(id=o['id'],source_polygon=o['review_local_polygon'],holes=o['review_holes'],path=o['path'],rgb=o['rgb'],
                            alpha=o['review_alpha'],geometry_scale=GEOM,path_scale=scale,constant_geometry=True))
    return ((min(xs)-.42,cy-1.05,max(xs)+.42,cy+1.30,.90),dict(perspective_elevation=44,frame_cache='all',
        units_per_px=scale,objects=records,dissolve_objects=dissolves,
        initial_count=sum(o['review_alpha'][0]>0 for o in P['objects']),final_count=sum(o['review_alpha'][-1]>0 for o in P['objects']),
        native_edit_timing=P['review_edit_timing'],fixed_geometry=True,
        rendered_prompt='Close perspective view of real iced shortbread on parchment on a wooden bakery counter. Golden porous baked sides, rounded royal icing and real open cutouts match the source silhouettes. Keep every biscuit rigid and preserve native sequence order, color and planar movement. The source fade is a whole-image editing dissolve, including all biscuit parts and their shadows. Replacement pastries are rendered in separate states, never physically fused. A rolling pin, flour bowl, woven towel, steel scraper and labeled pantry shelf establish a detailed kitchen.',
        visibility_note='Whole rendered-state film dissolves preserve native edit semantics; no transparent intersecting solids. The camera looks down at 44 degrees and the biscuits are enlarged 1.55x against their native spacing for legibility; order, position and timing are untouched.'),
        'art_studio_2k.hdr',.68)

BUILDERS={'perspective_bakery_sequence':scene}
