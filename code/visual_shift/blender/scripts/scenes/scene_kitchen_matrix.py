"""O-56: food ring moulds and welded trivets on a detailed kitchen counter."""
import math
import bpy
import render_designs as b
from scene_kitchen import kitchen
from scene_objects import surface
from scene_die_studio import ring_mesh


from scene_kitchen_matrix_data import expected_shapes as shapes


def profile(shape):
    if shape=='circle':return [(.5*math.cos(i*math.tau/96),.5*math.sin(i*math.tau/96)) for i in range(96)]
    if shape=='triangle':return [(0,.5),(-1/math.sqrt(3),-.5),(1/math.sqrt(3),-.5)]
    if shape=='diamond':return [(0,.5),(-.5,0),(0,-.5),(.5,0)]
    return [(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]


def scene(P,m,api):
    kitchen(m);scale=.0101
    # Extend the existing backsplash above the close view, retaining its props.
    b.box('Kitchen upper plaster wall',(0,7.16,8),(32,.14,12),m['cream_ptd'])
    b.box('Kitchen floor',(0,0,-3.2),(40,40,.2),m['walnut'])
    b.box('Maple nine-compartment prep board',(0,-.35,.065),(10.75,10.75,.13),m['maple'],bevel=.045)
    cork=surface('Food safe silicone mat',(166,180,161),.84,180,.003)
    b.box('Silicone prep board liner',(0,-.35,.141),(10.6,10.6,.022),cork,bevel=.015)
    cell=1024*scale/3
    for d in (-1,1):
        for axis in (0,1):
            b.box('Prep board compartment edge',(d*cell/2,-.35,.205) if axis==0 else (0,d*cell/2-.35,.205),(.045,10.6,.11) if axis==0 else (10.6,.045,.11),m['maple'],bevel=.01)
    records=[];dissolves=[]
    for o in P['matrix']:
        shape=shapes(P)[o['row']];size=o['review_size'][1]*scale
        if shape=='cross':size=min(o['review_size'])*scale
        root=b.root('Rigid kitchen tool '+o['id'],((o['center'][0]-512)*scale,(512-o['center'][1])*scale-.35,.153))
        if shape=='cross':
            for angle in (0,math.pi/2):
                bar=b.box('Welded steel pot trivet rail',(0,0,.16),(size,size*.26,.20),m['black_ptd'],root,bevel=.035);bar.rotation_euler.z=angle
            for x,y in [(size*.32,0),(-size*.32,0),(0,size*.32),(0,-size*.32)]:b.cyl('Trivet silicone foot',(x,y,.05),size*.08,.10,m['black'],root)
        else:
            poly=[(x*size,y*size) for x,y in profile(shape)];inner=[(x*.88,y*.88) for x,y in poly]
            body=ring_mesh('Ceramic storage canister wall',poly,inner,.0,.72,
                           surface('Glazed stoneware',(238,236,228),.34,150,.004),root)
            bevel=body.modifiers.new('Thrown rim','BEVEL');bevel.width=.008;bevel.segments=3
            from scene_props import cutout as _fill
            _fill('Canister base',poly,[], .0,.06,surface('Glazed stoneware',(238,236,228),.34,150,.004),root)
            _fill('Contents',inner,[], .06,.46,surface('Dry goods',(214,186,140),.92,90,.02),root)
            # A turned wooden lid with a knob: the detail that names the object.
            _fill('Turned wooden lid',[(x*1.04,y*1.04) for x,y in poly],[], .72,.84,m['maple'],root)
            b.cyl('Canister lid knob',(0,0,.93),size*.13,.20,m['walnut'],root)
            b.sphere('Knob cap',(0,0,1.03),size*.12,m['walnut'],root,scale=(1,1,.7))
            for loop in [poly]:b.tube('Glaze rim line',[(x,y,.715) for x,y in loop+[loop[0]]],.008,
                                      surface('Cobalt rim glaze',(58,86,150),.30,180,.002),root)
        alpha=[float(a) for a in o['alpha']]
        alpha=[0 if a<.03 else 1 if a>.97 else a for a in alpha]
        dissolves.append(dict(root=root.name,alpha=alpha))
        records.append(dict(id=o['id'],row=o['row'],col=o['col'],center=o['center'],shape=shape,source_height=o['review_size'][1],
                            world_height=size,alpha=alpha,answer=o['answer'],constant_geometry=True))
    return ((-5.5,-5.9,5.5,6.6,1.9),dict(perspective_elevation=52,frame_cache='all',matrix_tools=records,dissolve_objects=dissolves,
        units_per_px=scale,fixed_geometry=True,
        rendered_prompt='A close perspective kitchen counter with glazed stoneware storage canisters under turned wooden lids, and welded pot trivets, arranged in a nine-compartment preparation board. The tools retain the native row/column pattern, shapes, relative size classes, count and missing-answer reveal. Deep reflective walls, rolled rims and welded seams make every container recognizable. A sink and faucet, induction hob with saucepan, wooden utensils, pantry jars, linen towel and tiled backsplash give the kitchen clear physical context.',
        fidelity_note='Regular manufactured profiles remove accidental neighboring-outline fragments. Native centers, count and size classes remain; the missing answer uses a whole-image source dissolve, including all tool surfaces and shadows.'),
        'art_studio_2k.hdr',.63)

BUILDERS={'kitchen_food_mould_matrix':scene}
