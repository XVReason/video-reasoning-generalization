"""O-11: textured paintings in an artist's studio, with supported repositioning."""
import math
import bpy
import kits as K
import render_designs as b
from scene_objects import surface
from scene_new_scenes import animated_color
from scene_props import cutout


def scene(P,m,api):
    S=12/1024
    wall=surface('Studio warm lime plaster',(213,205,188),.94,45,.028)
    b.box('Artist studio wall',(0,.50,9.0),(28,.30,30),wall,bevel=0)
    b.box('Studio oak floor',(0,-4,-.07),(24,18,.14),m['maple'])
    # The wall's side window and lower workbench establish a real room.
    b.box('Window recess',(-7.8,.28,7.2),(3.1,.12,4.8),m['walnut'])
    sky=b.mat('Daylight through frosted studio window',(187,216,229),.62,emission=.9)
    b.box('Frosted studio window',(-7.8,.19,7.2),(2.84,.06,4.52),sky)
    for x in (-9.22,-7.8,-6.38):b.box('Window mullion',(x,.10,7.2),(.075,.10,4.6),m['cream_ptd'])
    for z in (5.0,7.2,9.4):b.box('Window crossbar',(-7.8,.10,z),(2.9,.10,.075),m['cream_ptd'])
    b.box('Paint stained studio workbench',(0,-.55,.80),(14,2.5,.18),m['maple'])
    for x in (-6.3,6.3):b.box('Workbench legs',(x,-.4,.36),(.22,1.8,.72),m['walnut'])
    paintspots=[(-2.5,(160,63,55)),(-1.75,(43,112,84)),(-1.,(85,89,157))]
    for x,color in paintspots:
        b.cyl('Open paint jar',(x,-.8,1.11),.25,.45,m['glassy'])
        b.cyl('Pigment in paint jar',(x,-.8,1.24),.22,.18,b.mat('Studio paint '+str(color),color,.45))
        b.torus('Paint jar screw lip',(x,-.8,1.34),.245,.021,m['alu'])
    b.box('Folded linen paint rag',(2.5,-.7,.94),(1.45,.73,.16),surface('Paint rag linen',(199,196,172),.96,150,.02))
    for x in (3.7,4.0,4.25):
        brush=b.root('Resting artists brush',(x,-.8,.97));brush.rotation_euler.x=math.pi/2
        b.cyl('Wood brush handle',(0,0,.45),.035,.9,m['walnut'],brush)
        b.cyl('Brush metal ferrule',(0,0,1.0),.065,.22,m['steel'],brush)
        b.sphere('Soft brush bristles',(0,0,1.18),.07,m['walnut'],brush,scale=(1,.55,1.5))
    b.box('Open painters sketchbook',(-4.8,-.65,.94),(1.5,.92,.10),m['paperwhite'],bevel=.02)
    # Slim gallery rails visibly support each stretched canvas throughout motion.
    records=[]
    linen=surface('Visible stretched linen canvas',(231,226,208),.92,150,.016)
    for ci,c in enumerate(P['review_cells']):
        col,row=c['col'],c['row'];x=(col-1)*3.50;base_z=7.65 if row==0 else 3.85
        b.box('Brass adjustable picture rail',(x,.24,5.65),(.040,.06,8.8),m['brass'],bevel=.006)
        root=b.root('Stretched canvas painting '+str(ci));root.rotation_euler.x=math.pi/2
        b.box('Solid oak canvas stretcher',(0,0,-.015),(2.83,3.24,.18),m['walnut'],root,bevel=.03)
        b.box('Linen wrapped canvas face',(0,0,.086),(2.72,3.13,.03),linen,root,bevel=.025)
        b.box('Canvas hanging rail clamp',(0,0,-.15),(.26,.30,.12),m['steel'],root)
        states=c['states'];initial=states[0]
        width,height=[v*S for v in initial['size']]
        points=[(q[0]*width,-q[1]*height) for q in c['painting_polygon']]
        holes=[[(q[0]*width,-q[1]*height) for q in h] for h in c['painting_holes']]
        pigment=animated_color('Oil pigment canvas '+str(ci),states,rough=.63)
        nodes=pigment.node_tree.nodes;links=pigment.node_tree.links
        tex=nodes.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=170;tex.inputs['Detail'].default_value=3
        bump=nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.24;bump.inputs['Distance'].default_value=.012
        links.new(tex.outputs['Fac'],bump.inputs['Height']);links.new(bump.outputs['Normal'],nodes.get('Principled BSDF').inputs['Normal'])
        paint=cutout('Thick hand painted motif',points,holes,.103,.115,pigment,root)
        edges=[b.tube('Raised wet paint edge',[(a,v,.116) for a,v in ring+[ring[0]]],.005,pigment,root) for ring in [points,*holes]]
        reference_y=next(v for v in P['review_cells'] if v['row']==row and v['col']==0)['states'][0]['center'][1]
        path=[]
        for f,state in enumerate(states,1):
            position=[x,0,base_z-(state['center'][1]-reference_y)*S]
            root.location=position;root.keyframe_insert('location',frame=f);path.append(position)
            api.set_visible(paint,state['visible'],f)
            for edge in edges:api.set_visible(edge,state['visible'],f)
        label=('ORIGINAL','REPAINT','REHANG')[col]
        b.text('Canvas study label',label,(0,-1.39,.109),.12,m['black_ptd'],root)
        records.append(dict(row=row,column=col,states=states,source_polygon=c['painting_polygon'],holes=c['painting_holes'],world_path=path,
                            canvas_size=[2.83,3.24],paint_relief=.012))
    return ((-6,-1,6,10,1),dict(camera_spec=dict(location=[1.9,-21.7,7.8],target=[0,0,5.25],projection='PERSP',lens=50),
        analogy_cells=records,source_transform=P['review_transform'],frame_cache='all',
        painting_studio=True,units_per_px=S,
        rendered_prompt='In a sunlit artists studio, six actual stretched linen canvases hang on adjustable brass gallery rails above a workbench with open paint jars, brushes, a rag and sketchbook. Thick oil-paint motifs demonstrate the exact source color changes. The completed final canvas slides to the source height on its supporting rail. The top-row examples remain fixed; lower studies appear in source order.',
        fidelity_note='Native color, visibility and vertical displacement states are retained. Paint is the changing medium; the canvas and wooden frame remain rigid. Canvas rows are spaced for legibility.'),
        'art_studio_2k.hdr',.65)


BUILDERS={'painting_studio_analogy':scene}
