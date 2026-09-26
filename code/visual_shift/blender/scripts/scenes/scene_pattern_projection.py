"""O-14: projected tailoring templates can resize without deforming real objects."""
import math
import bpy
import render_designs as b
from scene_objects import surface, alpha_material
from scene_props import cutout
from scene_analogy_profiles import profile, shapes, styles, inset


def projected_ring(name,outer,width,z,mat,parent):
    hole=inset(outer,1-width/max(.001,min(max(p[k] for p in outer)-min(p[k] for p in outer) for k in (0,1))))
    n=len(outer)
    return b.mesh(name,[(a,v,z) for a,v in outer+hole],
        [(j,(j+1)%n,(j+1)%n+n,j+n) for j in range(n)],mat,parent)


def scene(P,m,api):
    S=.018
    b.box('Tailors cutting worktable',(0,.5,-.25),(20,21,.50),m['maple'],bevel=.08)
    linen=surface('Uncut natural linen fabric',(221,220,199),.98,210,.004)
    b.box('Linen laid flat for projected pattern',(0,0,.028),(16,12,.045),linen,bevel=.015)
    for x in (-7.9,7.9):b.tube('Fabric selvage',[(x,-6,.055),(x,6,.055)],.009,m['paperwhite'])
    b.cyl('Remaining linen on fabric roll',(0,6.75,.43),.43,12.8,linen,axis='X',vertices=64)
    for x in (-6.42,6.42):b.cyl('Fabric roll cardboard core',(x,6.75,.43),.16,.025,m['walnut'],axis='X')
    b.box('Patternmaking studio wall',(0,10.7,4.5),(30,.18,10),m['cream_ptd'])
    # A visible short-throw projector provides the changing light patterns.
    projector=b.root('Pattern projector housing',(-6.9,7.9,1.18))
    b.box('White optical projector',(0,0,0),(2.3,1.35,.72),m['cream_ptd'],projector,bevel=.10)
    b.cyl('Projector lens barrel',(.55,-.72,-.04),.29,.22,m['black_ptd'],projector,axis='Y',vertices=48)
    lens=b.mat('Blue-lit projector lens',(133,181,209),.12,emission=.7)
    b.cyl('Projector front lens',(.55,-.848,-.04),.23,.012,lens,projector,axis='Y',vertices=48)
    for i in range(9):b.box('Projector cooling slot',(-.84+i*.09,-.688,.03),(.025,.025,.36),m['black'],projector,bevel=.006)
    b.box('Projector tilt foot',(-6.9,7.8,.45),(1.45,.9,.50),m['black'],bevel=.06)
    b.text('Projector studio label','PATTERN / SCALE',(-6.9,7.9,1.55),.13,m['black'])
    # Familiar tailoring equipment establishes a working studio.
    b.box('Sewing machine plinth',(5.45,8.0,.18),(3.0,1.55,.36),m['cream_ptd'],bevel=.07)
    b.box('Sewing machine upright',(6.20,8.18,1.05),(.65,1.1,1.9),m['cream_ptd'],bevel=.12)
    b.box('Sewing machine arm',(5.4,8.18,1.90),(2.0,.95,.55),m['cream_ptd'],bevel=.13)
    b.box('Sewing machine needle head',(4.47,8.15,1.37),(.40,.8,.92),m['cream_ptd'],bevel=.08)
    b.cyl('Sewing needle',(4.47,7.84,.64),.012,.50,m['steel'])
    b.box('Presser foot',(4.47,7.80,.40),(.28,.38,.055),m['steel'])
    b.cyl('Machine hand wheel',(6.60,8.18,1.40),.35,.18,m['black'],axis='X')
    b.cyl('Thread spool',(5.6,8.18,2.39),.18,.38,m['cream_ptd'])
    b.tube('Thread through guides',[(5.6,8.18,2.52),(4.64,7.80,2.12),(4.47,7.8,.91)],.009,m['paperwhite'])
    b.box('Steel fabric ruler',(8.35,0,.06),(.32,9.0,.05),m['steel'],bevel=.008)
    for i in range(80):b.box('Dressmaker ruler mark',(8.35,-4+i*.10,.09),(.25 if i%10==0 else .11,.009,.003),m['black'],bevel=0)
    for x in (-2.4,-1.75):b.torus('Dressmaker scissors finger loop',(x,8.5,.08),.27,.058,m['black'])
    b.tube('Steel scissors blade',[(-2.35,8.25,.08),(-1.74,6.96,.08)],.045,m['steel'])
    b.tube('Steel scissors blade',[(-1.82,8.25,.11),(-2.30,6.96,.11)],.045,m['steel'])
    b.cyl('Scissors hinge',(-2.10,7.78,.15),.07,.07,m['brass'])
    records=[];rules=styles('O-14',P['sample']);forms=shapes('O-14',P['sample'])
    for ci,c in enumerate(P['review_cells']):
        row=c['row'];col=c['col'];x=(col-1)*5.15;y=3.2 if row==0 else -3.0
        proto=next(v for v in P['review_cells'] if v['row']==row and v['col']==0)
        initial=proto['states'][0];rgb=P['review_cells'][0]['states'][0]['rgb']
        poly,holes=profile(forms[row]);points=[(p[0]*initial['size'][0]*S,-p[1]*initial['size'][1]*S) for p in poly]
        inner=[[(p[0]*initial['size'][0]*S,-p[1]*initial['size'][1]*S) for p in h] for h in holes]
        root=b.root('Projected light template '+str(ci),(x,y,0))
        # The plane is an optical image on fixed linen, not a deforming solid.
        sizes=[];fill=[];weights=[];visible=[]
        for f,state in enumerate(c['states']):
            t=max(0,min(1,(f-c['birth'])/24)) if row==1 and col==2 else 1
            start_style=rules[1] if row==1 and col==2 else rules[col]
            final_style=rules[col]
            a=(1-t)*int(start_style=='filled')+t*int(final_style=='filled')
            weight=(1-t)*(1 if start_style=='filled' else start_style)+t*(1 if final_style=='filled' else final_style)
            scale=[state['size'][k]/initial['size'][k] for k in (0,1)]
            root.scale=(*scale,1);root.keyframe_insert('scale',frame=f+1)
            sizes.append(scale);fill.append(a if state['visible'] else 0);weights.append(weight);visible.append(state['visible'])
        cloth=cutout('Cut linen pattern piece',[(a*1.06,v*1.06) for a,v in points],
                     [[(a*1.06,v*1.06) for a,v in h] for h in inner],.040,.056,
                     surface('Washed linen piece',[min(255,int(v*.55+110)) for v in rgb],.96,210,.010),root)
        cbev=cloth.modifiers.new('Soft cloth edge','BEVEL');cbev.width=.006;cbev.segments=2
        for k in range(0,len(points),max(1,len(points)//6)):
            a,v=points[k]
            b.box('Cut notch',(a*1.03,v*1.03,.058),(.055,.055,.008),m['black_ptd'],root,bevel=0)
        b.cyl('Pattern weight',(0,0,.085),.20,.06,m['steel'],root)
        b.cyl('Pattern weight knurl',(0,0,.118),.13,.02,m['alu'],root)
        face=alpha_material('Projected fabric template fill '+str(ci),rgb,fill,emission=.55,rough=.96)
        if inner:
            n=len(points)
            b.mesh('Projected crescent fill',[(a,v,.059) for a,v in points+inner[0]],
                   [(j,(j+1)%n,(j+1)%n+n,j+n) for j in range(n)],face,root)
        else:
            b.mesh('Light projected inside the template',[(a,v,.059) for a,v in points],
                   [tuple(range(len(points)))],face,root)
        # Crossfade between thin/thick light outlines on the same stationary cloth.
        for weight in (1,3):
            opacity=[((3-w)/2 if weight==1 else (w-1)/2) if v else 0 for w,v in zip(weights,visible)]
            mat=alpha_material('Projected template edge '+str(ci)+' '+str(weight),rgb,opacity,emission=.6,rough=.96)
            for ring in [points,*inner]:projected_ring('Projected cutting outline',ring,.085*weight,.060+weight*.001,mat,root)
        b.text('Pattern study label',('DESIGN','CHANGE SCALE','MATCH THE STENCIL')[col],(x,y-2.50,.058),.26,m['black_ptd'])
        records.append(dict(row=row,col=col,shape=forms[row],rgb=rgb,source_states=c['states'],
                            projected_scales=sizes,projected_fill=fill,outline_weights=weights,
                            fixed_fabric=True,physical_objects_rigid=True,final_style=rules[col],polygon=poly,holes=holes))
    for y in (3.2,-3.0):
        for x in (-2.55,2.55):
            b.box('Arrow track',(x-.05,y,.065),(.86,.10,.02),m['black_ptd'],bevel=.01)
            b.mesh('Pattern arrow head',[(x+.62,y,.070),(x+.22,y+.30,.070),(x+.22,y-.30,.070)],
                   [(0,1,2)],m['black_ptd'])
            b.mesh('Pattern arrow head shadowline',[(x+.62,y,.058),(x+.22,y+.30,.058),(x+.22,y-.30,.058)],
                   [(0,1,2)],m['steel'])
    for ax, ay in ((5.10, -3.0),):
        for dx, dy, w, h in ((0, 2.05, 4.3, .10), (0, -2.05, 4.3, .10),
                             (-2.10, 0, .10, 4.2), (2.10, 0, .10, 4.2)):
            b.box('Destination tape',(ax+dx,ay+dy,.050),(w,h,.016),
                  surface('Marking tape',(228,186,54),.72,140,.004),bevel=0)
        b.text('Destination call','DESTINATION',(ax,ay+2.35,.056),.24,surface('Destination ink',(196,132,20),.6,120,.002))
    return ((-8.65,-6.25,8.65,9.35,2.4),dict(perspective_elevation=59,frame_cache='all',projected_pattern_cells=records,
        source_transform=P['review_transform'],rendered_prompt='In a real tailoring studio, an optical pattern projector displays coloured cutting templates on uncut linen laid across a maple cutting table. Follow the demonstrated change of scale, then the outline thickness or filled stencil style. Only the projected light changes size and fill: the linen, fabric roll, scissors, steel ruler, sewing machine and projector remain physically unchanged. The source six-cell analogy, sample-specific size ratio and reveal sequence remain visible in a close perspective view.',
        fidelity_note='The source shapes are explicitly projected templates. Native per-frame scales and reveal timing are preserved; reviewed fill and outline-weight rules avoid contaminated source masks where the two diagram rows overlap.'),'art_studio_2k.hdr',.40)


BUILDERS={'tailoring_pattern_projection':scene}
