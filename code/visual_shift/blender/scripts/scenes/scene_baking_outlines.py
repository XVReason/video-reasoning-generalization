"""O-10: deep rolled-steel cutters and filled pastry; the answer appears in place."""
import math
import random
import bpy
import render_designs as b
from scene_props import cutout, fade_tree
from scene_objects import surface

COPY_STEP = 15
ANSWER_STEP = 30
DISSOLVE = 4


def ramp_in(f, step):
    """Opacity of an item that dissolves in at a native step (frame index f, 0-based)."""
    return max(0.0, min(1.0, (f - step + 1) / DISSOLVE))


def same_piece(a, c):
    """True when two recovered cells would build the same physical tool."""
    if a['filled'] != c['filled'] or len(a['loops']) != len(c['loops']):
        return False
    if any(abs(p - q) > 8 for p, q in zip(a['rgb'], c['rgb'])):
        return False
    for la, lc in zip(a['loops'], c['loops']):
        rings = [(la['polygon'], lc['polygon'])] + list(zip(la['holes'], lc['holes']))
        if len(la['holes']) != len(lc['holes']):
            return False
        for ra, rc in rings:
            if len(ra) != len(rc) or any(math.dist(p, q) > 1.5 for p, q in zip(ra, rc)):
                return False
    return True


def piece(c, m, scale, parent):
    """Build one cutter (or filled biscuit) centred on its tray; returns its points."""
    points=[(a*scale,-v*scale) for a,v in c['polygon']]
    if c['filled']:
        dough=surface('Golden baked biscuit',(194,131,65),.83,100,.017)
        cookie=cutout('Shaped baked cookie',points,[],.124,.39,dough,parent)
        mod=cookie.modifiers.new('Baked rounded edge','BEVEL');mod.width=.018;mod.segments=3
        cutout('Fondant cookie face',[(a*.96,v*.96) for a,v in points],[],.386,.422,surface('Colored fondant',c['rgb'],.44,130,.004),parent)
    else:
        rim=surface('Colored silicone cutter grip',c['rgb'],.39,100,.004)
        for loop in c['loops']:
            outer=[(a*scale,-v*scale) for a,v in loop['polygon']]
            inner=[[(a*scale,-v*scale) for a,v in hole] for hole in loop['holes']]
            cutter=cutout('Rolled stainless steel cookie cutter',outer,inner,.124,.70,m['steel'],parent)
            mod=cutter.modifiers.new('Safe rolled cutter edges','BEVEL');mod.width=.006;mod.segments=2
            cutout('Colored silicone grip cap',outer,inner,.695,.724,rim,parent)
            for outline in [outer,*inner]:
                b.tube('Colored rolled grip lip',[(a,v,.705) for a,v in outline+[outline[0]]],.013,rim,parent)
                b.tube('Steel cutting edge',[(a,v,.130) for a,v in outline+[outline[0]]],.009,m['chrome'],parent)
        # A welded join on the outside wall reads as a manufactured tool.
        a,v=points[0];b.box('Cutter welded seam',(a,v,.43),(.025,.020,.48),m['alu'],parent,bevel=.003)
    return points


def question_mark(parent, top=.121):
    """A "?" piped in dark chocolate onto the parchment, centred on the answer tray."""
    choc=surface('Piped dark chocolate',(56,32,21),.30,120,.02)
    r=.085;squash=.6
    cx,cy,rad=0.,.30,.32
    pts=[(cx+rad*math.cos(math.radians(t)),cy+rad*math.sin(math.radians(t))) for t in range(165,-41,-5)]
    p0=pts[-1];tan=(math.sin(math.radians(-40)),-math.cos(math.radians(-40)))
    c1=(p0[0]+.18*tan[0],p0[1]+.18*tan[1]);c2=(0.,-.08);p3=(0.,-.30)
    for i in range(1,13):
        u=i/12;w=[(1-u)**3,3*u*(1-u)**2,3*u*u*(1-u),u**3]
        pts.append(tuple(w[0]*p0[k]+w[1]*c1[k]+w[2]*c2[k]+w[3]*p3[k] for k in (0,1)))
    group=b.root('Piped chocolate question mark',(0,0,top),parent)
    group.scale=(1,1,squash)
    bead=b.tube('Piped chocolate question hook',[(x,y,r) for x,y in pts],r,choc,group)
    bead.data.use_fill_caps=True;bead.data.bevel_resolution=4
    for x,y in (pts[0],pts[-1]):
        b.sphere('Piped chocolate bead end',(x,y,r),r,choc,group)
    b.sphere('Piped chocolate question dot',(0.,-.58,r*1.2),r*1.25,choc,group)
    return group,dict(object='question mark piped in dark chocolate on the answer parchment',
                      height=round((cy+rad+r)-(-.58-1.25*r),3),bead_radius=r,center=[0.,0.])


def scene(P,m,api):
    scale=.018
    b.box('Baker maple countertop',(0,.5,-.22),(16,15,.44),m['maple'],bevel=.07)
    b.box('Pale kitchen backsplash',(0,7.4,2.2),(20,.16,4.4),m['cream_ptd'])
    for x in range(-10,11):b.box('Backsplash grout',(x,7.30,2.1),(.012,.006,4.2),m['paperwhite'],bevel=0)
    for z in (.6,1.2,1.8,2.4,3.0,3.6):b.box('Subway tile grout',(0,7.29,z),(20,.006,.012),m['paperwhite'],bevel=0)
    b.cyl('Rolling pin barrel',(-1.0,5.7,.23),.23,3.0,m['maple'],axis='X')
    for x in (-2.85,.85):b.cyl('Rolling pin wood handle',(x,5.7,.23),.075,.7,m['walnut'],axis='X')
    b.box('Bakers folded linen',(-5.2,5.9,.07),(1.5,1.1,.14),surface('Woven baking linen',(224,218,202),.98,150,.012))
    b.box('Pastry bench scraper',(2.6,5.8,.045),(1.25,.74,.025),m['steel'])
    b.cyl('Scraper wooden grip',(2.6,6.18,.10),.10,1.30,m['walnut'],axis='X')
    flour=b.root('Flour bowl',(4.7,5.7,0))
    b.lathe('White ceramic flour bowl',[(0,0),(0,.35),(.14,.47),(.50,.72),(.58,.74),(.60,.71),(.54,.67),(.19,.39),(.16,0)],m['cream_ptd'],flour,n=64)
    flourmat=surface('Loose baking flour',(226,218,198),.97,100,.013)
    b.lathe('Mounded flour',[(.17,0),(.19,.35),(.35,.49),(.39,.3),(.41,0)],flourmat,flour)
    rng=random.Random(P['sample'])
    for j in range(65):
        x=rng.uniform(3.65,5.65);y=rng.uniform(4.8,6.6)
        b.sphere('Scattered flour',(x,y,.008),rng.uniform(.006,.020),flourmat,scale=(1,1,.17))
    cells={(c['row'],c['col']):c for c in P['physical_outline_cells']}
    records=[];reveal={}
    for ci,c in enumerate(P['physical_outline_cells']):
        x=-3.25 if c['col']==0 else 3.25;y=2.3 if c['row']==0 else -2.2
        root=b.root('Rigid pastry presentation tray '+str(ci))
        w=max(4.25,c['source_size'][0]*scale+.55);h=max(3.35,c['source_size'][1]*scale+.5)
        # Every slot, the answer slot included, sits on its own board from frame 0.
        b.box('Baking presentation board',(0,0,.055),(w,h,.11),m['walnut'],root,bevel=.04)
        b.box('Parchment sheet',(0,0,.115),(w-.14,h-.14,.012),m['paperwhite'],root,bevel=.012)
        if not c['birth']:
            points=piece(c,m,scale,root)
        else:
            # The answer slot replays the source in place: "?" -> copy of B -> answer.
            query=cells[(c['row'],0)]
            copy_needed=not same_piece(query,c)
            answer_step=ANSWER_STEP if copy_needed else COPY_STEP
            frames=range(P['frames'])
            copy_in=[ramp_in(f,COPY_STEP) for f in frames]
            answer_in=[ramp_in(f,answer_step) for f in frames]
            qmark,qinfo=question_mark(root)
            fade_tree(qmark,[1-a for a in copy_in],api)
            if copy_needed:
                held=b.root('Unchanged copy of the query cutter',(0,0,0),root)
                piece(query,m,scale,held)
                fade_tree(held,[a*(1-z) for a,z in zip(copy_in,answer_in)],api)
            answer=b.root('Answer cutter',(0,0,0),root)
            points=piece(c,m,scale,answer)
            fade_tree(answer,answer_in,api)
            reveal=dict(
                question_mark=qinfo,
                question_mark_alpha=[round(1-a,3) for a in copy_in],
                query_copy=dict(present=copy_needed,shape=query['shape'],rgb=query['rgb'],
                                filled=query['filled'],source_outline_weight=query['source_outline_weight'],
                                alpha=[round(a*(1-z),3) for a,z in zip(copy_in,answer_in)] if copy_needed else None),
                answer_alpha=[round(a,3) for a in answer_in],
                native_steps=dict(question_to_copy=COPY_STEP,copy_to_answer=ANSWER_STEP),
                rendered_steps=dict(question_out=[COPY_STEP,COPY_STEP+DISSOLVE-1],
                                    answer_in=[answer_step,answer_step+DISSOLVE-1]),
                dissolve_frames=DISSOLVE,
                entry='in place on the static answer board; nothing enters from off-frame')
        motion=[]
        for f in range(P['frames']):
            root.location=(x,y,0);root.keyframe_insert('location',frame=f+1)
            motion.append(list(root.location))
        b.text('Pastry example label','REFERENCE' if c['row']==0 else 'MATCH THE CHANGE',
               (x,y-h/2-.18,.010),.14,m['black_ptd'])
        records.append(dict(**c,world_path=motion,geometry_scale=scale,
            real_object='fondant iced biscuit' if c['filled'] else 'hollow rolled stainless steel cookie cutter',
            physical_height=.30 if c['filled'] else .59,tray_size=[w,h],constant_geometry=True))
    for y in (2.3,-2.2):
        b.tube('Bench comparison arrow',[(-.6,y,.014),(.6,y,.014)],.022,m['black_ptd'])
        b.mesh('Arrow head',[(.6,y,.019),(.36,y+.12,.019),(.36,y-.12,.019)],[(0,1,2)],m['black_ptd'])
    return ((-6.1,-4.5,6.1,6.6,1.05),dict(perspective_elevation=56,frame_cache='all',
        physical_outline_cells=records,source_transform=P['review_transform'],answer_reveal=reveal,
        rendered_prompt='In a close perspective view of a detailed bakery counter, real stainless steel cookie cutters stand on parchment-lined wooden boards. Deep reflective walls, rolled colored rims, welded seams and cast shadows show their hollow construction. Read the demonstrated outline, rim weight or filled-cookie style. On the fourth board a question mark piped in chocolate dissolves into a copy of the query cutter, which then takes on the demonstrated change in place. Flour, a rolling pin, scraper and folded linen establish the baking setting.',
        fidelity_note='Final native colored regions and every interior contour determine the manufactured cutters or filled biscuits. The answer slot follows the source in place on its own board: a piped chocolate "?" until the native step at frame 15, then an unchanged copy of the query shape, which takes the demonstrated outline weight or fill at the native step at frame 30 (a single step when the rule is the identity). Each step is a four-frame dissolve; all geometry stays rigid and nothing enters from off-frame.'),
        'art_studio_2k.hdr',.65)


BUILDERS={'deep_pastry_cutters':scene}
