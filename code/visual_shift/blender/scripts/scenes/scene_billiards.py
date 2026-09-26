"""O-29: red and green resin billiard balls on a detailed real pool table."""
import math
import bpy
from mathutils import Quaternion, Vector
import render_designs as b
from scene_objects import surface
from scene_billiards_motion import plan


def scene(P,m,api):
    motion=plan(P);r=motion['radius']
    allpoints=[p for path in motion['paths'] for p in path]
    xmin=min(p[0] for p in allpoints)-.9;xmax=max(p[0] for p in allpoints)+.9
    ymin=min(p[1] for p in allpoints)-1.05;ymax=max(p[1] for p in allpoints)+1.05
    cx=(xmin+xmax)/2;cy=(ymin+ymax)/2
    width=max(6.3,xmax-xmin+.7);length=max(12.6,2*width)
    # Focus on the occupied end of a regulation-proportioned 2:1 table.
    near=ymin-.75;far=near+length;mid=(near+far)/2
    felt=surface('Blue billiards wool baize',(31,93,119),.92,230,.0018)
    rail=surface('Polished mahogany pool rail',(83,40,24),.27,35,.006)
    b.box('Pool table solid slate bed',(cx,mid,-.20),(width,length,.4),m['black_ptd'],bevel=.05)
    b.box('Tightly stretched blue pool cloth',(cx,mid,.009),(width,length,.018),felt,bevel=.006)
    for x in (cx-width/2-.24,cx+width/2+.24):
        b.box('Mahogany billiards side rail',(x,mid,.17),(.48,length+1.0,.36),rail,bevel=.08)
        ix=x+(.25 if x<cx else -.25)
        b.box('Cloth-covered rubber cushion',(ix,mid,.14),(.17,length-.25,.24),felt,bevel=.055)
        for j in range(1,8):
            y=near+j*length/8
            marker=b.box('Mother of pearl aiming diamond',(x,y,.355),(.085,.13,.012),m['cream_ptd'],bevel=.01)
            marker.rotation_euler.z=math.pi/4
    for y in (near-.24,far+.24):
        b.box('Mahogany end rail',(cx,y,.17),(width+.96,.48,.36),rail,bevel=.08)
        b.box('Cloth-covered end cushion',(cx,y+(.25 if y<mid else -.25),.14),(width-.25,.17,.24),felt,bevel=.05)
    for x in (cx-width/2,cx+width/2):
        for y in (near,mid,far):
            b.cyl('Leather-lined pocket opening',(x,y,.36),.24,.05,m['black'],vertices=64)
            b.torus('Leather pocket rim',(x,y,.375),.255,.043,rail)
    b.box('Pool hall wood floor',(cx,mid,-2.15),(35,38,.20),m['maple'])
    for x in (cx-width*.36,cx+width*.36):
        for y in (near+1.1,far-1.1):b.cyl('Turned table leg',(x,y,-1.13),.22,1.85,m['walnut'])
    cuex=cx+width/2+.32;cuey=max(near+2.0,cy)
    b.cyl('Maple pool cue',(cuex,cuey,.44),.042,5.4,m['maple'],axis='Y')
    b.cyl('Cue black grip',(cuex,cuey-1.7,.44),.048,1.55,m['black'],axis='Y')
    b.cyl('Cue brass ferrule',(cuex,cuey+2.64,.44),.043,.12,m['brass'],axis='Y')
    b.cyl('Blue cue tip',(cuex,cuey+2.72,.44),.044,.045,felt,axis='Y')
    chalkx=cx-width/2-.24;chalky=near+1.25
    b.box('Cue chalk paper sleeve',(chalkx,chalky,.46),(.20,.20,.19),m['paperwhite'],bevel=.014)
    b.box('Worn blue chalk top',(chalkx,chalky,.561),(.175,.175,.025),surface('Blue billiard chalk',(45,119,160),.96,90,.008))
    # Physical score display gives an unambiguous group sum without recolouring balls.
    boardy=max(ymax+.05,near+3.1);boardx=cx
    b.box('Pool practice score display',(boardx,boardy,.18),(3.7,.70,.28),m['walnut'],bevel=.055)
    b.box('Score display black face',(boardx,boardy,.325),(3.5,.52,.02),m['black'],bevel=.012)
    scoremat=b.mat('Warm score display digits',(235,228,204),.45,emission=.25)
    for count in sorted(set(motion['counts'])):
        ob=b.text('Group A count','A  '+str(count)+'     TOTAL  '+str(motion['total']),
                  (boardx,boardy,.345),.21,scoremat)
        for f,value in enumerate(motion['counts'],1):api.set_visible(ob,value==count,f)
    records=[]
    for i,item in enumerate(motion['balls']):
        mat=b.mat('Polished resin '+('red' if item['group']==0 else 'green'),item['rgb'],.17)
        node=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
        node.inputs['Coat Weight'].default_value=.48;node.inputs['Coat Roughness'].default_value=.10
        root=b.root('Billiard ball '+item['id'])
        ball=b.sphere('Rigid resin billiard ball', (0,0,0),r,mat,root)
        sub=ball.modifiers.new('Smooth resin sphere','SUBSURF');sub.levels=1;sub.render_levels=1
        # A small maker's stamp makes rolling visible without turning green balls red.
        b.cyl('Ball white maker stamp',(0,0,r*.991),r*.22,.004,m['cream_ptd'],root,vertices=32)
        b.text('Billiard ball maker mark','B',(0,0,r+.004),r*.25,m['black'],root)
        quat=Quaternion();previous=None;trace=[]
        root.rotation_mode='QUATERNION'
        for f,p in enumerate(motion['paths'][i],1):
            if previous is not None:
                dx=p[0]-previous[0];dy=p[1]-previous[1];distance=math.hypot(dx,dy)
                if distance>1e-10:quat=Quaternion(Vector((-dy,dx,0)).normalized(),distance/r)@quat
            root.location=(p[0],p[1],r+.018);root.rotation_quaternion=quat
            root.keyframe_insert('location',frame=f);root.keyframe_insert('rotation_quaternion',frame=f)
            trace.append(list(quat));previous=p
        records.append(dict(**item,rotations=trace,rigid_radius=r))
    bounds=(xmin,ymin,xmax,boardy+.45,.55)
    return (bounds,dict(perspective_elevation=59,frame_cache='all',balls=records,motion=motion,
        rendered_prompt='A close perspective view of a real blue-baize billiards table with mahogany rails, leather pockets, pearl sights, a cue and chalk. In a staged grouping exercise, glossy red billiard balls roll toward stationary green balls, stop at contact and join the same counted group A. The score display updates by the exact number joined. Every solid ball stays visible, keeps its colour and diameter, rolls on the cloth, and never overlaps or dissolves into another ball. The demonstrated group follows the native pickup sequence.',
        fidelity_note=motion['adaptation']), 'art_studio_2k.hdr',.45)


BUILDERS={'billiard_ball_groups':scene}
