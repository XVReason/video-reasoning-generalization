"""G-202 wave peaks, restaged as a real braided rope on a craft workbench."""
import math
import numpy as np
import render_designs as b
import stage as st


def scene(P,m,api):
    profile=P['profile'];scale=12/(profile[-1][0]-profile[0][0])
    cx=(profile[0][0]+profile[-1][0])/2
    cy=(min(q[1] for q in profile)+max(q[1] for q in profile))/2
    radius=.055
    def xy(q):return [(q[0]-cx)*scale,(cy-q[1])*scale]
    points=np.array([[*xy(q),radius] for q in profile])
    # Resample by arc length so the sheath weave has a constant physical pitch.
    lengths=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    distances=np.linspace(0,lengths[-1],max(1000,int(lengths[-1]/.012)))
    path=np.column_stack([np.interp(distances,lengths,points[:,k]) for k in range(3)])
    tangent=np.gradient(path,axis=0)
    tangent/=np.linalg.norm(tangent,axis=1)[:,None]
    normal=np.column_stack([-tangent[:,1],tangent[:,0],np.zeros(len(path))])
    up=np.array([0,0,1])
    blue=b.mat('Braided cobalt nylon rope',(35,76,154),.67,noise=.10)
    pale=b.mat('White safety tracer yarn',(225,221,202),.80)
    dark=b.mat('Dark blue nylon sheath',(22,45,97),.72)
    b.tube('Continuous flexible rope core',path.tolist(),radius*.78,blue)
    # Sixteen fine crossing yarn bundles create a textile sheath, not a bare tube.
    for i in range(16):
        twist=(1 if i%2 else -1)*distances*math.tau/.18+i*math.tau/16
        offsets=normal*np.cos(twist)[:,None]+up*np.sin(twist)[:,None]
        yarn=path+offsets*radius*.83
        b.tube('Woven nylon sheath strand '+str(i),yarn.tolist(),radius*.18,
               pale if i in (3,11) else dark if i%3==0 else blue)
    # Rope ends have shrink-wrap collars, making the material easy to recognize.
    for index in (0,-1):
        direction=tangent[index];center=path[index]
        b.tube('Heat sealed rope end',[(center-direction*.085).tolist(),
               (center+direction*.035).tolist()],radius*1.06,m['black_ptd'])
    depth=max(5.0,max(abs(q[1]) for q in points)+1.0)
    st.room(m,wall_y=depth+3,side_x=None,wall=(214,215,202))
    # Individually cut maple planks, grain, seams and counter edge.
    for i in range(10):
        b.box('Maple workbench plank',(-6.75+i*1.5,0,-.15),(1.488,depth*2+.8,.30),m['maple'],bevel=.018)
    b.box('Workbench apron',(0,-depth-.2,-.65),(14.7,.16,.85),m['walnut'])
    back=depth-.25
    # Thread spool, measuring tape, steel shears and a canvas tool roll stay clear.
    for x,c in ((-5.8,(198,144,70)),(-5.0,(74,109,110))):
        b.cyl('Wooden spool lower flange',(x,back,.04),.32,.08,m['maple'])
        b.cyl('Wound twine spool',(x,back,.42),.25,.73,b.mat('Wound cotton '+str(c),c,.9,noise=.2))
        b.cyl('Wooden spool upper flange',(x,back,.82),.32,.08,m['maple'])
        for j in range(27):
            b.torus('Individual cotton winding',(x,back,.08+j*.027),.25,.009,m['paperwhite'])
    tape=b.root('Retractable measuring tape',(4.9,back-.2,.05))
    b.box('Tape measure housing',(0,0,.22),(.72,.68,.44),m['yellow'],tape,bevel=.10)
    b.box('Tape measure grip',(0,0,.44),(.45,.45,.05),m['black_ptd'],tape)
    b.box('Extended measuring tape',(-.94,0,.016),(1.42,.17,.018),m['cream_ptd'],tape,bevel=0)
    for k in range(25):
        b.box('Tape graduation',(-1.6+k*.047,.033,.028),(.008,.06 if k%5 else .13,.004),m['black_ptd'],tape,bevel=0)
    scissors=b.root('Tailoring scissors',(2.3,back-.15,.055))
    scissors.rotation_euler.z=-.28
    for side in (-1,1):
        b.torus('Scissors finger loop',(-.5,side*.21,.035),.22,.045,m['black_ptd'],scissors)
        blade=b.box('Steel scissors blade',(.32,side*.06,.04+side*.01),(1.0,.10,.035),m['steel'],scissors)
        blade.rotation_euler.z=-side*.09
    b.cyl('Scissors pivot',(0,0,.095),.07,.025,m['steel'],scissors)
    linen=st.a.surface('Canvas tool roll',(155,151,125),.96,130,.018)
    b.box('Folded canvas tool roll',(-1.3,back,.07),(2.1,.72,.14),linen,bevel=.065)
    for x in (-1.85,-.75):
        b.box('Tool roll leather strap',(x,back,.15),(.10,.74,.03),m['leather'])
    # A small bench label helps identify the action without covering the rope.
    label_y=-max(abs(q[1]) for q in points)-.42
    b.text('Wave marking bench label','MARK EACH CREST',(0,label_y,.012),.21,m['black_ptd'])
    markers=[]
    for f,items in enumerate(P['red_annotations'],1):
        for item in items or []:
            found=next((q for q in markers if math.dist(q['center'],item['center'])<8),None)
            if found is None:
                center=item['center']
                near=[q for q in profile if abs(q[0]-center[0])<=10 and abs(q[1]-center[1])<=14]
                assert near,center
                peak=min(near,key=lambda q:(q[1],abs(q[0]-center[0])))
                found=dict(center=center,peak=peak,size=item['size'],frames=[])
                markers.append(found)
            found['frames'].append(f)
    red=b.mat('Red peak inspection light',(235,25,20),.48,emission=.4)
    for i,marker in enumerate(markers):
        x,y=xy(marker['peak']);z=radius*2+.014
        marker['world_center']=[x,y,z]
        ring_radius=max(marker['size'])*scale/2
        ring=b.torus('Red ring at rope crest '+str(i),(x,y,z),ring_radius,.018,red)
        dot=b.cyl('Filled peak center dot '+str(i),(x,y,z+.003),.027,.012,red)
        for f in range(1,P['frames']+1):
            for ob in (ring,dot):api.set_visible(ob,f in marker['frames'],f)
    bounds=(-6.45,-max(abs(q[1]) for q in points)-.85,6.45,back+.9,.95)
    return (bounds,dict(units_per_px=scale,profile=profile,rope_static=True,
        rope_radius=radius,peak_markers=markers,rope_path=points.tolist(),
        perspective_elevation=68,source_center=[cx,cy],
        rendered_prompt='A real braided blue nylon rope lies in the source wave shape on a maple workbench with cotton spools, a tape measure, steel scissors and a canvas tool roll. Red rings with filled center dots appear precisely at the rope crests in the source sequence. The rope stays still.',
        fidelity_note='The complete wave centerline is retained. Marker centers snap within 10 horizontal and 14 vertical source pixels to the local crest, correcting raster ring bounding-box offsets. Native appearance frames are unchanged.'),
        'art_studio_2k.hdr',.7)


BUILDERS={'braided_rope_peaks':scene}
