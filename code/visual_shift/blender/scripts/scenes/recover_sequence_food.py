import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def reviewed_alphas(P):
    n=P['frames'];family=P['family'];objects=P['objects']
    incoming=sorted([o for o in objects if o['alpha'][0]<.05],key=lambda o:next((f for f,a in enumerate(o['alpha']) if a>.05),n))
    result={o['id']:[1.0]*n for o in objects}
    if family in ('O-59','O-61'):
        for k,o in enumerate(incoming):
            start=5+18*k
            result[o['id']]=[max(0,min(1,(f-start+1)/8)) for f in range(n)]
    elif family=='O-58':
        target=next(o for o in objects if o['alpha'][-1]<.05)
        result[target['id']]=[max(0,min(1,1-(f-4)/8)) for f in range(n)]
        for o in objects:
            if o is not target and min(o['alpha'])<.05:result[o['id']]=[float(f<5 or f>=13) for f in range(n)]
    elif family=='O-60':
        assert len(incoming)==1
        new=incoming[0];old=min((o for o in objects if o is not new),key=lambda o:abs(o['path'][0][0]-new['path'][-1][0]))
        t=[max(0,min(1,(f-4)/10)) for f in range(n)]
        result[new['id']]=t;result[old['id']]=[1-a for a in t]
        for o in objects:
            if o is not old and o is not new and min(o['alpha'])<.05:result[o['id']]=[float(f<5 or f>=15) for f in range(n)]
    return result


def recover(family):
    catalog=json.loads((ROOT/'configs/scenes/families.json').read_text())
    base=ROOT/next(x['source']['video'] for x in catalog if x['id']==family)
    for p in sorted((ROOT/'work/selected-renders/input'/family).glob('*/input.json')):
        P=json.loads(p.read_text());src=base.parent.parent/p.parent.name/base.name
        assert hashlib.sha256(src.read_bytes()).hexdigest()==P['source_sha256']
        run=ROOT/'work/recovered'/('o61-climbing-r1' if family=='O-61' else 'sequence-bakery-r1')
        run.mkdir(exist_ok=True);backup=run/('original-input-'+family+'-'+p.parent.name+'.json')
        if not backup.exists():backup.write_bytes(p.read_bytes())
        cap=cv2.VideoCapture(str(src));images=[]
        while True:
            ok,im=cap.read()
            if not ok:break
            images.append(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
        cap.release();assert len(images)==P['frames']
        factor=1024/P['width'];offset=np.array([0,(1024-P['height']*factor)/2]);alpha=reviewed_alphas(P)
        for o in P['objects']:
            f=0 if o['alpha'][0]>.05 else P['frames']-1
            center=np.array(o['path'][f]);native=(center-offset)/factor
            x0=max(0,int(native[0]-35));x1=min(P['width'],int(native[0]+36))
            y0=max(0,int(native[1]-48));y1=min(P['height'],int(native[1]+49))
            crop=images[f][y0:y1,x0:x1].astype(float)
            bg=np.median(images[f][:30].reshape(-1,3),axis=0)
            mask=(np.linalg.norm(crop-bg,axis=2)>30).astype('uint8')*255
            mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((2,2),'uint8'))
            contours,hierarchy=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
            outside=[j for j,h in enumerate(hierarchy[0]) if h[3]<0];ci=max(outside,key=lambda j:cv2.contourArea(contours[j]))
            def local(contour):return ((cv2.approxPolyDP(contour,.40,True).reshape(-1,2)+[x0,y0])*factor+offset-center).tolist()
            poly=local(contours[ci]);holes=[local(contours[j]) for j,h in enumerate(hierarchy[0]) if h[3]==ci and cv2.contourArea(contours[j])>5]
            size=np.ptp(poly,axis=0).tolist();assert min(size)>15,(p.parent.name,o['id'],size)
            o.update(review_local_polygon=poly,review_holes=holes,review_size=size,review_shape_frame=f,
                     review_shape_source='Complete native font cell at unoccluded full visibility; all meaningful interior contours retained',
                     review_alpha=alpha[o['id']])
        P['review_edit_timing']='Source frame inspection: insertion fade 5..12 then every 18 frames; deletion fade 5..12; replacement crossfade 5..14. Suffix hide/reveal follows source, with exact zero-opacity endpoints. Original extraction retained in alpha.'
        p.write_text(json.dumps(P,indent=2)+'\n')
        print(family,p.parent.name,[(o['id'],len(o['review_holes']),o['review_size']) for o in P['objects']])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--families',nargs='+',default=['O-58','O-59','O-60','O-61'])
    for fam in parser.parse_args().families:recover(fam)
