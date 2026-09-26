import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
LABELS=[[1,3,2,4,5],[5,1,2,3,4],[1,2,3,5,4],[3,4,1,2,5],[5,2,1,4,3]]


def main():
    gallery=json.loads((ROOT/'configs/scenes/families.json').read_text())
    base=ROOT/next(x['source']['video'] for x in gallery if x['id']=='O-34')
    for s in range(5):
        p=ROOT/'work/selected-renders/input/O-34'/f'{s:05}'/'input.json';P=json.loads(p.read_text())
        run=ROOT/'work/recovered/o34-backyard-r1';run.mkdir(exist_ok=True)
        backup=run/f'original-input-{s:05}.json'
        if not backup.exists():backup.write_bytes(p.read_bytes())
        source=base.parent.parent/f'{s:05}'/base.name
        assert hashlib.sha256(source.read_bytes()).hexdigest()==P['source_sha256']
        cap=cv2.VideoCapture(str(source));frames=[]
        while True:
            ok,frame=cap.read()
            if not ok:break
            frames.append(frame)
        cap.release();assert len(frames)==P['frames']
        mask=(frames[0].min(2)<170).astype('uint8')*255
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        contours=sorted([c for c in contours if cv2.contourArea(c)>80],key=lambda c:cv2.boundingRect(c)[1]);assert len(contours)==5
        anchors=[]
        for contour,number in zip(contours,LABELS[s]):
            x,y,w,h=cv2.boundingRect(contour)
            anchors.append(dict(number=number,center=[2*x+w-1,2*y+w-1],
                                source_circle_radius=w-1,rgb=[48,48,196],size=[2*w,2*w]))
        anchors.sort(key=lambda a:a['number']);segments=[]
        centers=np.array([a['center'] for a in anchors])/2
        for a,b in zip(anchors,anchors[1:]):
            aa=np.array(a['center'])/2;bb=np.array(b['center'])/2;delta=bb-aa;length=np.linalg.norm(delta)
            ts=np.linspace(0,1,600);points=aa+ts[:,None]*delta
            occluded=np.min(np.linalg.norm(points[:,None,:]-centers[None,:,:],axis=2),axis=1)<27
            values=[]
            for im in frames:
                rgb=im[:,:,::-1].astype(float)
                red=(rgb[:,:,0]>130)&(rgb[:,:,0]-rgb[:,:,1]>55)&(rgb[:,:,0]-rgb[:,:,2]>45)
                good=[]
                for point,hidden in zip(points,occluded):
                    x,y=np.rint(point).astype(int)
                    good.append(hidden or bool(red[max(0,y-2):y+3,max(0,x-2):x+3].any()))
                start=max(0,int(28/length*600));stop=600-start;end=start;miss=0
                for j in range(start,stop):
                    if good[j]:end=j;miss=0
                    else:miss+=1
                    if miss>max(6,int(4/length*600)):break
                u=0 if end<=start+2 else end/599
                if u>1-29/length:u=1
                values.append(u)
            values=np.maximum.accumulate(values).tolist()
            assert values[-1]>.95,(s,a['number'],values[-1]);values[-1]=1
            segments.append(dict(start=a['number'],end=b['number'],growth=values))
        observed=[next(i for i,v in enumerate(seg['growth']) if v>.95) for seg in segments]
        assert observed[0]==5 and observed[2:]==[35,50],observed
        for i,seg in enumerate(segments):
            seg['source_reveal_frame']=5+15*i
            seg['growth']=[int(f>=seg['source_reveal_frame']) for f in range(P['frames'])]
        P['anchors']=anchors;P['irrigation_segments']=segments
        P['number_recovery']='Complete native circles with visually reviewed digits. Whole source strokes appear at frames 5,20,35,50. Sample 00000 has collinear strokes 1->2 and 2->3; disambiguated using the native 15-frame sequence. Previous fragment-centroid labels rejected.'
        p.write_text(json.dumps(P,indent=2)+'\n');print(s,[(a['number'],a['center']) for a in anchors])


if __name__=='__main__':main()
