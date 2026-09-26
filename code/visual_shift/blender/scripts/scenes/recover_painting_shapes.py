"""Recover O-11 paint silhouettes and interior holes directly from source pixels."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def main():
    catalog=json.loads((ROOT/'configs/scenes/families.json').read_text())
    native=ROOT/next(f['source']['video'] for f in catalog if f['id']=='O-11')
    for path in sorted((ROOT/'work/selected-renders/input/O-11').glob('*/input.json')):
        P=json.loads(path.read_text());source=native.parent.parent/path.parent.name/native.name
        assert hashlib.sha256(source.read_bytes()).hexdigest()==P['source_sha256']
        cap=cv2.VideoCapture(str(source));ok,frame=cap.read();cap.release();assert ok
        frame=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        factor=1024/frame.shape[1];offset=np.array([0,(1024-frame.shape[0]*factor)/2])
        for row in range(2):
            cell=next(c for c in P['review_cells'] if c['row']==row and c['col']==0)
            state=cell['states'][0];center=(np.array(state['center'])-offset)/factor
            size=np.array(state['size'])/factor
            x0,y0=np.floor(center-size/2-5).astype(int);x1,y1=np.ceil(center+size/2+6).astype(int)
            crop=frame[y0:y1,x0:x1].astype(float)
            mask=((crop.max(2)-crop.min(2)>32)&(crop.min(2)<210)).astype('uint8')*255
            contours,hierarchy=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
            outside=[j for j,h in enumerate(hierarchy[0]) if h[3]<0]
            ci=max(outside,key=lambda j:cv2.contourArea(contours[j]));x,y,w,h=cv2.boundingRect(contours[ci])
            base=np.array([x+(w-1)/2,y+(h-1)/2])
            def local(c):return ((cv2.approxPolyDP(c,.55,True).reshape(-1,2)-base)/[w,h]).tolist()
            poly=local(contours[ci]);holes=[local(contours[j]) for j,entry in enumerate(hierarchy[0]) if entry[3]==ci and cv2.contourArea(contours[j])>4]
            for c in P['review_cells']:
                if c['row']==row:c.update(painting_polygon=poly,painting_holes=holes)
        path.write_text(json.dumps(P,indent=2)+'\n')
        print(path.parent.name,[len(c['painting_holes']) for c in P['review_cells']])


if __name__=='__main__':main()
