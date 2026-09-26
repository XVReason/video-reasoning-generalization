"""Recover concave O-9 silhouettes, cutouts, visibility and native size traces."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def main():
    families=json.loads((ROOT/'configs/scenes/families.json').read_text())
    native=ROOT/next(f['source']['video'] for f in families if f['id']=='O-9')
    run=ROOT/'work/recovered/o9-cookie-photos-r1';run.mkdir(exist_ok=True)
    for p in sorted((ROOT/'work/selected-renders/input/O-9').glob('*/input.json')):
        P=json.loads(p.read_text());source=native.parent.parent/p.parent.name/native.name
        assert hashlib.sha256(source.read_bytes()).hexdigest()==P['source_sha256']
        backup=run/('original-input-'+p.parent.name+'.json')
        if not backup.exists():backup.write_bytes(p.read_bytes())
        cap=cv2.VideoCapture(str(source));frames=[]
        while True:
            ok,im=cap.read()
            if not ok:break
            frames.append(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
        cap.release();assert len(frames)==P['frames']
        scale=1024/frames[0].shape[1]
        for i,o in enumerate(P['objects']):
            # Four separated source cells; omit the arrows and grey question mark.
            cx=(80 if i%2==0 else 432);cy=(128 if i<2 else 384)
            boxes=[];masks=[];visible=[]
            for im in frames:
                crop=im[cy-90:cy+90,max(0,cx-80):min(512,cx+80)]
                blue=(crop[:,:,2].astype(float)-crop[:,:,0]>35)&(crop[:,:,1].astype(float)-crop[:,:,0]>20)
                present=int(blue.sum()>80);visible.append(present)
                mask=(crop.min(2)<160).astype('uint8')*255 if present else np.zeros(crop.shape[:2],'uint8')
                if present:
                    ys,xs=np.nonzero(mask);boxes.append([float(xs.min()),float(ys.min()),float(xs.max()-xs.min()+1),float(ys.max()-ys.min()+1)])
                else:boxes.append(None)
                masks.append(mask)
            first=visible.index(1);contours,hierarchy=cv2.findContours(masks[first],cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
            outside=[j for j,h in enumerate(hierarchy[0]) if h[3]<0]
            ci=max(outside,key=lambda j:cv2.contourArea(contours[j]));c=contours[ci]
            bx,by,bw,bh=boxes[first];center=np.array([bx+(bw-1)/2,by+(bh-1)/2])
            def local(contour):return ((cv2.approxPolyDP(contour,.55,True).reshape(-1,2)-center)*scale).tolist()
            poly=local(c);holes=[local(contours[j]) for j,h in enumerate(hierarchy[0]) if h[3]==ci and cv2.contourArea(contours[j])>3]
            o.update(review_local_polygon=poly,review_holes=holes,review_shape_frame=first,
                     review_size=[bw*scale,bh*scale],alpha=visible,
                     sizes=[[b[2]*scale,b[3]*scale] if b else [bw*scale,bh*scale] for b in boxes],
                     review_shape_source='Native colored fill plus black perimeter; concave contours and physical cutouts retained')
            # Keep stable centers, avoiding subpixel codec centroid jitter.
            x0=max(0,cx-80);y0=cy-90
            o['center']=((center+[x0,y0])*scale).tolist();o['path']=[o['center']]*P['frames']
        P['input_audit']=dict(method='Native per-frame four-cell masks; RETR_CCOMP silhouettes and cutouts',
            counts=[len(o['review_holes']) for o in P['objects']],physical_adaptation='Photographs resize on a fixed tablet; physical cookies do not shrink')
        p.write_text(json.dumps(P,indent=2)+'\n');print(p.parent.name,P['input_audit']['counts'])


if __name__=='__main__':main()
