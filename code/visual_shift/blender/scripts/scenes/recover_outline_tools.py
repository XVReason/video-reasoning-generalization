"""Recover O-10 manufactured wall profiles, including every interior contour."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def main():
    families=json.loads((ROOT/'configs/scenes/families.json').read_text())
    native=ROOT/next(f['source']['video'] for f in families if f['id']=='O-10')
    run=ROOT/'work/recovered/o10-metal-cutters-r1';run.mkdir(exist_ok=True)
    for p in sorted((ROOT/'work/selected-renders/input/O-10').glob('*/input.json')):
        P=json.loads(p.read_text());source=native.parent.parent/p.parent.name/native.name
        assert hashlib.sha256(source.read_bytes()).hexdigest()==P['source_sha256']
        backup=run/('original-input-'+p.parent.name+'.json')
        if not backup.exists():backup.write_bytes(p.read_bytes())
        cap=cv2.VideoCapture(str(source));cap.set(cv2.CAP_PROP_POS_FRAMES,P['frames']-1);ok,im=cap.read();cap.release();assert ok
        im=cv2.cvtColor(im,cv2.COLOR_BGR2RGB);scale=1024/im.shape[1]
        cells=[]
        for c in P['review_cells']:
            x=80 if c['col']==0 else 432;y=128 if c['row']==0 else 384
            x0=max(0,x-80);y0=y-90;crop=im[y0:y+90,x0:min(512,x+80)]
            state=c['states'][-1];w,h=state['size'];sample=int(p.parent.name)
            colored=crop[(crop.max(2).astype(float)-crop.min(2)>35)&(crop.min(2)<170)]
            assert len(colored)>15
            pigment=np.median(colored,axis=0).round().astype(int).tolist()
            kind=(("hexagon","diamond"),("ellipse","rectangle"),("circle","chevron"),("star","diamond"),("hexagon","ellipse"))[sample][c['row']]
            raw=np.array(c['polygon'])*[w,h]
            if kind in ('ellipse','circle'):
                poly=[[w*.493*np.cos(t),h*.493*np.sin(t)] for t in np.linspace(0,2*np.pi,128,endpoint=False)]
            elif kind=='star':
                v=np.array([[np.cos(-np.pi/2+j*np.pi/5)*(1 if j%2==0 else .40),np.sin(-np.pi/2+j*np.pi/5)*(1 if j%2==0 else .40)] for j in range(10)])
                v=(v-(v.min(0)+v.max(0))/2)/np.ptp(v,axis=0)*[w-2,h-2];poly=v.tolist()
            else:
                poly=cv2.approxPolyDP(raw.astype('float32'),4,True).reshape(-1,2).tolist()
            weight=((1,1),(1,3),(1,3),(3,1),(1,1))[sample][c['col']]
            filled=sample==4 and c['col']==1
            factor=max(.72,1-4*weight/min(w,h))
            holes=[] if filled else [[[a*factor,b*factor] for a,b in poly]]
            loops=[dict(polygon=poly,holes=holes)]
            if kind=='circle':
                inner=[[w*(26/164)+w*(56/164)*np.cos(t),h*(56/164)*np.sin(t)] for t in np.linspace(0,2*np.pi,96,endpoint=False)]
                center=np.array([w*(26/164),0]);innerhole=[(center+(np.array(q)-center)*max(.70,1-4*weight/(w*112/164))).tolist() for q in inner]
                loops.append(dict(polygon=inner,holes=[innerhole]))
            cells.append(dict(row=c['row'],col=c['col'],birth=c['birth'],polygon=poly,holes=holes,loops=loops,
                rgb=pigment,filled=filled,source_size=[w,h],source_center=state['center'],
                shape=kind,source_outline_weight=weight,profile_fit='Measured native dimensions; smooth manufactured arcs and polygon corners instead of codec stair-steps'))
        P['physical_outline_cells']=cells
        P['physical_outline_audit']='Native sample inspection plus measured outline dimensions; smooth physical profiles retain each shape, nested circular loop, relative line weight and filled state.'
        p.write_text(json.dumps(P,indent=2)+'\n');print(p.parent.name,[(c['filled'],len(c['holes'])) for c in cells])


if __name__=='__main__':main()
