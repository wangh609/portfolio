"""Render sampled primitive IDs and motion scores; no interpolation or GT masks."""
from pathlib import Path
import argparse
import csv
import numpy as np
import cv2


def render(manifest, output, destination):
    manifest=Path(manifest).resolve();output=Path(output).resolve()
    destination=Path(destination).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise RuntimeError('Nonempty visualization directory preserved')
    destination.mkdir(parents=True,exist_ok=True)
    with manifest.open(newline='',encoding='utf-8') as stream:rows=list(csv.DictReader(stream))
    panels=[]
    for row in rows:
        frame=int(row['frame_id']);src=Path(row['rgb_path'])
        if not src.is_absolute():src=manifest.parent/src
        rgb=cv2.imread(str(src))
        if rgb is None:raise RuntimeError('Image unavailable: '+str(src))
        with np.load(output/'podp_labels'/f'{frame:06d}.npz',allow_pickle=False) as data:
            x=data['pixel_x'].astype(int);y=data['pixel_y'].astype(int)
            ids=data['primitive_id'].astype(np.uint64)
            h=(ids*2654435761)^(ids>>17)
            colors=np.stack([64+(h&159),64+((h>>8)&159),64+((h>>16)&159)],axis=1).astype(np.uint8)
            masks=np.zeros_like(rgb);masks[y,x]=colors
            probability=np.clip(data['dynamic_probability'],0,1)
            motion=rgb.copy()
            pc=cv2.applyColorMap((probability*255).astype(np.uint8).reshape(-1,1),cv2.COLORMAP_TURBO).reshape(-1,3)
            for px,py,col in zip(x,y,pc):cv2.circle(motion,(int(px),int(py)),1,tuple(map(int,col)),-1)
        strip=np.concatenate([rgb,masks,motion],axis=1)
        canvas=np.full((strip.shape[0]+36,strip.shape[1],3),255,np.uint8);canvas[36:]=strip
        for i,label in enumerate(['RGB','Sampled primitive IDs','Motion probability: cool=low, warm=high']):
            cv2.putText(canvas,label,(i*rgb.shape[1]+8,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(30,30,30),1,cv2.LINE_AA)
        assert cv2.imwrite(str(destination/f'{frame:06d}.png'),canvas)
        if len(panels)<6:panels.append(cv2.resize(canvas,(960,258)))
    if panels:assert cv2.imwrite(str(destination/'contact_sheet.png'),np.concatenate(panels,axis=0))
    print('VISUALIZATIONS='+str(destination))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--output',required=True)
    p.add_argument('--destination',required=True)
    a=p.parse_args();render(a.manifest,a.output,a.destination)
