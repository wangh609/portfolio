"""Create a six-frame toy RGB-D input; NOT a real-scene accuracy benchmark."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parents[1]


def create(output):
    output=Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError('Nonempty input directory preserved: '+str(output))
    for name in ('rgb','depth','pose'):(output/name).mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(31)
    # Uniform depth planes with textured foreground patches allow ORB matching.
    textures=[rng.integers(45,225,(100,120,3),dtype=np.uint8) for _ in range(2)]
    rows=[]
    for frame in range(6):
        rgb=np.full((480,640,3),125,np.uint8)
        depth=np.zeros((480,640),np.uint16)
        for k,(x,y,z) in enumerate([(170+frame*2,170,0.80),(360,250,0.86)]):
            rgb[y:y+100,x:x+120]=textures[k]
            depth[y:y+100,x:x+120]=round(z*5000)
        stem=f'{frame:06d}'
        assert cv2.imwrite(str(output/'rgb'/f'{stem}.png'),rgb)
        assert cv2.imwrite(str(output/'depth'/f'{stem}.png'),depth)
        np.savetxt(output/'pose'/f'{stem}.txt',np.eye(4),fmt='%.9f')
        rows.append([frame,frame/15,f'rgb/{stem}.png',f'depth/{stem}.png',f'pose/{stem}.txt'])
    with (output/'manifest.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream)
        writer.writerow(['frame_id','timestamp','rgb_path','depth_path','pose_path'])
        writer.writerows(rows)
    config=json.loads((ROOT/'configs/tabletop.json').read_text())
    # Synthetic camera frame is also the world frame; avoid filtering the toy planes.
    config['podp'].update(workspace_min_x=-1.,workspace_max_x=1.,workspace_min_y=-1.,
        workspace_max_y=1.,workspace_min_z=.5,workspace_max_z=1.2,
        maximum_colour_distance=450.)
    (output/'config.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
    print('SYNTHETIC_ONLY; no object masks or motion ground truth supplied to inference')
    print(output/'manifest.csv')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    create(parser.parse_args().output)
