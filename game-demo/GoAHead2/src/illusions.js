"use strict";
// Trigger strips span the walkable corridor. Coordinates are in maze metres.
const entranceZones=[
  [2,4.2,1.85,.28,'arrow'],[2,11,1.85,.28,'item'],[2,18,1.85,.28,'exit'],
  [10,6,1.85,1.85,'item'],[14,22,1.85,1.85,'arrow'],[26,18,1.85,1.85,'arrow'],
  [18,26,1.85,1.85,'item'],[30,34,1.85,1.85,'exit'],[38,34,1.85,1.85,'arrow']
];
const illusionZones=entranceZones.concat(entranceZones.map(([x,z,...rest])=>
  [Maze.extent-x,Maze.extent-z,...rest]));
function entersStrip(ax,az,bx,bz,zone){
  const [cx,cz,hw,hd]=zone;let first=0,last=1;
  for(const [a,b,c,r] of [[ax,bx,cx,hw],[az,bz,cz,hd]]){
    if(b===a){if(Math.abs(a-c)>r)return false;continue}
    const lo=(c-r-a)/(b-a),hi=(c+r-a)/(b-a);
    first=Math.max(first,Math.min(lo,hi));last=Math.min(last,Math.max(lo,hi));
  }
  return first<=last;
}
function spawnIllusion(p,kind,now){
  const [fx,fz]=Maze.facing(p.dir,p.yaw),sides=kind==='item'?shuffle([-.72,0,.72]):shuffle([-.72,.72,0]);
  const type=['flashlight','map','camera','bin'][Math.floor(Math.random()*4)];
  // Test the footprint as well as the line back to the player before placing a prop.
  for(const size of [1.12,.78,.54])for(const back of [.44,.30,.17])for(const side of sides){
    const x=p.x-fx*back-fz*side,z=p.z-fz*back+fx*side;
    const radius=kind==='item'?.32:size*.51,midX=(p.x+x)/2,midZ=(p.z+z)/2;
    if(Maze.blocked(x,z,radius)||Maze.blocked(midX,midZ,.14))continue;
    return {x,z,size,kind,type,dir:p.dir,yaw:p.yaw,start:now,end:now+5400,alpha:1,look:0};
  }
  return {x:p.x-fx*.1,z:p.z-fz*.1,size:.45,kind,type,dir:p.dir,yaw:p.yaw,start:now,end:now+5400,alpha:1,look:0};
}
function paintExitSign(g,x,arrow){
  g.save();g.translate(x,0);
  g.fillStyle=arrow?'#28573d':'#396b4c';g.fillRect(7,34,242,187);g.strokeStyle=arrow?'#9ab197':'#c5d7ad';g.lineWidth=7;g.lineJoin='round';
  g.beginPath();g.moveTo(11,45);g.lineTo(239,40);g.lineTo(242,212);
  g.lineTo(15,215);g.lineTo(13,38);g.stroke();
  g.fillStyle=g.strokeStyle;
  if(arrow){
    // Open door, a running figure, and a broad arrow pointing towards the player.
    g.fillRect(37,63,36,6);g.fillRect(37,68,6,65);
    g.beginPath();g.arc(84,77,9,0,2*Math.PI);g.fill();g.lineWidth=8;g.lineCap='round';
    for(const line of [[[61,104],[74,89],[87,96],[100,93]],[[76,94],[68,111],[82,118],[87,133]],[[69,111],[58,126],[48,127]]]){
      g.beginPath();line.forEach(([px,py],i)=>i?g.lineTo(px,py):g.moveTo(px,py));g.stroke();
    }
    g.beginPath();const pts=[[161,65],[181,65],[181,104],[205,104],[171,139],[137,104],[161,104]];
    pts.forEach(([px,py],i)=>i?g.lineTo(px,py):g.moveTo(px,py));g.closePath();g.fill();
  }else{
    g.textAlign='center';g.font='bold 65px Arial';g.fillText('EXIT',128,128);
  }
  g.textAlign='center';g.font='900 34px '+getComputedStyle(document.body).fontFamily;g.fillText(arrow?'安全通道':'安全出口',128,185);g.restore();
}
function buildProp(vertices,illusion){
  const mesh=[],metal=[.41,.43,.38],dark=[.19,.22,.20],brass=[.57,.49,.32],paper=[.66,.63,.50],green=[.50,.68,.48];
  const block=(x,y,z,w,h,d,color)=>box(mesh,x,y,z,w,h,d,color,6);
  const tube=(p,q,r1,r2,color)=>limb(mesh,p,q,r1,r2,color,6);
  let top;
  switch(illusion.type){
    case 'flashlight':
      tube([-.19,.09,.02],[.11,.09,.02],.059,.061,dark);
      for(const x of [-.14,-.09,-.04])tube([x,.09,.02],[x+.014,.09,.02],.064,.064,metal);
      tube([.09,.09,.02],[.20,.09,.02],.061,.095,brass);
      tube([.20,.09,.02],[.211,.09,.02],.085,.085,paper);top=.2;break;
    case 'camera':
      block(0,.13,0,.38,.24,.16,metal);block(0,.22,-.01,.35,.052,.18,dark);
      block(-.08,.27,0,.12,.07,.11,brass);tube([.04,.12,-.06],[.04,.12,-.18],.093,.085,dark);
      tube([.04,.12,-.18],[.04,.12,-.192],.065,.06,green);top=.30;break;
    case 'map':
      for(let i=0;i<3;i++){const x=-.16+i*.16,y=.052+(i%2)*.025;
        block(x,y,0,.163,.036,.33,i===1?paper:[.54,.55,.42]);
        block(x,y+.02,.035,.011,.006,.22,metal);
        block(x+.02,y+.022,-.036,.11,.006,.013,brass);}
      top=.12;break;
    case 'bin':
      tube([0,.018,0],[0,.49,0],.15,.197,metal);
      tube([0,.47,0],[0,.51,0],.205,.205,brass);block(0,.524,0,.13,.028,.046,dark);
      for(let i=0;i<8;i++){const a=i*Math.PI/4,c=Math.cos(a),s=Math.sin(a);
        tube([.15*c,.07,.15*s],[.184*c,.45,.184*s],.008,.01,dark);}
      top=.54;break;
  }
  const glow=[.70,.78,.49];
  box(mesh,0,top+.29,0,.04,.17,.024,glow,7);box(mesh,0,top+.16,0,.042,.04,.026,glow,7);
  const [fx,fz]=Maze.facing(illusion.dir,illusion.yaw);
  for(let i=0;i<mesh.length;i+=12){
    const [x,y,z,nx,ny,nz]=mesh.slice(i,i+6);
    vertices.push(illusion.x+fz*x+fx*z,y,illusion.z-fx*x+fz*z,fz*nx+fx*nz,ny,-fx*nx+fz*nz,...mesh.slice(i+6,i+12));
  }
}
