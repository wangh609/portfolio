"use strict";
const Maze = (() => {
  const N=15, tile=4, walls=new Map();
  // Edge midpoints sampled from download.png. Rows go east, columns go south.
  const horizontal=[
  "111111111111111",
  "000111010100000",
  "011100001000010",
  "000000110000000",
  "001001111000001",
  "011000000101110",
  "111000011010111",
  "001001001101110",
  "000110110110100",
  "011111001111010",
  "110001100111100",
  "000111011011000",
  "010010111100100",
  "011001000011010",
  "001000100100000",
  "111111111111111"
];
  const vertical=[
  "111111111111111",
  "100110010001110",
  "011000011010000",
  "000100100001100",
  "001111110110111",
  "001111000000010",
  "011001110001100",
  "110011101110010",
  "001000011100010",
  "010101000010100",
  "011110100001010",
  "111111010000101",
  "010100001001011",
  "101110000010110",
  "010100011111000",
  "111111111111111"
];
  for(const [axis,lines] of [['h',horizontal],['v',vertical]]){
    lines.forEach((bits,line)=>[...bits].forEach((bit,i)=>{
      if(bit==='1')walls.set([axis,line,i].join('/'),{axis,line,i});
    }));
  }
  // In the same order as headings (south, west, north, east).
  function exits(x,z){
    return [horizontal[z+1][x],vertical[x][z],horizontal[z][x],vertical[x+1][z]]
      .flatMap((bit,d)=>bit==='0'?[d]:[]);
  }
  const extent=N*tile;
  const starts=[{x:2,z:2,dir:0,yaw:0},{x:extent-2,z:extent-2,dir:2,yaw:0}];
  const wallThickness=1.20, trimDepth=.045, ceiling=3.55;
  const segments=Array.from(walls.values(),s=>{
    const h=s.axis==='h',x=(h?s.i:s.line)*tile,z=(h?s.line:s.i)*tile;
    const half=wallThickness/2+trimDepth;
    return {...s,x,z,minX:x-half,maxX:x+(h?tile:0)+half,
      minZ:z-half,maxZ:z+(h?0:tile)+half};
  });
  // A player or a prop fits within a one-metre margin around its current tile.
  const nearby=Array.from({length:N*N},(_,i)=>{
    const x=(i%N)*tile,z=Math.floor(i/N)*tile;
    return segments.filter(w=>w.minX<=x+tile+1&&w.maxX>=x-1&&w.minZ<=z+tile+1&&w.maxZ>=z-1);
  });
  function blocked(x,z,r=.50){
    if(x<=0||z<=0||x>=extent||z>=extent)return true;
    const candidates=r<=1?nearby[Math.floor(z/tile)*N+Math.floor(x/tile)]:segments;
    return candidates.some(w=>{
      const dx=Math.max(w.minX-x,0,x-w.maxX),dz=Math.max(w.minZ-z,0,z-w.maxZ);
      return dx*dx+dz*dz<r*r;
    });
  }
  const headings=[[0,1],[-1,0],[0,-1],[1,0]];
  function facing(dir,yaw=0){
    const [x,z]=headings[dir],s=Math.sin(yaw),c=Math.cos(yaw);
    return [x*c+z*s,z*c-x*s];
  }
  // Intersect the backwards camera ray with both slabs of each padded wall.
  function cameraDistance(p,fx,fz,distance=3.25){
    const pad=.11;
    for(const w of segments){
      let entry=0,exit=distance;
      for(const [origin,d,low,high] of [[p.x,-fx,w.minX-pad,w.maxX+pad],[p.z,-fz,w.minZ-pad,w.maxZ+pad]]){
        if(Math.abs(d)<1e-9){
          if(origin<low||origin>high){exit=-1;break}
        }else{
          const a=(low-origin)/d,b=(high-origin)/d;
          entry=Math.max(entry,Math.min(a,b));exit=Math.min(exit,Math.max(a,b));
          if(entry>exit)break;
        }
      }
      if(entry<=exit)distance=entry;
    }
    return distance;
  }
  function frontCamera(p){
    const [fx,fz]=facing(p.dir,p.yaw);
    // Keep the scene camera on this side of any wall. The actor gets a fixed
    // portrait distance so even a nose against the wall stays fully in frame.
    const distance=2.6,clearance=cameraDistance(p,-fx,-fz,distance);
    return {x:p.x+fx*clearance,z:p.z+fz*clearance,
      actorX:p.x+fx*distance,actorZ:p.z+fz*distance,eye:1.21,pitch:-.145};
  }
  function clearPath(a,b){
    // Parameterise the whole segment over [0,1], using the same padded walls as the camera.
    return cameraDistance(a,a.x-b.x,a.z-b.z,1)===1;
  }
  function drawMap(canvas,players,hidden){
    const c=canvas.getContext('2d'),pad=12,step=(canvas.width-pad*2)/N;
    c.clearRect(0,0,canvas.width,canvas.height);
    c.strokeStyle='#abc6d5';c.lineWidth=3.8;c.lineCap='square';c.beginPath();
    for(const w of segments){
      const x=pad+w.x/tile*step,y=pad+w.z/tile*step;
      c.moveTo(x,y);c.lineTo(x+(w.axis==='h'?step:0),y+(w.axis==='v'?step:0));
    }
    c.stroke();
    for(const start of starts){
      c.strokeStyle=start===starts[0]?'#ff975e':'#64dfcd';c.lineWidth=3;
      c.strokeRect(pad+start.x/tile*step-6,pad+start.z/tile*step-6,12,12);
    }
    for(const p of players){
      if(hidden[p.id])continue;
      const [fx,fz]=facing(p.dir,p.yaw);
      c.save();c.translate(pad+p.x/tile*step,pad+p.z/tile*step);c.rotate(Math.atan2(fz,fx));
      c.fillStyle=p.id===0?'#ff975e':'#64dfcd';c.strokeStyle='#0c0e0d';c.lineWidth=4;
      c.beginPath();c.moveTo(18,0);c.lineTo(-11,12);c.lineTo(-6,0);c.lineTo(-11,-12);
      c.closePath();c.stroke();c.fill();c.restore();
    }
  }
  return {N,tile,extent,ceiling,wallThickness,trimDepth,segments,blocked,cameraDistance,frontCamera,clearPath,drawMap,exits,walls,headings,facing,starts};
})();
