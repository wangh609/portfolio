"use strict";
const Maze = (() => {
  const N=10, tile=4, walls=new Map();
  function segment(axis, line, start, end){
    for(let i=start;i<end;i++) walls.set([axis,line,i].join('/'),{axis,line,i});
  }
  const horizontal=[[0,0,10],[10,0,10],[1,3,7],[1,8,9],[2,1,2],[2,3,4],[2,6,7],[2,9,10],[3,0,2],[3,3,4],[3,5,7],[4,0,1],[4,2,3],[4,4,5],[4,6,7],[5,0,4],[5,7,9],[6,0,1],[6,4,5],[6,6,7],[7,1,2],[7,3,8],[8,2,3],[8,4,6],[8,8,9],[9,3,5],[9,6,7],[9,8,9]];
  const vertical=[[0,0,10],[10,0,10],[1,0,2],[1,7,10],[2,0,1],[2,3,4],[2,5,6],[2,8,10],[3,0,1],[3,2,4],[3,6,8],[4,3,4],[4,8,10],[5,1,3],[5,5,7],[6,1,2],[6,3,4],[6,5,7],[6,9,10],[7,5,6],[7,8,9],[8,1,3],[8,4,5],[8,6,7],[8,8,10],[9,0,1],[9,3,5],[9,6,8]];
  horizontal.forEach(s=>segment('h',...s));vertical.forEach(s=>segment('v',...s));
  function edges(x,z){return [['h',z,x],['v',x+1,z],['h',z+1,x],['v',x,z]].map(k=>k.join('/'))}
  // Open a short link at each blind alley. Every arrival has a forward or sideways escape.
  for(let z=0;z<N;z++)for(let x=0;x<N;x++){
    if((x===0&&z===0)||(x===9&&z===9))continue;
    const e=edges(x,z);
    if(e.filter(k=>!walls.has(k)).length<=1){
      const inner=e.find(k=>{const s=walls.get(k);return s&&s.line>0&&s.line<N});
      if(inner)walls.delete(inner);
    }
  }
  // The starting cell must also allow escape if the player returns to it.
  if(edges(0,0).filter(k=>!walls.has(k)).length===1)walls.delete('v/1/0');
  const wallThickness=1.20, trimDepth=.045;
  const segments=Array.from(walls.values(),s=>{
    const h=s.axis==='h',x=(h?s.i:s.line)*tile,z=(h?s.line:s.i)*tile;
    const half=wallThickness/2+trimDepth;
    return {...s,x,z,minX:x-half,maxX:x+(h?tile:0)+half,
      minZ:z-half,maxZ:z+(h?0:tile)+half};
  });
  function blocked(x,z,r=.50){
    return segments.some(w=>{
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
  function cameraDistance(p,fx,fz){
    const pad=.11;
    let distance=3.25;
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
  function drawMap(canvas){
    const c=canvas.getContext('2d'),s=24,pad=10;c.clearRect(0,0,260,260);
    c.strokeStyle='#c4c4aa';c.lineWidth=wallThickness/tile*s;c.lineCap='square';c.beginPath();
    for(const w of segments){let x=pad+w.x/tile*s,y=pad+w.z/tile*s;c.moveTo(x,y);c.lineTo(x+(w.axis==='h'?s:0),y+(w.axis==='v'?s:0))}
    c.stroke();
    for(const [x,z,sign,col] of [[0,0,-1,'#e1dfc7'],[9,9,1,'#ed8656']]){
      const a=pad+(x+.5)*s,b=pad+(z+.5)*s;c.fillStyle=col;c.beginPath();c.moveTo(a,b+7*sign);c.lineTo(a+6,b-5*sign);c.lineTo(a-6,b-5*sign);c.fill();
    }
  }
  return {N,tile,wallThickness,trimDepth,segments,blocked,cameraDistance,drawMap,edges,walls,headings,facing,start:{x:2,z:1.55,dir:0,yaw:0}};
})();
