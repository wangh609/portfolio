"use strict";
const controls=[
  {forward:'KeyW',left:'KeyA',right:'KeyD',lamp:'KeyF',front:'KeyE',fail:'KeyS'},
  {forward:'ArrowUp',left:'ArrowLeft',right:'ArrowRight',lamp:'Slash',front:'Period',fail:'ArrowDown'}
];
const turnRate=Math.PI/3,walkSpeed=1;
const meetRadius=1.45,fallMs=680,groundMs=2000,blockerLimit=20;
const blockerRadius=.43,contactRadius=.50+blockerRadius,bodyHalf=.37;
// Distance to the centre line of the sideways capsule, across the corridor.
function bodyDistance(b,x,z){
  const dx=x-b.x,dz=z-b.z;
  const u=Math.max(-bodyHalf,Math.min(bodyHalf,dx*b.ax+dz*b.az));
  return Math.hypot(dx-b.ax*u,dz-b.az*u);
}
function fallPose(b,now){
  const f=Math.max(0,Math.min(1,(now-b.spawned)/fallMs));
  // Quadratic drop. Finish the quarter turn just before ground contact.
  const turn=Math.min(1,f/.94);
  const angle=b.roll*Math.PI*.5*turn*turn*(3-2*turn);
  const y=b.rest+(Maze.ceiling-b.pivot-b.rest)*(1-f*f);
  return {y,angle};
}
function makePlayer(start,id,animal){
  return {...start,id,animal:Number.isInteger(animal)?animal:(id===0?4:3),control:controls[id],keys:new Set(),used:new Set(),
    gait:0,illusion:null,lamp:true,stats:{blind:0,marks:0,fooled:0},
    combo:"",lastTap:0,boostUntil:0,tinyUntil:0,wall:null,
    ghost:null,burst:null,untilGhost:4+Math.random()*2,retryGhost:0,
    blockers:[],blockerBursts:[],obstructed:false,notice:'',noticeType:'',noticeUntil:0};
}
function turning(p){return p.keys.has(p.control.left)||p.keys.has(p.control.right)}
function hidesArrow(p){return p.keys.has(p.control.forward)}
function expireBlockers(p,now){
  // The spawn order also orders the two deadlines. Do not replay stale bursts
  // after the page has been in the background.
  while(p.blockerBursts.length&&now-p.blockerBursts[0].start>=burstDuration)p.blockerBursts.shift();
  let expired=0;
  for(const b of p.blockers){
    if(now<b.expires)break;
    if(now-b.expires<burstDuration){
      p.blockerBursts.push({x:b.x,z:b.z,id:b.source,start:b.expires,caught:false,ground:true});
    }
    expired++;
  }
  if(expired)p.blockers=p.blockers.slice(expired);
}
function spawnBlocker(target,source,now){
  expireBlockers(target,now);expireBlockers(source,now);
  if(target.blockers.length+source.blockers.length>=blockerLimit)return false;
  const [fx,fz]=Maze.facing(target.dir,target.yaw);
  const side=Math.random()<.5?1:-1;
  // Leave a stride during the fall and room for the entire sideways body.
  function place(ahead,across,turn=0){
    const [dx,dz]=turn?Maze.facing(target.dir,target.yaw+turn):[fx,fz];
    const x=target.x+dx*ahead+dz*across,z=target.z+dz*ahead-dx*across;
    const b={x,z,ax:dz,az:-dx,dir:(target.dir+2)%4,yaw:target.yaw+turn,
      id:2,source:source.id,lamp:false,roll:Math.sign(across)||side,
      spawned:now,lands:now+fallMs,expires:now+fallMs+groundMs};
    if(bodyDistance(b,target.x,target.z)<contactRadius||bodyDistance(b,source.x,source.z)<contactRadius)return false;
    for(const d of [0,-bodyHalf,bodyHalf]){
      const px=x+d*b.ax,pz=z+d*b.az;
      if(Maze.blocked(px,pz,blockerRadius)||target.blockers.some(old=>bodyDistance(old,px,pz)<2*blockerRadius))return false;
    }
    if(!Maze.clearPath(target,b))return false;
    b.animal=Math.floor(Math.random()*Animals.names.length);
    const shape=Animals.bounds(b.animal);
    b.pivot=shape.height*.5;
    b.rest=b.roll>0?-shape.left:shape.right;
    target.blockers=[...target.blockers,b];
    return true;
  }
  for(let row=0;row<14;row++){
    const ahead=1.65+row*1.02;
    for(const offset of [.50,-.50,0,.91,-.91,1.38,-1.38]){
      if(Math.abs(offset)>.44*(ahead+1.1))continue;
      if(place(ahead,side*offset))return true;
    }
  }
  // At a dead end the side of the third-person view may be the only free spot.
  for(const ahead of [1.35,1.15,1.05,.96,.92,.85,.60,.35,0]){
    for(const offset of [.55,-.55,.83,-.83,1,-1,0])if(place(ahead,side*offset))return true;
  }
  // In a tight corner, align the body with a nearby wall instead of clipping it.
  const quarter=Math.PI/2;
  const align=Math.round(target.yaw/quarter)*quarter-target.yaw;
  if(Math.abs(align)>.001){
    for(const ahead of [1.4,1.05,.92])for(const offset of [.55,-.55,0]){
      if(place(ahead,side*offset,align))return true;
    }
  }
  return false;
}
// Per-player command buffer. Only key-down edges count, independently of movement.
const commands=[
  ['AAADDDAAA','DDDAAADDD','warp'],
  ['AAWWDD','DDWWAA','power'],
  ['AADDAADD','DDAADDAA','tiny'],
  ['ADADADWW','DADADAWW','wall']
];
const tapGap=650,boostMs=6000,tinyMs=5000,wallMs=4000;
function expireSkills(p,now){
  if(p.boostUntil<=now)p.boostUntil=0;
  if(p.tinyUntil<=now)p.tinyUntil=0;
  if(p.wall&&p.wall.until<=now)p.wall=null;
}
function interfered(p,other){return !p.boostUntil&&turning(other)}
function hiddenMarker(p,other){return !p.boostUntil&&hidesArrow(other)}
function warp(p,source){
  const choices=[];
  for(let j=0;j<Maze.N;j++)for(let i=0;i<Maze.N;i++){
    const x=(i+.5)*Maze.tile,z=(j+.5)*Maze.tile;
    if(Math.hypot(x-p.x,z-p.z)<Maze.tile||Math.hypot(x-source.x,z-source.z)<Maze.tile)continue;
    if(!Maze.blocked(x,z))choices.push({x,z});
  }
  if(!choices.length)return;
  Object.assign(p,choices[Math.floor(Math.random()*choices.length)]);
  p.ghost=p.burst=p.wall=p.illusion=null;
  p.noticeUntil=0;p.gait=0;p.blockers=[];p.blockerBursts=[];p.obstructed=false;
  p.untilGhost=4+Math.random()*2;
}
function makeWall(p,now){
  const [fx,fz]=Maze.facing(p.dir,p.yaw);
  // Place in the clear part of the view ray. At a dead end it sits just off the stone.
  const distance=Math.min(1.9,Maze.cameraDistance(p,-fx,-fz,1.9));
  const mid={x:p.x+fx*distance,z:p.z+fz*distance};
  const left=Maze.cameraDistance(mid,-fz,fx,1.58)+.11;
  const right=Maze.cameraDistance(mid,fz,-fx,1.58)+.11;
  // Allow the back plate to overlap the end of a wall without narrowing its sign.
  const width=Math.max(1.36,left+right),offset=(right-left)*.5;
  return {x:mid.x-fz*offset,z:mid.z+fx*offset,fx,fz,half:width*.5,until:now+wallMs};
}
function wallDistance(w,x,z){
  const dx=x-w.x,dz=z-w.z;
  const edge=Math.max(0,Math.abs(dz*w.fx-dx*w.fz)-w.half);
  return Math.hypot(edge,dx*w.fx+dz*w.fz);
}
function wallRay(w,p,dx,dz,limit){
  if(!w)return limit;
  const rate=w.fx*dx+w.fz*dz;
  if(Math.abs(rate)<1e-8)return limit;
  const d=((w.x-p.x)*w.fx+(w.z-p.z)*w.fz)/rate;
  if(d<=0||d>=limit||wallDistance(w,p.x+d*dx,p.z+d*dz)>1e-5)return limit;
  return Math.max(.01,d-.09);
}
function comboTap(p,other,key,now){
  if(now-p.lastTap>tapGap)p.combo='';
  p.lastTap=now;p.combo=(p.combo+key).slice(-9);
  for(const [normal,mirror,skill] of commands){
    if(!p.combo.endsWith(normal)&&!p.combo.endsWith(mirror))continue;
    p.combo='';
    if(skill==='power'){
      p.boostUntil=now+boostMs;
      p.tinyUntil=0;p.blockers=[];p.wall=null;p.obstructed=false;
    }else if(!other.boostUntil){
      if(skill==='warp')warp(other,p);
      if(skill==='tiny')other.tinyUntil=now+tinyMs;
      if(skill==='wall')other.wall=makeWall(other,now);
    }
    return;
  }
}
// Report only a new blocker that survives this input (a warp can clear it).
function pressControl(p,other,code,now){
  if(p.keys.has(code))return false;
  p.keys.add(code);
  const {left,right,forward}=p.control;
  const key=code===left?'A':code===right?'D':code===forward?'W':'';
  if(!key){p.combo='';return false}
  expireSkills(p,now);expireSkills(other,now);
  let spawned=false;
  if(!other.boostUntil){
    if(key==='W')p.stats.marks++;
    else spawned=spawnBlocker(other,p,now);
  }
  comboTap(p,other,key,now);
  return spawned&&other.blockers.length>0;
}
function releaseControl(p,code){p.keys.delete(code)}
function tryMove(p,axis,dist,now){
  const x=p.x+(axis==='x'?dist:0),z=p.z+(axis==='z'?dist:0);
  if(Maze.blocked(x,z))return false;
  if(p.wall){
    const gap=wallDistance(p.wall,x,z);
    if(gap<.5&&gap<wallDistance(p.wall,p.x,p.z))return false;
  }
  for(const b of p.blockers){
    // An overhead animal does not obstruct movement until it reaches head level.
    if(now<b.lands&&fallPose(b,now).y-b.pivot>1.6)continue;
    const next=bodyDistance(b,x,z);
    if(next<contactRadius&&next<bodyDistance(b,p.x,p.z)){
      p.obstructed=true;
      return false;
    }
  }
  p.x=x;p.z=z;return true;
}
function advance(p,dt,now){
  expireSkills(p,now);expireBlockers(p,now);
  p.obstructed=false;
  const {forward,left,right}=p.control;
  // dir is the initial heading. Only the player's steering changes yaw.
  const delta=(Number(p.keys.has(left))-Number(p.keys.has(right)))*turnRate*dt;
  p.yaw+=delta;
  if(!p.keys.has(forward)){p.gait=0;return}
  // Integrate the arc over this step, then slide along any walls reached.
  const half=delta/2,step=walkSpeed*(p.tinyUntil?.30:1)*dt*(half?Math.sin(half)/half:1);
  const [fx,fz]=Maze.facing(p.dir,p.yaw-half);
  const x=p.x,z=p.z;
  if(Math.abs(fx)>1e-8)tryMove(p,'x',fx*step,now);
  if(Math.abs(fz)>1e-8)tryMove(p,'z',fz*step,now);
  const distance=Math.hypot(p.x-x,p.z-z);
  p.gait=distance>0?p.gait+distance*4.66:0;
  if(distance>0){
    p.untilGhost-=distance;
    checkIllusions(p,x,z,p.x,p.z,now);
  }
}
function meeting(a,b){
  if(Math.hypot(a.x-b.x,a.z-b.z)>meetRadius)return null;
  const x=(a.x+b.x)/2,z=(a.z+b.z)/2;
  // Reject a meeting through a wall end or corner.
  if(!Maze.clearPath(a,b))return null;
  for(const w of [a.wall,b.wall])if(wallRay(w,a,b.x-a.x,b.z-a.z,1)<1)return null;
  const scores=Maze.starts.map(start=>Math.round(100*Math.hypot(x-start.x,z-start.z))/100);
  return {x,z,scores,winner:scores[0]===scores[1]?null:scores[0]>scores[1]?0:1};
}


// One shared pack. Lamps switch off on exhaustion and must be re-enabled manually.
function makeBattery(){return {charge:100,locked:false}}
function toggleLamp(p,pack){
  if(!pack.locked)p.lamp=!p.lamp;
}
function updateBattery(pack,pair,dt){
  const lights=Number(pair[0].lamp)+Number(pair[1].lamp);
  if(lights){
    pack.charge=Math.max(0,pack.charge-lights*dt);
    if(pack.charge<1e-7){
      pack.charge=0;pack.locked=true;
      for(const player of pair)player.lamp=false;
    }
  }else{
    pack.charge=Math.min(100,pack.charge+dt*5);
    if(pack.charge>=20-1e-7)pack.locked=false;
  }
}
// A decoy belongs only to its observer. It is never part of the physical player pair.
function findDecoy(p,other){
  const [fx,fz]=Maze.facing(p.dir,p.yaw);
  // Search from far to near, keeping the whole approach free of walls.
  for(let d=7.5;d>=4;d-=.5){
    const ghost={x:p.x+fx*d,z:p.z+fz*d,id:other.id,animal:other.animal,dir:(p.dir+2)%4,yaw:p.yaw,
      remaining:d-3.2,lamp:other.lamp,gait:0,age:0,dx:-fx,dz:-fz};
    if(Maze.blocked(ghost.x,ghost.z)||!Maze.clearPath(p,ghost))continue;
    let free=true;
    for(let s=.25;s<d;s+=.25){
      if(Maze.blocked(p.x+fx*s,p.z+fz*s,.43)){free=false;break}
    }
    if(free)return ghost;
  }
  return null;
}
const burstDuration=1050;
function vanishDecoy(p,now,caught=false){
  if(!p.ghost)return;
  const {x,z,id}=p.ghost;
  p.burst={x,z,id,caught,start:now};
  p.ghost=null;
}
function updateDecoy(p,other,dt,now){
  if(p.burst&&now-p.burst.start>=burstDuration)p.burst=null;
  const realClose=Math.hypot(other.x-p.x,other.z-p.z)<12;
  if(realClose){vanishDecoy(p,now);return false}
  const blind=interfered(p,other);
  if(!p.ghost){
    if(p.untilGhost>0||blind||!p.lamp||now<p.retryGhost)return false;
    p.retryGhost=now+500;
    p.ghost=findDecoy(p,other);
    if(p.ghost)p.untilGhost=18+Math.random()*14;
    return false;
  }
  const g=p.ghost;
  g.age+=dt;
  if(g.age>12){vanishDecoy(p,now);return false}
  if(blind||!p.lamp)return false;
  const step=Math.min(g.remaining,.62*dt),x=g.x+step*g.dx,z=g.z+step*g.dz;
  if(step>0&&!Maze.blocked(x,z)){g.remaining-=step;g.x=x;g.z=z;g.gait+=step*4.66}
  else g.gait=0;
  if(Math.hypot(g.x-p.x,g.z-p.z)<=2.15&&Maze.clearPath(p,g)){
    vanishDecoy(p,now,true);p.stats.fooled++;
    p.noticeType='mistake';p.notice='认错人了。';p.noticeUntil=now+1900;
    return true;
  }
  return false;
}
