// node tools/test-duo.cjs — standalone checks for map and simulation.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const assert=require('node:assert/strict');
const context=vm.createContext({checkIllusions(){}});
const api=vm.runInContext(['maze','duo','animals','ink'].map(file=>
  fs.readFileSync(path.join(__dirname,'../src',file+'.js'),'utf8')).join('\n')+
  '\n;({Maze,makePlayer,pressControl,releaseControl,turning,hidesArrow,expireBlockers,advance,meeting,makeBattery,updateBattery,toggleLamp,updateDecoy,inkBurst,burstDuration})',context);
const {Maze,makePlayer,pressControl,releaseControl,turning,hidesArrow,expireBlockers,advance,meeting,makeBattery,updateBattery,toggleLamp,updateDecoy,inkBurst,burstDuration}=api;
const {N,tile,starts}=Maze;
const paths=new Map([[0,[]]]);
let dead=0;
for(const [cell,route] of paths){
  const x=cell%N,z=Math.floor(cell/N),ways=Maze.exits(x,z);
  if(ways.length===1)dead++;
  Maze.headings.forEach(([dx,dz],dir)=>{
    assert.equal(Maze.blocked((x+.5+dx/2)*tile,(z+.5+dz/2)*tile),!ways.includes(dir));
    if(!ways.includes(dir))return;
    assert(x+dx>=0&&x+dx<N&&z+dz>=0&&z+dz<N);
    const next=cell+dx+dz*N;
    if(!paths.has(next))paths.set(next,[...route,dir]);
  });
}
assert.equal(Maze.walls.size,242);
assert.equal(paths.size,225);
assert.equal(dead,8);
const route=paths.get(N*N-1);
assert.equal(route.length,36);
let now=0;
function tick(p){now+=1000/60;advance(p,1/60,now)}
function face(p,dir){
  const [fx,fz]=Maze.facing(p.dir,p.yaw),[dx,dz]=Maze.headings[dir];
  const angle=Math.atan2(fz*dx-fx*dz,fx*dx+fz*dz);
  const key=angle>0?p.control.left:p.control.right;
  p.keys.add(key);
  for(let i=0;i<Math.round(Math.abs(angle)*180/Math.PI);i++)tick(p);
  p.keys.delete(key);
  const [x,z]=Maze.facing(p.dir,p.yaw);
  assert(Math.hypot(x-dx,z-dz)<1e-8);
}
function walkCell(p,dir,other){
  face(p,dir);
  const [dx,dz]=Maze.headings[dir],x=p.x+dx*tile,z=p.z+dz*tile,heading=p.yaw;
  let result=null;
  p.keys.add(p.control.forward);
  for(let i=0;i<240;i++){
    tick(p);
    assert(!Maze.blocked(p.x,p.z));
    assert(p.keys.has(p.control.forward));
    assert.equal(p.yaw,heading);
    if(other)result??=meeting(p,other);
  }
  p.keys.delete(p.control.forward);
  assert(Math.hypot(x-p.x,z-p.z)<1e-6);
  return result;
}
// Both players can turn through multiple revolutions, release at an arbitrary
// heading, and follow the corresponding circular arc with forward held.
for(const id of [0,1]){
  const pair=starts.map(makePlayer),p=pair[id],other=pair[1-id];
  for(const [side,sign] of [[p.control.left,1],[p.control.right,-1]]){
    const yaw=p.yaw;
    pressControl(p,other,side,now);
    for(let i=0;i<757;i++)tick(p);
    assert(Math.abs(p.yaw-yaw-sign*757*Math.PI/180)<1e-8);
    releaseControl(p,side);
    const after=p.yaw;
    for(let i=0;i<120;i++)tick(p);
    assert.equal(p.yaw,after);
    assert.equal(p.x,starts[id].x);assert.equal(p.z,starts[id].z);
  }
  const {left,right,forward}=p.control;
  const start=p.yaw;
  pressControl(p,other,left,now);pressControl(p,other,right,now);
  tick(p);assert.equal(p.yaw,start);
  releaseControl(p,right);
  pressControl(p,other,forward,now);
  for(let i=0;i<30;i++)tick(p);
  releaseControl(p,left);
  const sign=id===0?1:-1,R=3/Math.PI;
  assert(Math.abs(p.x-starts[id].x-sign*R*(1-Math.cos(Math.PI/6)))<1e-7);
  assert(Math.abs(p.z-starts[id].z-sign*R*.5)<1e-7);
  const heading=p.yaw,x=p.x,z=p.z;
  for(let i=0;i<30;i++)tick(p);
  assert.equal(p.yaw,heading);
  assert(Math.abs(Math.hypot(p.x-x,p.z-z)-.5)<1e-7);
  assert(hidesArrow(p)&&!turning(p));
}
console.log('PASS: both players, unlimited left/right, release, steering + forward, simultaneous keys.');
// Walk the whole route in both directions using the normal turning and contact code.
for(const id of [0,1]){
  const pair=starts.map(makePlayer),p=pair[id],other=pair[1-id];
  const dirs=id===0?route:[...route].reverse().map(d=>(d+2)%4);
  let result;
  for(const dir of dirs)result=walkCell(p,dir,other);
  assert.equal(result.winner,id);
}
assert.equal(meeting({x:29.5,z:30},{x:30.5,z:30}).winner,null);
assert.equal(meeting({x:3.4,z:2},{x:4.6,z:2}),null);
assert.equal(meeting(...starts),null);
for(const [cell,dirs] of paths){
  if(Maze.exits(cell%N,Math.floor(cell/N)).length!==1)continue;
  const id=cell===0?1:0,p=makePlayer(starts[id],id);
  const way=id===1?[...route].reverse().map(d=>(d+2)%4):dirs;
  for(const dir of way)walkCell(p,dir);
  p.keys.add(p.control.forward);
  for(let i=0;i<145;i++)tick(p);
  const wallX=p.x,wallZ=p.z,heading=p.yaw;
  for(let i=0;i<150;i++)tick(p);
  assert.equal(p.x,wallX);assert.equal(p.z,wallZ);assert.equal(p.yaw,heading);
  p.keys.clear();
  const escape=Maze.exits(cell%N,Math.floor(cell/N))[0];
  face(p,escape);
  p.keys.add(p.control.forward);
  for(let i=0;i<240;i++)tick(p);
  assert(Math.hypot(p.x-wallX,p.z-wallZ)>3.99);
  assert(!Maze.blocked(p.x,p.z));
}
// The same uninterrupted keypress drives movement and hides the opponent's arrow.
for(const id of [0,1]){
  const pair=starts.map(makePlayer),p=pair[id],other=pair[1-id];
  assert.equal(pressControl(p,other,p.control.forward,0),false);
  assert(hidesArrow(p)&&!turning(p)&&!other.blockers.length);
  advance(p,1/60,1);
  assert(hidesArrow(p)&&p.keys.has(p.control.forward));
  releaseControl(p,p.control.forward);
  assert(!hidesArrow(p)&&p.stats.marks===1);
  advance(p,1/60,1200);
  assert.equal(pressControl(p,other,p.control.left,1300),true);
  assert.equal(pressControl(p,other,p.control.left,1500),false);
  assert(turning(p)&&!hidesArrow(p));
  assert.equal(other.blockers.length,1);
  const b=other.blockers[0];
  assert.equal(b.lands,1980);
  assert.equal(b.expires-b.lands,2000);
  const pose=vm.runInContext("fallPose",context);
  assert(Math.abs(pose(b,1300).y+b.pivot-Maze.ceiling)<1e-6);
  const mid=pose(b,1640);
  assert(mid.y>b.rest&&mid.y<Maze.ceiling-b.pivot);
  assert(Math.abs(mid.angle)>0&&Math.abs(mid.angle)<Math.PI/2);
  assert.equal(Math.abs(pose(b,b.lands).angle),Math.PI/2);
  assert.deepEqual(pose(b,b.lands),pose(b,b.expires-1));
  assert(!Maze.blocked(b.x,b.z,.43)&&Maze.clearPath(other,b));
  releaseControl(p,p.control.left);
  assert(!turning(p));
  pressControl(other,p,other.control.forward,1300);
  for(let i=1;i<=89;i++)advance(other,1/60,1300+1000*i/60);
  assert(other.obstructed&&other.blockers.length===1);
  assert(Math.hypot(other.x-b.x,other.z-b.z)>=.93);
  const old=other.z;
  advance(other,1/60,b.expires-1);
  assert(other.obstructed&&other.z===old&&!other.blockerBursts.length);
  advance(other,1/60,b.expires);
  assert.equal(other.blockerBursts.length,1);
  const burst=other.blockerBursts[0];
  assert.equal(burst.start,b.expires);assert.equal(burst.id,id);
  assert(burst.ground&&!other.stats.fooled&&!other.burst);
  const ink=inkBurst(burst,.20,0,1);
  assert(ink.length&&ink.every(Number.isFinite));
  expireBlockers(other,b.expires+burstDuration);
  assert.equal(other.blockerBursts.length,0);
  assert(!other.obstructed&&other.blockers.length===0&&other.z!==old);
  other.boostUntil=b.expires+3000;
  assert.equal(pressControl(p,other,p.control.right,b.expires+1500),false);
  assert.equal(other.blockers.length,0);
}
{
  const pair=starts.map(makePlayer);
  for(let j=0;j<27;j++){
    const p=pair[j%2],other=pair[1-j%2];
    const k=j%4<2?p.control.left:p.control.right;
    assert.equal(pressControl(p,other,k,j*15),j<20);releaseControl(p,k);
  }
  assert.equal(pair[0].blockers.length+pair[1].blockers.length,20);
  for(const p of pair){
    assert.equal(p.blockers.length,10);
    for(const b of p.blockers){
      assert(b.animal>=0&&b.animal<9&&b.id===2);
      assert(Maze.clearPath(p,b)&&!Maze.blocked(b.x,b.z,.43));
      for(const c of p.blockers)if(c!==b)assert(Math.hypot(b.x-c.x,b.z-c.z)>=.86);
    }
    expireBlockers(p,2680);
  }
  assert.equal(pair[0].blockers.length+pair[1].blockers.length,19);
  pressControl(pair[0],pair[1],pair[0].control.left,2681);
  assert.equal(pair[0].blockers.length+pair[1].blockers.length,20);
  for(const p of pair){
    expireBlockers(p,3100);
    assert.equal(p.blockerBursts.length,10);
    assert.equal(new Set(p.blockerBursts.map(e=>e.start)).size,10);
    expireBlockers(p,6500);
    assert(!p.blockers.length&&!p.blockerBursts.length);
  }
}
console.log('PASS: bidirectional arrow hiding, turn blindness, collision and expiry, shared 20-animal limit.');
console.log('PASS: 225 cells, 242 walls, 8 blind alleys, 36-step routes both ways, manual U-turns at every dead end, scoring.');


// Both switches tap the same battery. Zero cuts both beams until 20% has recharged.
{
  const pair=starts.map(makePlayer),pack=makeBattery();
  updateBattery(pack,pair,5);
  assert.equal(pack.charge,90);
  toggleLamp(pair[1],pack);
  updateBattery(pack,pair,10);
  assert.equal(pack.charge,80);
  toggleLamp(pair[0],pack);
  updateBattery(pack,pair,3);
  assert.equal(pack.charge,95);
  toggleLamp(pair[1],pack);
  updateBattery(pack,pair,95);
  assert(pack.locked&&pair.every(p=>!p.lamp));
  updateBattery(pack,pair,3.9);toggleLamp(pair[0],pack);
  assert(!pair[0].lamp);
  updateBattery(pack,pair,.1);toggleLamp(pair[0],pack);
  assert(!pack.locked&&pair[0].lamp);
}
for(const id of [0,1]){
  const pair=starts.map(makePlayer),p=pair[id],other=pair[1-id];
  p.untilGhost=0;
  other.keys.add(other.control.left);
  updateDecoy(p,other,1/60,0);
  assert(!p.ghost);
  other.keys.clear();
  updateDecoy(p,other,1/60,0);
  assert(p.ghost&&p.ghost.id===other.id&&!other.ghost);
  assert(Maze.clearPath(p,p.ghost));
  for(let i=1;i<500;i++){
    updateDecoy(p,other,1/60,i*1000/60);
    assert(!Maze.blocked(p.ghost.x,p.ghost.z));
  }
  assert.equal(p.stats.fooled,0);
  p.keys.add(p.control.forward);
  for(let i=500;i<600;i++){
    tick(p);
    updateDecoy(p,other,1/60,i*1000/60);
    assert(!meeting(...pair));
  }
  assert(!p.ghost&&p.stats.fooled===1&&other.stats.fooled===0);
  p.untilGhost=0;other.x=p.x;other.z=p.z+2;
  updateDecoy(p,other,1/60,12000);
  assert(!p.ghost);
}
console.log('PASS: shared charge, lockout, recovery, isolated decoys, collision, stats and real player priority.');

// Check the nine meshes and every possible pairing, including matching species.
const Animals=vm.runInContext('Animals',context);
assert.equal(new Set(Animals.names).size,9);
const fingerprints=new Set();
for(let id=0;id<9;id++){
  const data=Animals.mesh(id);
  assert.equal(data.length%36,0);
  assert(data.every(Number.isFinite));
  const groups=new Set(),materials=new Set();
  for(let i=0;i<data.length;i+=12){
    groups.add(data[i+10]);materials.add(data[i+9]);
    assert(Math.abs(data[i])<.51&&data[i+1]>=0&&data[i+1]<1.75);
  }
  for(const part of [-1,0,1,2])assert(groups.has(part));
  for(const kind of [3,8,9])assert(materials.has(kind));
  fingerprints.add(require('node:crypto').createHash('sha256').update(data).digest('hex'));
  for(let second=0;second<9;second++){
    const pair=[makePlayer(starts[0],0,id),makePlayer(starts[1],1,second)];
    for(const player of pair){
      const other=pair[1-player.id];
      player.untilGhost=0;
      updateDecoy(player,other,1/60,20);
      assert.equal(player.ghost.animal,other.animal);
      assert.equal(player.ghost.id,other.id);
      assert(!meeting(...pair));
    }
  }
}
assert.equal(fingerprints.size,9);
console.log('PASS: 9 different voxel meshes, 81 player pairings and 162 decoy identities.');

for(const id of [0,1]){
  const pair=starts.map((start,i)=>makePlayer(start,i)),p=pair[id],other=pair[1-id];
  const pose=[p.x,p.z,p.yaw,p.dir],key=p.control.front;
  assert.equal(key,id===0?'KeyE':'Period');
  pressControl(p,other,key,500);
  advance(p,1/60,510);
  assert.deepEqual([p.x,p.z,p.yaw,p.dir],pose);
  assert(p.keys.has(key)&&!turning(p)&&!hidesArrow(p));
  assert(!other.keys.size&&!other.blockers.length);
  for(const theta of [0,Math.PI/2,Math.PI,-.72,7.9]){
    p.yaw=theta;
    const cam=Maze.frontCamera(p),[fx,fz]=Maze.facing(p.dir,p.yaw);
    assert(Math.hypot(cam.actorX-p.x-2.6*fx,cam.actorZ-p.z-2.6*fz)<1e-6);
    assert(!Maze.blocked(cam.x,cam.z,.07));
  }
  releaseControl(p,key);
  assert(!p.keys.size);
}
console.log('PASS: independent front camera keys, unchanged pose and wall-safe framing.');

// Expiry, yielding to a real player, and being fooled share only the visual effect.
for(const id of [0,1])for(const reason of ['timeout','close','caught']){
  const pair=starts.map((start,i)=>makePlayer(start,i)),p=pair[id],other=pair[1-id];
  p.untilGhost=0;
  updateDecoy(p,other,1/60,1);
  const g=p.ghost;
  assert(g);
  if(reason==='timeout')g.age=12;
  if(reason==='close'){other.x=p.x;other.z=p.z+2}
  if(reason==='caught'){
    const [fx,fz]=Maze.facing(p.dir,p.yaw);
    g.x=p.x+2*fx;g.z=p.z+2*fz;g.remaining=0;
  }
  const caught=reason==='caught';
  assert.equal(updateDecoy(p,other,1/60,100),caught);
  assert(!p.ghost&&!other.burst);
  assert.equal(p.stats.fooled,Number(caught));
  assert.equal(p.burst.caught,caught);
  assert.equal(p.burst.x,g.x);assert.equal(p.burst.z,g.z);
  assert.equal(p.burst.id,other.id);
  const burst=p.burst;
  const particles=inkBurst(burst,.24,0,1);
  assert(particles.length>0&&particles.length%36===0&&particles.every(Number.isFinite));
  assert.equal(inkBurst(burst,1,0,1).length,0);
  updateDecoy(p,other,1/60,100+burstDuration-1);
  assert.strictEqual(p.burst,burst);
  updateDecoy(p,other,1/60,100+burstDuration);
  assert(!p.burst&&!other.burst);
}
console.log('PASS: local ink bursts on all three decoy exits, both players, geometry and cleanup.');

// Exercise the design sheet on both keyboards without duplicating its bindings.
{
  const {hiddenMarker,interfered}=vm.runInContext('({hiddenMarker,interfered})',context);
  const inputs=fs.readFileSync(path.join(__dirname,'../docs/skills.txt'),'utf8').match(/[AWD]{6,9}/g);
  assert.equal(inputs.length,8);
  let t=0;
  function tap(p,other,str){
    for(const c of str){
      const code=p.control[{A:'left',D:'right',W:'forward'}[c]];
      pressControl(p,other,code,t+=70);
      releaseControl(p,code);
    }
    return t;
  }
  for(const id of [0,1])for(const mirror of [0,1]){
    const [warp,power,tiny,wall]=inputs.filter((_,i)=>i%2===mirror);
    const p=makePlayer(starts[id],id),q=makePlayer(starts[1-id],1-id);
    const distance=()=>Math.hypot(q.x-starts[q.id].x,q.z-starts[q.id].z);
    tap(p,q,power.slice(0,2));t+=800;tap(p,q,power.slice(2));
    assert(!p.boostUntil);
    t+=800;
    const held=mirror?p.control.right:p.control.left;
    pressControl(p,q,held,t);pressControl(p,q,held,t+20);
    assert.equal(p.combo.length,1);releaseControl(p,held);
    t+=800;
    tap(p,q,wall);
    assert(q.wall&&!p.wall);
    q.keys.add(q.control.forward);
    // From t+1600 onwards the falling bodies still obstruct the approach.
    for(let i=0;i<142;i++)advance(q,1/60,t+1600+i*1000/60);
    assert(distance()>1.37&&distance()<1.41);
    advance(q,.1,t+4000);
    assert(!q.wall&&distance()>1.46);
    t+=4100;
    const start=distance();
    tap(p,q,tiny);
    for(let i=0;i<60;i++)advance(q,1/60,t+2700+i*1000/60);
    assert(Math.abs(distance()-start-.30)<1e-6);
    advance(q,.1,t+5000);
    assert(!q.tinyUntil&&Math.abs(distance()-start-.40)<1e-6);
    q.keys.clear();t+=5100;
    tap(p,q,tiny);tap(p,q,wall);
    assert(q.wall&&q.tinyUntil&&q.blockers.length);
    const begin=tap(q,p,power);
    assert(q.boostUntil===begin+6000&&!q.tinyUntil&&!q.wall&&!q.blockers.length);
    const pose=[q.x,q.z];
    for(const move of [warp,tiny,wall])tap(p,q,move);
    assert(!q.tinyUntil&&!q.wall&&!q.blockers.length);
    assert.deepEqual([q.x,q.z],pose);
    p.keys.add(p.control.forward);p.keys.add(p.control.left);
    advance(q,0,begin+5999);
    assert(!interfered(q,p)&&!hiddenMarker(q,p));
    advance(q,0,begin+6000);
    assert(interfered(q,p)&&hiddenMarker(q,p));
    p.keys.clear();t=begin+6100;
    tap(p,q,warp);
    assert(Math.hypot(q.x-pose[0],q.z-pose[1])>=tile&&!Maze.blocked(q.x,q.z)&&!meeting(p,q));
    assert(!q.blockers.length);
    for(const c of power){tap(p,q,c);tap(q,p,c)}
    assert(p.boostUntil&&q.boostUntil);
  }
  console.log('PASS: both command sets, timing, immunity, collisions, speed, expiry and concurrent inputs.');
}
{
  function dimensions(mesh){
    let h=0,w=0;
    assert(mesh.length%36===0&&mesh.every(Number.isFinite));
    for(let i=0;i<mesh.length;i+=12){
      h=Math.max(h,mesh[i+1]);w=Math.max(w,Math.abs(mesh[i]));
    }
    return {h,w};
  }
  const small=dimensions(Animals.mesh(0,'tiny')),variants=new Set();
  for(let i=0;i<9;i++){
    const base=dimensions(Animals.mesh(i)),mesh=Animals.mesh(i,'strong'),strong=dimensions(mesh);
    assert(strong.h>base.h*1.2&&strong.w>base.w*1.4);
    assert(Math.abs(small.h/base.h-.25)<.04);
    assert.strictEqual(Animals.mesh(i,'tiny'),Animals.mesh(0,'tiny'));
    variants.add(require('node:crypto').createHash('sha256').update(mesh).digest('hex'));
  }
  assert.equal(variants.size,9);
  console.log('PASS: all enhanced meshes are distinct and the cat is approximately quarter height.');
}

// A single map pass keeps the fixed geometry and only draws visible arrows.
{
  const pair=starts.map(makePlayer);
  const {hiddenMarker}=vm.runInContext('({hiddenMarker})',context);
  for(const mask of [0,1,3,2,0]){
    let clears=0,originCount=0;
    const arrows=[];
    const ctx={
      clearRect(){clears++},strokeRect(){originCount++},fill(){arrows.push(this.fillStyle)},
      beginPath(){},closePath(){},moveTo(){},lineTo(){},stroke(){},save(){},restore(){},rotate(){},translate(){}
    };
    for(const p of pair){
      if(mask&(1<<p.id))p.keys.add(p.control.forward);
      else p.keys.clear();
    }
    Maze.drawMap({width:384,height:384,getContext:()=>ctx},pair,pair.map(p=>hiddenMarker(p,pair[1-p.id])));
    assert.equal(clears,1);assert.equal(originCount,2);
    assert.deepEqual(arrows,['#ff975e','#64dfcd'].filter((_,id)=>!(mask&(1<<(1-id)))));
  }
  console.log('PASS: shared map draws both starts once, with independent arrow hiding and recovery.');
}
