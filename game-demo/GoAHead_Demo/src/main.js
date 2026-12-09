"use strict";
const MEDIA = {failureVideo:"assets/video/failure.mp4",bgm:"assets/audio/BGM.mp3",illusion:"assets/audio/幻觉音效.mp3",steps:"assets/audio/脚步声.mp3"};
const $=id=>document.getElementById(id);
class GameAudio{
  constructor(){
    this.enabled=true;this.ctx=null;this.master=null;
    this.bgm=new Audio(MEDIA.bgm);this.bgm.loop=true;this.bgm.preload='auto';
    this.illusion=new Audio(MEDIA.illusion);this.illusion.preload='auto';this.illusion.volume=.58;
    this.steps=new Audio(MEDIA.steps);this.steps.loop=true;this.steps.preload='auto';this.steps.volume=.46;
    this.walking=false;
  }
  init(){
    const Audio=window.AudioContext||window.webkitAudioContext;if(!Audio)return;
    if(!this.ctx){this.ctx=new Audio();let c=this.ctx;this.master=c.createGain();this.master.gain.value=this.enabled?.26:0;this.master.connect(c.destination);
    }if(this.ctx.state==='suspended')this.ctx.resume().catch(()=>{});
  }
  ambience(on){
    this.setWalking(false);if(this.steps.currentTime>0)this.steps.currentTime=0;
    this.illusion.pause();if(this.illusion.currentTime>0)this.illusion.currentTime=0;
    this.bgm.volume=on?.32:.14;
    if(on&&this.bgm.paused)this.bgm.play().catch(e=>console.warn('BGM',e));
  }
  setWalking(walking){
    if(walking===this.walking)return;
    this.walking=walking;
    if(walking)this.steps.play().catch(e=>{if(e.name!=='AbortError')console.warn('Footsteps',e)});
    else this.steps.pause();
  }
  toggle(){this.enabled=!this.enabled;this.init();this.steps.muted=this.bgm.muted=this.illusion.muted=!this.enabled;if(this.master)this.master.gain.setTargetAtTime(this.enabled?.26:0,this.ctx.currentTime,.035);return this.enabled}
  note(from,to,len,vol,wave='sine',delay=0){if(!this.ctx)return;let c=this.ctx,t=c.currentTime+delay,o=c.createOscillator(),g=c.createGain();
    o.type=wave;o.frequency.setValueAtTime(from,t);o.frequency.exponentialRampToValueAtTime(to,t+len);g.gain.setValueAtTime(.001,t);g.gain.exponentialRampToValueAtTime(vol,t+.025);g.gain.exponentialRampToValueAtTime(.001,t+len);o.connect(g).connect(this.master);o.start(t);o.stop(t+len+.02);o.onended=()=>{o.disconnect();g.disconnect()}
  }
  cue(type){
    if(type==='fail'||type==='win'){
      try{this.init()}catch{return}
    }
    if(type==='fail'){this.note(145,32,.9,.37,'sawtooth');this.note(289,67,.59,.12,'triangle')}
    else if(type==='win'){[144,181,216].forEach((f,i)=>this.note(f,f*1.01,1.1,.16,'sine',i*.18))}
    else{this.illusion.currentTime=0;this.illusion.play().catch(e=>console.warn('Illusion audio',e))}
  }
}
const audioGame=new GameAudio(),keys=new Set(),used=new Set();
let player={...Maze.start},phase='ready',began=0,elapsed=0,turn=null,illusion=null,gait=0,lastFrame=performance.now(),frightTimer=0,renderer;
function state(s){phase=s;document.body.dataset.phase=s}
function asTime(ms){const d=Math.floor(Math.max(ms,0)/100);return String(Math.floor(d/600)).padStart(2,'0')+':'+String(Math.floor(d/10)%60).padStart(2,'0')+'.'+d%10}
function showTime(){const text=asTime(elapsed);if($('time').textContent!==text)$('time').textContent=text}
let frameRequest=0;
function begin(){
  if(!renderer||!['ready','won','lost'].includes(phase))return;clearTimeout(frightTimer);const v=$('failureVideo');v.onended=v.onerror=null;v.pause();v.style.display='none';
  $('face').style.display='';$('outcome').hidden=true;$('credits').hidden=true;$('cueNotice').hidden=true;$('fright').hidden=true;
  player={...Maze.start};turn=null;illusion=null;keys.clear();used.clear();gait=0;
  elapsed=0;showTime();began=performance.now();lastFrame=began;state('playing');document.activeElement?.blur();
  if(!frameRequest)frameRequest=requestAnimationFrame(frame);
  audioGame.ambience(true);
}
function outcome(win){
  state(win?'won':'lost');$('fright').hidden=true;$('outcome').hidden=false;$('credits').hidden=!win;
  $('outcomeLabel').textContent=win?'观测结束  /  已脱离迷宫':'观测中断  /  规则失效';
  $('outcomeTitle').textContent=win?'你走出来了。':'你回头了。';
  $('outcomeText').textContent=(win?'通关用时  ':'本局用时  ')+asTime(elapsed);
  $('restart').focus({preventScroll:true});
}
function finish(win){
  if(phase!=='playing')return;elapsed=performance.now()-began;showTime();keys.clear();gait=0;illusion=null;
  $('cueNotice').hidden=true;audioGame.ambience(false);audioGame.cue(win?'win':'fail');
  if(win){outcome(true);return}state('fright');$('fright').hidden=false;
  const placeholder=()=>{if(phase!=='fright')return;$('failureVideo').style.display='none';$('face').style.display='';clearTimeout(frightTimer);frightTimer=setTimeout(()=>outcome(false),1450)};
  if(!MEDIA.failureVideo){placeholder();return}
  const v=$('failureVideo');v.muted=!audioGame.enabled;v.currentTime=0;v.style.display='block';$('face').style.display='none';
  v.onended=()=>{if(phase==='fright')outcome(false)};v.onerror=placeholder;v.play().catch(placeholder);
}
const junctionDuration=1120;
function startTurn(dir,now){turn={dir,t:now};state('turn');keys.clear();gait=0;audioGame.setWalking(false)}
function updateTurn(now){
  const progress=Math.min(1,Math.max(0,(now-turn.t)/junctionDuration));
  const dip=Math.sin(progress*2*Math.PI);
  // Fade the composite camera output, including its graphics and indicator lights.
  $('viewport').style.setProperty('--signal-loss',String((progress<.5?.61:.82)*dip*dip));
  if(now>=turn.t+junctionDuration*.75){player.dir=turn.dir;player.yaw=0}
  if(now>=turn.t+junctionDuration){turn=null;$('viewport').style.removeProperty('--signal-loss');state('playing')}
}
function tryMove(axis,dist){let x=player.x+(axis==='x'?dist:0),z=player.z+(axis==='z'?dist:0);if(!Maze.blocked(x,z)){player.x=x;player.z=z;return true}return false}
function checkSide(axis,before,after,sign){
  if(before===after)return false;const shift=sign*.44,t=Maze.tile;
  const a=Math.floor((before-shift)/t),b=Math.floor((after-shift)/t);if(a===b)return false;
  const line=Math.max(a,b),i=Math.floor((axis==='x'?player.z:player.x)/t);
  return !Maze.walls.has([axis==='x'?'v':'h',line,i].join('/'));
}
function checkIllusions(ax,az,bx,bz,now){
  for(let i=0;i<illusionZones.length;i++){
    const zone=illusionZones[i];if(used.has(i)||!entersStrip(ax,az,bx,bz,zone))continue;
    const kind=zone[4];used.add(i);illusion=spawnIllusion(player,kind,now);
    $('cueNotice').textContent={arrow:'身后亮起了一块指示牌',item:'身后有什么东西',exit:'身后出现了出口标记'}[kind];
    $('cueNotice').hidden=false;audioGame.cue('illusion');
  }
}
const walkSpeed=1.00;
const turnRate=Math.PI/3,turnLimit=Math.PI/2;
function updatePlayer(dt,now){
  const steering=Number(keys.has('KeyA'))-Number(keys.has('KeyD'));
  player.yaw=Math.max(-turnLimit,Math.min(turnLimit,player.yaw+steering*turnRate*dt));
  const x=player.x,z=player.z;
  if(keys.has('KeyW')){
    const [fx,fz]=Maze.facing(player.dir,player.yaw),step=dt*walkSpeed;
    if(Math.abs(fx)>1e-8&&tryMove('x',fx*step))checkIllusions(x,z,player.x,z,now);
    if(Math.abs(fz)>1e-8&&tryMove('z',fz*step))checkIllusions(player.x,z,player.x,player.z,now);
    // Detect the actual crossing in the road's frame, even on a diagonal approach.
    const [roadX,roadZ]=Maze.headings[player.dir],axis=roadZ?'x':'z';
    const before=roadZ?x:z,sign=Math.sign(player[axis]-before);
    if(sign&&checkSide(axis,before,player[axis],sign)){
      const right=sign*(roadZ?-roadZ:roadX)>0;
      startTurn((player.dir+(right?1:3))%4,now);return;
    }
  }
  const distance=Math.hypot(player.x-x,player.z-z);
  audioGame.setWalking(distance>0);
  gait=distance>0?gait+distance*4.66:0;
  if(Math.hypot(player.x-38,player.z-38)<1.3)finish(true);
}
function frame(now){
  frameRequest=0;
  if(phase!=='playing'&&phase!=='turn')return;
  let dt=Math.min(.24,Math.max(0,(now-lastFrame)/1000));lastFrame=now;
  if(phase==='playing'||phase==='turn'){elapsed=now-began;showTime()}
  if(phase==='playing'){
    while(dt>0&&phase==='playing'){const step=Math.min(dt,1/60);updatePlayer(step,now);dt-=step}
  }else if(phase==='turn')updateTurn(now);
  if(illusion){
    illusion.alpha=Math.min(1,(illusion.end-now)/650);
    illusion.look=Math.max(0,Math.min(1,(now-illusion.start)/220,illusion.alpha));
    $('cueNotice').hidden=now-illusion.start>2800;
    if(illusion.alpha<=0)illusion=null;
  }
  if(phase==='playing'||phase==='turn'){
    renderer.renderIfChanged(player,Math.sin(gait),now/1000,illusion);
    frameRequest=requestAnimationFrame(frame);
  }
}
function drawFace(){const g=$('face').getContext('2d');const grad=g.createRadialGradient(219,160,6,210,193,149);grad.addColorStop(0,'#b7b09a');grad.addColorStop(.6,'#737367');grad.addColorStop(1,'#111410');
  g.fillStyle=grad;g.beginPath();g.moveTo(115,98);g.bezierCurveTo(124,6,302,3,307,112);g.bezierCurveTo(324,210,268,336,211,350);g.bezierCurveTo(155,330,98,213,115,98);g.fill();
  for(const [x,y,r,h,rot] of [[165,156,35,17,.17],[254,157,36,18,-.18],[207,221,15,7,0],[211,277,18,34,.05]]){g.save();g.translate(x,y);g.rotate(rot);const a=g.createRadialGradient(0,0,3,0,0,r*1.55);a.addColorStop(0,'#050604');a.addColorStop(.57,'#161712');a.addColorStop(1,'#72726800');g.scale(1,h/r);g.fillStyle=a;g.beginPath();g.arc(0,0,r*1.55,0,7);g.fill();g.restore()}
}
window.addEventListener('keydown',e=>{if(!['KeyW','KeyA','KeyS','KeyD'].includes(e.code)||e.ctrlKey||e.metaKey||e.altKey)return;
  if(phase==='playing'||phase==='turn')e.preventDefault();if(phase!=='playing'||e.repeat)return;if(e.code==='KeyS'){finish(false);return}keys.add(e.code)});
window.addEventListener('keyup',e=>{keys.delete(e.code);if(e.code==='KeyW')audioGame.setWalking(false)});
function releaseControls(){keys.clear();audioGame.setWalking(false)}
window.addEventListener('blur',releaseControls);document.addEventListener('visibilitychange',()=>{if(document.hidden)releaseControls()});
$('start').onclick=$('restart').onclick=begin;
$('sound').onclick=()=>{const enabled=audioGame.toggle();$('sound').setAttribute('aria-pressed',String(enabled));$('sound').setAttribute('aria-label',enabled?'关闭声音':'开启声音');$('sound').querySelector('use').setAttribute('href',enabled?'#audio':'#mute');$('sound').querySelector('span').textContent=enabled?'声音开启':'声音关闭';$('failureVideo').muted=!enabled};
$('fullscreen').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()}catch{}};if(!document.fullscreenEnabled)$('fullscreen').hidden=true;
$('failureVideo').src=MEDIA.failureVideo;
document.querySelectorAll('#credits a').forEach(link=>{link.target='_blank';link.rel='noopener noreferrer'});
Maze.drawMap($('map'));drawFace();
try{
  renderer=new MazeRenderer($('scene'));
  // Submit the entrance pose once while the cover is up to warm the first draw.
  renderer.render(player,0,performance.now()/1000,null);
}catch(err){console.error(err);$('error').hidden=false;$('start').disabled=true}

