"use strict";
const MEDIA = {failureVideo:"assets/video/failure.mp4",bgm:"assets/audio/BGM.mp3",illusion:"assets/audio/幻觉音效.mp3",steps:"assets/audio/脚步声.mp3",pop:"assets/audio/弹出.mp3"};
const $=id=>document.getElementById(id);
class GameAudio{
  constructor(){
    this.enabled=true;this.ctx=null;this.master=null;
    this.bgm=new Audio(MEDIA.bgm);this.bgm.loop=true;this.bgm.preload='auto';
    this.illusion=new Audio(MEDIA.illusion);this.illusion.preload='auto';this.illusion.volume=.58;
    this.steps=new Audio(MEDIA.steps);this.steps.loop=true;this.steps.preload='auto';this.steps.volume=.46;
    // Independent voices let both players trigger the short sample together.
    this.pops=Array.from({length:4},()=>{
      const sound=new Audio(MEDIA.pop);
      sound.preload='auto';sound.volume=.46;
      return sound;
    });
    this.nextPop=0;
    this.walking=false;
  }
  init(){
    const Audio=window.AudioContext||window.webkitAudioContext;if(!Audio)return;
    if(!this.ctx){this.ctx=new Audio();let c=this.ctx;this.master=c.createGain();this.master.gain.value=this.enabled?.26:0;this.master.connect(c.destination);
    }if(this.ctx.state==='suspended')this.ctx.resume().catch(()=>{});
  }
  playPop(){
    if(!this.enabled)return;
    const sound=this.pops[this.nextPop];
    this.nextPop=(this.nextPop+1)%this.pops.length;
    sound.currentTime=0;
    sound.play().catch(e=>{if(e.name!=='AbortError')console.warn('Blocker audio',e)});
  }
  stopPops(){
    for(const sound of this.pops)sound.pause();
  }
  ambience(on){
    this.stopPops();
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
  toggle(){
    this.enabled=!this.enabled;
    if(!this.enabled)this.stopPops();
    this.init();
    this.steps.muted=this.bgm.muted=this.illusion.muted=!this.enabled;
    if(this.master)this.master.gain.setTargetAtTime(this.enabled?.26:0,this.ctx.currentTime,.035);
    return this.enabled;
  }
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
const audioGame=new GameAudio(),renderers=[];
const sharedMap=$('sharedMap');
let mapPose='';
const panels=[0,1].map(i=>({
  view:$('view'+i),notice:$('notice'+i),
  blind:$('blind'+i),marks:$('marks'+i),fooled:$('fooled'+i),lamp:$('lamp'+i),
  controls:$('controls'+i),signal:$('signal'+i)
}));
let phase='ready',began=0,elapsed=0,lastFrame=0,frightTimer=0,frameRequest=0;
const picker=createPicker();
let players=picker.pair(),battery=makeBattery();
function state(s){phase=s;document.body.dataset.phase=s}
function asTime(ms){
  const d=Math.floor(Math.max(ms,0)/100);
  return String(Math.floor(d/600)).padStart(2,'0')+':'+String(Math.floor(d/10)%60).padStart(2,'0')+'.'+d%10;
}
function showTime(){
  const text=asTime(elapsed);
  if($('time').textContent!==text)$('time').textContent=text;
}
function begin(){
  if(renderers.length!==2||!['choose','won','lost'].includes(phase))return;
  clearTimeout(frightTimer);
  const v=$('failureVideo');v.onended=v.onerror=null;v.pause();v.style.display='none';
  $('face').style.display='';$('outcome').hidden=true;$('credits').hidden=true;$('fright').hidden=true;
  $('picker').hidden=true;
  players=picker.pair();battery=makeBattery();
  for(const p of players){
    $('tag'+p.id).textContent=Animals.names[p.animal];
  }
  elapsed=0;showTime();began=lastFrame=performance.now();state('playing');document.activeElement?.blur();
  drawViews(began);
  if(!frameRequest)frameRequest=requestAnimationFrame(frame);
  audioGame.ambience(true);
}
function outcome(result,culprit){
  state(result?'won':'lost');$('fright').hidden=true;$('outcome').hidden=false;$('credits').hidden=!result;
  $('outcomeLabel').textContent=(result?'会合成功':'双人出局')+'  /  '+asTime(elapsed);
  if(result){
    const {scores,winner}=result;
    $('outcomeTitle').textContent=winner===null?'两人平手。':'P'+(winner+1)+' 获胜！';
    $('outcomeText').textContent='距各自起点　P1  '+scores[0].toFixed(2)+' m　·　P2  '+scores[1].toFixed(2)+' m';
  }else{
    $('outcomeTitle').textContent='P'+(culprit+1)+' 回头了。';
    $('outcomeText').textContent='一个人回头，两个人都出不去。';
  }
  $('restart').focus({preventScroll:true});
}
function finish(result,culprit){
  if(phase!=='playing')return;
  elapsed=performance.now()-began;showTime();releaseControls();
  audioGame.ambience(false);audioGame.cue(result?'win':'fail');
  if(result){outcome(result);return}
  $('culprit').textContent=culprit===0?'P1 按了 S':'P2 按了 ↓';
  state('fright');$('fright').hidden=false;
  const v=$('failureVideo');
  const placeholder=()=>{
    if(phase!=='fright')return;
    v.pause();v.style.display='none';$('face').style.display='';
    clearTimeout(frightTimer);frightTimer=setTimeout(()=>outcome(null,culprit),1450);
  };
  v.muted=!audioGame.enabled;v.currentTime=0;v.style.display='block';$('face').style.display='none';
  v.onended=()=>{if(phase==='fright')outcome(null,culprit)};
  v.onerror=placeholder;v.play().catch(placeholder);
}
function checkIllusions(p,ax,az,bx,bz,now){
  for(let i=0;i<illusionZones.length;i++){
    const zone=illusionZones[i];
    if(p.used.has(i)||!entersStrip(ax,az,bx,bz,zone))continue;
    const kind=zone[4];p.used.add(i);p.illusion=spawnIllusion(p,kind,now);
    p.noticeType='illusion';
    p.notice={arrow:'身后亮起了一盏指示灯',item:'身后有什么东西',exit:'身后出现了出口标记'}[kind];
    p.noticeUntil=now+2800;audioGame.cue('illusion');
  }
}
function setLabel(element,text){
  if(element.textContent!==text)element.textContent=text;
}
function drawPower(){
  const n=players.filter(p=>p.lamp).length;
  const pct=Math.ceil(battery.charge);
  const status=battery.locked?'回充至 20% 解锁':!n?(pct===100?'双灯已关':'正在回充'):n===2?'双灯开启':'单灯开启';
  setLabel($('percent'),pct+'%');
  setLabel($('powerState'),status);
  $('battery').classList.toggle('low',battery.charge<=20);
  $('battery').classList.toggle('charging',n===0);
  $('charge').style.width=pct+'%';
  $('battery').setAttribute('aria-label','共享电量 '+pct+'% '+status);
}
function drawStats(p,panel){
  const {blind,marks,fooled}=p.stats;
  setLabel(panel.blind,blind.toFixed(1));setLabel(panel.marks,String(marks));setLabel(panel.fooled,String(fooled));
  panel.lamp.classList.toggle('on',p.lamp);
  setLabel(panel.lamp,p.lamp?'灯亮':battery.locked?'充电':'灯灭');
}
function drawViews(now){
  drawPower();
  const hidden=players.map(p=>hiddenMarker(p,players[1-p.id]));
  // Update both arrows in one pass, including when only visibility changes.
  const pose=players.map(p=>hidden[p.id]?'-':[p.x,p.z,p.dir,p.yaw].join('/')).join('|');
  if(mapPose!==pose){
    Maze.drawMap(sharedMap,players,hidden);
    sharedMap.setAttribute('aria-label',hidden.map((hide,i)=>'P'+(i+1)+(hide?' 定位箭头已隐藏':' 的位置与朝向')).join('，'));
    mapPose=pose;
  }
  for(const p of players){
    const panel=panels[p.id],other=players[1-p.id];
    const dark=interfered(p,other),hideArrow=hidden[p.id];
    drawStats(p,panel);
    panel.view.classList.toggle('dark',dark);
    const signal=[dark?'视野受阻':p.keys.has(p.control.front)?'正面视角':'',hideArrow?'定位丢失':'',p.obstructed?'动物挡路':''].filter(Boolean).join(' · ');
    if(panel.signal.textContent!==signal)panel.signal.textContent=signal;
    const msg=now<p.noticeUntil?p.notice:'';
    if(panel.notice.textContent!==msg){
      panel.notice.textContent=msg;
      panel.notice.classList.toggle('mistake',p.noticeType==='mistake');
    }
    panel.notice.hidden=!msg;
    for(const k of panel.controls.querySelectorAll('kbd'))k.classList.toggle('pressed',k.dataset.code===p.control.lamp?p.lamp:p.keys.has(k.dataset.code));
    if(p.illusion){
      const i=p.illusion;i.alpha=Math.min(1,(i.end-now)/650);
      i.look=Math.max(0,Math.min(1,(now-i.start)/220,i.alpha));
      if(i.alpha<=0)p.illusion=null;
    }
    renderers[p.id].renderIfChanged(p,now/1000,other,dark);
  }
}
// Step immediately before input changes as well as on display frames.
function simulate(now){
  if(phase!=='playing'||now<=lastFrame)return;
  const seconds=(now-lastFrame)/1000;
  let dt=Math.min(.24,seconds);lastFrame=now;
  if(document.hidden)return;
  updateBattery(battery,players,seconds);
  for(const p of players)if(interfered(players[1-p.id],p))p.stats.blind+=seconds;
  elapsed=now-began;showTime();
  while(dt>0){
    const step=Math.min(dt,1/60);
    for(const p of players)advance(p,step,now-(dt-step)*1000);
    const result=meeting(...players);
    if(result){finish(result);return}
    for(const p of players){
      if(updateDecoy(p,players[1-p.id],step,now))audioGame.cue('illusion');
    }
    dt-=step;
  }
}
function frame(now){
  frameRequest=0;
  now=Math.max(now,lastFrame);
  simulate(now);
  if(phase!=='playing')return;
  audioGame.setWalking(players.some(p=>p.gait>0));
  drawViews(now);
  frameRequest=requestAnimationFrame(frame);
}
function drawFace(){const g=$('face').getContext('2d');const grad=g.createRadialGradient(219,160,6,210,193,149);grad.addColorStop(0,'#b7b09a');grad.addColorStop(.6,'#737367');grad.addColorStop(1,'#111410');
  g.fillStyle=grad;g.beginPath();g.moveTo(115,98);g.bezierCurveTo(124,6,302,3,307,112);g.bezierCurveTo(324,210,268,336,211,350);g.bezierCurveTo(155,330,98,213,115,98);g.fill();
  for(const [x,y,r,h,rot] of [[165,156,35,17,.17],[254,157,36,18,-.18],[207,221,15,7,0],[211,277,18,34,.05]]){g.save();g.translate(x,y);g.rotate(rot);const a=g.createRadialGradient(0,0,3,0,0,r*1.55);a.addColorStop(0,'#050604');a.addColorStop(.57,'#161712');a.addColorStop(1,'#72726800');g.scale(1,h/r);g.fillStyle=a;g.beginPath();g.arc(0,0,r*1.55,0,7);g.fill();g.restore()}
}
window.addEventListener('keydown',e=>{
  if(phase!=='playing'||e.ctrlKey||e.metaKey||e.altKey)return;
  const p=players.find(p=>[p.control.left,p.control.right,p.control.forward,p.control.lamp,p.control.front,p.control.fail].includes(e.code));
  if(!p)return;
  e.preventDefault();
  if(e.repeat)return;
  if(e.code===p.control.fail){finish(null,p.id);return}
  const now=performance.now();
  simulate(now);
  if(phase!=='playing')return;
  if(e.code===p.control.lamp){p.combo='';toggleLamp(p,battery);return}
  const spawned=pressControl(p,players[1-p.id],e.code,now);
  if(spawned)audioGame.playPop();
});
window.addEventListener('keyup',e=>{
  if(players.some(p=>p.keys.has(e.code)))simulate(performance.now());
  for(const p of players)releaseControl(p,e.code);
  if(!players.some(p=>p.keys.has(p.control.forward)))audioGame.setWalking(false);
});
function releaseControls(){
  for(const p of players){p.keys.clear();p.combo='';p.gait=0;p.obstructed=false}
  audioGame.setWalking(false);
}
window.addEventListener('blur',()=>{simulate(performance.now());releaseControls()});
document.addEventListener('visibilitychange',()=>{
  lastFrame=performance.now();
  if(document.hidden)releaseControls();
});
$('restart').onclick=begin;
$('how').onclick=()=>$('manual').showModal();
$('sound').onclick=()=>{const enabled=audioGame.toggle();$('sound').setAttribute('aria-pressed',String(enabled));$('sound').setAttribute('aria-label',enabled?'关闭声音':'开启声音');$('sound').querySelector('use').setAttribute('href',enabled?'#audio':'#mute');$('sound').querySelector('span').textContent=enabled?'声音开启':'声音关闭';$('failureVideo').muted=!enabled};
$('fullscreen').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()}catch{}};if(!document.fullscreenEnabled)$('fullscreen').hidden=true;
$('failureVideo').src=MEDIA.failureVideo;
document.querySelectorAll('#credits a').forEach(link=>{link.target='_blank';link.rel='noopener noreferrer'});
drawFace();
try{
  const geometry=MazeRenderer.buildWorld();
  for(let i=0;i<2;i++)renderers.push(new MazeRenderer($('scene'+i),geometry));
  drawViews(performance.now());
}catch(err){console.error(err);$('error').hidden=false;$('start').disabled=true}
