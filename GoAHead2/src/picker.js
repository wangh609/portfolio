"use strict";
// The preview and gameplay share the same cached voxel meshes.
function createPicker(){
  const choices=[4,3],angles=[.32,-.32];
  let active=0;
  const cards=[0,1].map(i=>document.getElementById('card'+i));
  const tiles=[];
  function update(){
    for(const i of [0,1]){
      const index=choices[i],card=cards[i];
      card.classList.toggle('active',i===active);
      card.querySelector('.avatar').setAttribute('aria-pressed',String(i===active));
      card.querySelector('.species').textContent=Animals.names[index];
      card.querySelector('.latin').textContent=Animals.english[index];
      const canvas=card.querySelector('canvas');
      if(canvas.dataset.pose!==index+'/'+angles[i]){
        renderers[i].portrait(canvas,index,i,angles[i]);
        canvas.dataset.pose=index+'/'+angles[i];
      }
    }
    tiles.forEach((tile,j)=>{
      tile.classList.toggle('chosen1',choices[0]===j);
      tile.classList.toggle('chosen2',choices[1]===j);
      tile.setAttribute('aria-pressed',String(choices[active]===j));
      tile.setAttribute('aria-label','为 P'+(active+1)+' 选择'+Animals.names[j]);
    });
    const who=$('choosing');
    who.textContent='P'+(active+1);who.className='p'+(active+1);
  }
  function select(id,index){
    active=id;choices[id]=(index+Animals.names.length)%Animals.names.length;
    angles[id]=id===0?.32:-.32;
    update();
  }
  function cycle(id,delta){select(id,choices[id]+delta)}
  function open(){
    if(!['ready','won','lost'].includes(phase)||renderers.length!==2)return;
    state('choose');active=0;
    elapsed=0;showTime();
    $('credits').hidden=$('outcome').hidden=true;
    $('picker').hidden=false;
    if(!tiles.length){
      Animals.names.forEach((name,index)=>{
        const tile=document.createElement('button');
        tile.className='animalTile';
        tile.innerHTML='<canvas width="120" height="120"></canvas><span>'+name+'</span><b class="mark1">P1</b><b class="mark2">P2</b>';
        renderers[0].portrait(tile.querySelector('canvas'),index,0,0,true);
        tile.onclick=()=>select(active,index);
        tiles.push(tile);$('roster').append(tile);
      });
    }
    update();$('enterMaze').focus({preventScroll:true});
  }
  for(const [id,card] of cards.entries()){
    card.querySelector('.avatar').onclick=()=>{active=id;update()};
    card.querySelector('.prev').onclick=()=>cycle(id,-1);
    card.querySelector('.next').onclick=()=>cycle(id,1);
    card.querySelector('.rotate').onclick=()=>{
      active=id;angles[id]+=Math.PI/2;update();
    };
  }
  $('start').onclick=$('reselect').onclick=open;
  $('enterMaze').onclick=begin;
  function back(){
    $('picker').hidden=true;state('ready');$('start').focus({preventScroll:true});
  }
  $('back').onclick=back;
  window.addEventListener('keydown',e=>{
    if(phase!=='choose'||e.ctrlKey||e.altKey||e.metaKey)return;
    const action={KeyA:[0,-1],KeyD:[0,1],ArrowLeft:[1,-1],ArrowRight:[1,1]}[e.code];
    if(action){e.preventDefault();if(!e.repeat)cycle(...action)}
    if(e.code==='Escape')back();
  });
  return {pair:()=>Maze.starts.map((start,i)=>makePlayer(start,i,choices[i]))};
}

