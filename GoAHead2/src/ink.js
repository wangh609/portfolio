'use strict';
// A stable set of brush chips, separate from the gameplay random stream.
// Directions are fixed in world space. Only each chip's face turns to the camera.
const inkBurst=(()=>{
  const TAU=Math.PI*2;
  const black=[.019,.013,.045],paper=[1,.96,.80],red=[1,.19,.105];
  const scarves=[[1,.60,.16],[.21,1,.91]];
  const chips=Array.from({length:90},(_,i)=>{
    const angle=i*2.39996,r=.15+.85*((i*31)%89)/89;
    return {dx:Math.sin(angle)*r,dz:Math.cos(angle)*r,height:.22+(i*23%37)/24,
      lift:.84+(i*17%47)/19,spin:(i%2?-1:1)*(2+i%6),size:.025+.010*(i%6),
      delay:(i%9)*.012,life:.56+.33*(i%8)/7};
  });
  return function inkBurst(event,age,fx,fz){
    const ink=[],accent=event.caught?red:scarves[event.id];
    const strength=event.caught?1:.72;
    // Keep the same ink stroke and chip motion, anchored to the vanished body.
    const height=event.ground?.45:1.04;
    const vertex=(x,y,z,color,alpha)=>{
      ink.push(x,y,z,0,1,0,...color,12,0,alpha*strength);
    };
    // Broken, tapered brush loops sweep up from the vanished animal.
    for(let j=0;j<3;j++){
      const a=(age-j*.047)/.53;
      if(a<0||a>=1)continue;
      const r=.28+(1-(1-a)**3)*(.79-j*.09);
      const opacity=(1-a*a)*.96;
      for(let layer=0;layer<2;layer++){
        const color=layer===0?black:j===0?accent:paper;
        let prev;
        for(let k=0;k<=23;k++){
          const u=k/23,angle=TAU*(j/3+u*.296+a*.39);
          const x=Math.sin(angle),y=Math.cos(angle);
          const w=(.052+.048*(1-layer))*Math.sin(u*Math.PI)**.68*(1.4-u);
          const radius=r+.012*Math.sin(11*k+j)+layer*.023;
          const edge=sign=>{
            const d=radius+sign*w;
            return [event.x+fz*x*d,height+y*d*.9+x*.20+.79*a,event.z-fx*x*d];
          };
          const next=[edge(-1),edge(1)];
          if(prev)for(const v of [prev[0],prev[1],next[0],next[0],prev[1],next[1]])vertex(...v,color,opacity);
          prev=next;
        }
      }
    }
    chips.forEach((c,i)=>{
      const a=(age-c.delay)/c.life;
      if(a<0||a>=1)return;
      const drift=(.18+1.26*(1-(1-a)**3))*strength;
      const x=event.x+drift*c.dx,z=event.z+drift*c.dz;
      const y=c.height*(event.ground?.48:1)+c.lift*a-1.22*a*a;
      const size=c.size*(1-.68*a),theta=i+c.spin*a;
      const sn=Math.sin(theta)*size,cs=Math.cos(theta)*size;
      const color=i%4===0?paper:i%4===1?black:i%4===2?accent:scarves[event.id];
      const alpha=Math.min(1,(1-a)*3);
      function tip(u,v){
        const dx=cs*u-sn*v;
        vertex(x+fz*dx,y+sn*u+cs*v,z-fx*dx,color,alpha);
      }
      tip(-1,0);tip(.1,.72);tip(1.45,-.06);
      tip(-1,0);tip(.05,-.57);tip(1.45,-.06);
    });
    return new Float32Array(ink);
  };
})();
