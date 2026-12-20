"use strict";
// The face patterns run from the bridge of the nose out to one cheek.
// Each row describes a cross-section of the head, not a texture on a plane.
const Animals=(()=>{
  const species=[
    // name, English name, coat, mask, light fur, muzzle, ear lining, tail
    ['蜜獾','Honey badger','433740','292431','ffefdd','846262','251b24','short'],
    ['果子狸','Masked palm civet','bd9680','392a37','fff4e7','57404a','861f30','long'],
    ['臭鼬','Striped skunk','342e40','201c2b','fff9ef','775055','1c1722','plume'],
    ['浣熊','Raccoon','92756e','392935','fff1de','fff4df','e1aea2','rings'],
    ['小熊猫','Red panda','eb6519','382531','fff2d5','fff6e7','ac4922','fire'],
    ['貉','Raccoon dog','ce8952','4b2925','ffe0a9','ffe8c6','66351f','brush'],
    ['狗獾','European badger','39313e','241d2c','fffbef','fffbf3','d89896','tuft'],
    ['美洲獾','American badger','dfa473','543534','fff1d8','694748','ebad78','sand'],
    ['猪獾','Hog badger','6b3527','3c201e','ffe3af','ffe4b7','4b241d','brown']
  ];
  // c = coat, d = dark fur, w = light fur, m = muzzle.
  const masks=[
    ['wwwwwwwwwww','wwwwwwwwwww','wwwwwwwwwww','wwwwwwwwwww','wwwwwwccwww','wwwwccccccc','ccccccccccc','ccccccccccd','ccccccccccd','ccccccccccd','mmmmccccccd','mmmmmcccccd','mmmmmccccdd','mmmmmcccddd','mmmmccddddd','cccccdddddd'],
    ['wwddddddddd','wwddddddddd','wwdddddwwcc','wwdddcwwwcc','wwddcwwccww','wwddwwccwww','wwdcwccwwdd','wwddddwwddd','wwdddddwwdd','wwdddddwwdd','wwddddwwwdd','wwdddwwdddd','mmddddddccc','mmmddddcccc','mmmdddccccc','mmmcccccccc'],
    ['wwwwwwwwwww','wwwwwwwwwww','wwwwwwwwwww','wwwwwwwwwww','wwccccccccc','wwccccccccc','wwccccccccc','wwccccccccc','wwccccccccc','wwccccccccc','wmmcccccccd','mmmmccccccd','mmmmccccccd','mmmmccccddd','mmmmccddddd','mmmdddddddd'],
    ['ccccccccccc','ccccccccccc','ccccccccccc','ccccccccccc','ccwwccccccc','ccwwwwccccc','ccddwwwwccc','ccddddwwwwc','cdddddddwww','cddddddddww','mmddddddddw','mmmdddddddc','mmmmddddddc','mmmmdddddcc','mmmmdddcccc','mmmcccccccc'],
    ['ccccccccccc','ccccccccccc','ccccccccccc','ccccccccccc','ccccccccccc','cccwwcccccc','cccwwwccccc','cccwwcccwwc','cccccccwwwc','mmcccccwwwc','mmmcccccwwc','mmmmcccccww','mmmmmccccww','mmmmmccwwwc','mmmmccccccc','mmmcccccccc'],
    ['ccddccccccc','ccddccccccc','ccdcccccccc','ccccccccccc','cccwwwwcccc','ccwwwwwwwcc','ccwwddddwwc','ccdddddddww','ccddddddddw','ccddddddddw','mmddddddddw','mmmdddddddw','mmmmddddddw','mmmmddddccc','mmmmdddcccc','mmmddcccccc'],
    ['wwwdddddddd','wwwdddddddd','wwwdddddddd','wwwdddddddd','wwwdddddddw','wwwddddddww','wwwdddddwww','wwwdddddwww','wwwddddwwww','wwwddddwwww','wwwdddwwwww','wwwdddwwwwc','wwwwwddwwcc','wwwwddddccc','wwwwdddcccc','wwwdddddddd'],
    ['wdddddddddd','wdddddddddd','wdddddddwwc','wddddddwwwc','wddddddwwcc','wddddwwddwc','wdddwwwddww','wddddwwddww','wddddwwddww','wddddwwddww','mmmddwwddww','mmmmwwddwww','mmmmwddwwwc','mmmmddwwccc','mmmmwwccccc','wwwcccccccc'],
    ['wwccccccccc','wwccccccccc','wwccccccccc','wwwcccccccc','wwwcccccccc','wwwccccccww','wwwcccccwww','wwwccccwwww','wwwcccwwwww','wwwcccwwwcc','wwwccwwwddw','wwwwwwwddww','wwwwwwddwww','wwwwdddwwcc','wwwwwwccccc','wwwcccccccc']
  ];
  const unit=.039, cache=[], bounds=[];
  function rgb(hex){return [0,2,4].map(i=>parseInt(hex.slice(i,i+2),16)/255)}
  function build(index,form){
    const strong=form==='strong',cat=form==='tiny';
    const voxel=cat?.012:unit;
    const [,,coat,mask,light,muzzle,inner,tail]=species[index];
    const colors={c:coat,d:mask,w:light,m:muzzle,i:inner,b:'140f1a',e:'090712',g:'ffffff',
      p:'ff7892',n:'a91744',k:'32212a',t:'f5ad54',l:'ffefb3',a:'56545a',s:'ffffff',r:'976047',h:'ffca67',o:'754132'};
    // Each fighter has a distinct warm/cool coat split and flank markings.
    colors.f=['857176','c68867','605474','ac8270','eb7027','dc9b57','746473','de9a65','a25331'][index];
    colors.j=['615061','85584f','403652','745060','ae3619','a95b2d','464153','a96548','763421'][index];
    if(cat)Object.assign(colors,{c:'eab875',d:'bc804c',w:'ffe8bc',i:'d59a61',m:'754337',t:'996937',e:'201715',p:'e19680'});
    const palette=Object.fromEntries(Object.entries(colors).map(([k,v])=>[k,rgb(v)]));
    const map=new Map(),key=(x,y,z)=>x+32+y*64+(z+32)*4096;
    function put(x,y,z,c,part=0){map.set(key(x,y,z),{x,y,z,c,part})}
    function block(x,y,z,rx,ry,rz,c,part=0){
      for(let i=x-rx;i<=x+rx;i++)for(let j=y-ry;j<=y+ry;j++)
        for(let k=z-rz;k<=z+rz;k++)put(i,j,k,c,part);
    }
    function oval(x,y,z,rx,ry,rz,c,part=0){
      for(let i=-rx;i<=rx;i++)for(let j=-ry;j<=ry;j++)for(let k=-rz;k<=rz;k++)
        if((i/rx)**2+(j/ry)**2+(k/rz)**2<=1.06)put(x+i,y+j,z+k,c,part);
    }
    if(cat){
      // Round golden tabby. Fold the ears into the silhouette of the head.
      for(const side of [-1,1]){
        block(side*3,2,1,2,2,2,'w',side);
        block(side*3,1,3,2,1,1,'w',side);
      }
      oval(0,8,0,7,6,6,'c');
      oval(0,8,4,5,5,3,'w');
      for(let i=0;i<12;i++)oval(i-1,6+Math.round(i*i/18),-6-Math.min(i,4),2,2,2,i>8?'w':i%4<2?'d':'c',2);
      block(0,12,0,7,1,6,'s');
      block(-6,10,-5,2,1,2,'s');
      oval(0,22,0,13,11,10,'c');
      for(let y=15;y<=32;y++)for(let x=-13;x<=13;x++)for(let z=-10;z<=10;z++){
        const v=map.get(key(x,y,z));
        if(!v||v.c!=='c')continue;
        if(y<18||z>5&&y<21&&Math.abs(x)<7)v.c='w';
        else if(y>27&&Math.abs(x)<=5&&Math.abs(x)%4<2&&y>27+Math.abs(x)%4)v.c='d';
        else if(Math.abs(x)>8&&(y===21||y===24)&&z<7)v.c='d';
      }
      for(const side of [-1,1]){
        oval(side*10,27,-2,3,2,3,'i');
        oval(side*9,28,-1,3,2,2,'c');
        oval(side*5,25,8,3,3,2,'t');
        oval(side*5,25,10,2,2,1,'e');
        put(side*5-1,26,11,'g');
        oval(side*3,19,9,4,3,3,'w');
        // The lifted corners of the mouth and two fans of whiskers.
        for(let i=1;i<=5;i++)put(side*i,i===1||i===5?18:17,12,'m');
        for(let i=0;i<8;i++){
          put(side*(6+i),19-Math.floor(i/5),10,'w');
          put(side*(6+i),18-Math.floor(i/3),9,'w');
        }
      }
      block(0,21,12,1,0,0,'p');put(0,20,12,'p');
      put(0,19,12,'m');
    }else{
      // Wide cheekbones, tapered jaw, and a rounded back of the skull.
      const widths=[5,7,8,9,9,10,10,10,10,10,10,10,9,8,7,5];
      const depths=[3,5,6,6,7,7,7,7,7,7,7,7,6,6,5,4];
      for(let row=0;row<16;row++){
        const y=36-row,hw=widths[row]-(index===1||index===8?1:0);
        for(let x=-hw;x<=hw;x++){
          const a=Math.abs(x),edge=hw-a;
          const depth=depths[row]-([3,2,1,1][edge]??0);
          for(let z=-depth;z<=depth;z++){
            let fur='c';
            if(index===0)fur=row<5||(z<0&&row<9)?'w':'c';
            if(index===1)fur=a<2?'w':a<=5?'d':'c';
            if(index===2)fur=row<4||a>=2&&a<=4?'w':'c';
            if(index===3&&row>=11)fur='d';
            if(index===4&&row>9&&a>=7)fur='w';
            if(index===4&&z<0&&row<3&&a>=3&&a<=4)fur='t';
            if(index===3&&z<0&&a>5&&row>=6&&row<9)fur='w';
            if(index===5&&row<5&&a<2)fur='d';
            if(index===6)fur=a<3||a>7&&row<11?'w':'c';
            if(index===7)fur=a===0?'w':a<5?'d':a<7?'w':'c';
            if(index===8)fur=a<2?'w':'c';
            if(z>=2)fur=masks[index][row][a];
            put(x,y,z,fur);
          }
        }
      }
      for(const sign of [-1,1]){
        // Smaller fold ears for honey badger and skunk. Civet ears stand tall.
        const small=index===0||index===2;
        const base=small?30:33;
        const ear=small?['www','wwwww','wiiiw','wiiiw','wiiiw','www']:
          ['wwww','wwwwww','wwiiwww','wiiiiww','wibbiww','wibbiww','wwiiiww','wwwwww'];
        for(let j=0;j<ear.length;j++){
          const line=ear[j],cy=base+ear.length-1-j;
          for(let i=0;i<line.length;i++){
            const x=sign*((small?9:8)+i-Math.floor(line.length/2)+(index===1&&j<3?1:0));
            const rim=small||index===1?'d':index===5||index===8?'c':'w';
            const c=line[i]==='w'?rim:line[i];
            for(let z=-3;z<=2;z++){
              const back=index===4||index===3?'c':index===6?'d':rim;
              put(x,cy,z,z===2?c:z<0&&i>0&&i<line.length-1&&j>0?back:rim);
            }
          }
        }
        const ex=sign*(index===4?3:4);
        // Rounded eyes with a shared catchlight and a warm reflected lower edge.
        for(let i=0;i<3;i++)for(let j=0;j<4;j++){
          if(i===2&&(j===0||j===3))continue;
          put(ex+sign*i,27+j,8,j===0?'o':'e');
        }
        put(ex+(sign>0?0:-1),29,8,'g');
        put(ex+(sign>0?1:0),28,8,'r');
      }
      const snout=index===1||index===8||index===6;
      for(let z=7;z<=(snout?11:10);z++){
        const r=z<9?4:3;
        for(let x=-r;x<=r;x++)for(let y=22;y<=27;y++){
          if(Math.abs(x)===r&&(y===22||y===27))continue;
          put(x,y,z,'m');
        }
      }
      const tip=snout?12:11;
      if(index===1||index===2||index===8){
        const pink=index!==2;
        for(let x=-2;x<=2;x++)for(let y=23;y<=26;y++){
          if(Math.abs(x)===2&&(y===23||y===26))continue;
          put(x,y,tip,pink?'p':'k');
        }
        for(const x of [-1,1])put(x,24,tip,pink?'n':'e');
      }else{
        block(0,26,tip,1,0,0,'k');block(0,25,tip,1,0,0,'b');
        put(0,24,tip,'b');put(1,23,tip,'k');put(-1,23,tip,'k');
      }
      if(strong){
        // Raise the whole head to make room for the trapezius, chest and waist.
        const head=Array.from(map.values());map.clear();
        for(const v of head)put(v.x,v.y+15,v.z,v.c);
        for(const side of [-1,1]){
          for(let i=0;i<6;i++)block(side*(2+i),46+Math.floor(i/3),9,0,0,0,'b');
          // Thighs, high boots, armoured belt.
          oval(side*5,10,0,5,6,5,'j',side);
          block(side*5,4,0,3,3,3,'d',side);
          block(side*5,2,2,4,2,5,'k',side);
          block(side*5,6,0,3,0,3,'h',side);
          block(side*5,1,7,3,0,0,'j',side);
        }
        oval(0,13,0,10,5,6,'d');
        block(0,15,0,8,1,6,'k');block(0,15,7,3,1,0,'h');put(0,15,8,'s');
        // Flared lats, paired pecs and segmented abdominal plates.
        for(let y=17;y<=34;y++){
          const width=Math.min(12,7+Math.floor((y-17)*.46),45-y);
          for(let x=-width;x<=width;x++){
            const zmax=Math.round(5.5-2.5*(x/width)**2);
            for(let z=-zmax;z<=zmax;z++)put(x,y,z,'j');
          }
        }
        for(const side of [-1,1]){
          oval(side*5,30,3,6,5,5,'f');
          oval(side*5,30,-3,6,5,4,'f');
          oval(side*4,34,0,6,3,4,'f');
          for(let row=0;row<3;row++){
            oval(side*3,18+row*3,5,3,2,2,'f');
            oval(side*5,20+row*3,-4,4,3,2,'f');
          }
          // Broad shoulders, outward elbows, clenched paws and wrist wraps.
          oval(side*13,31,0,6,5,6,'f');
          oval(side*16,26,1,5,6,5,'j');
          oval(side*16,26,3,4,5,4,'f');
          oval(side*17,22,2,4,3,4,'d');
          oval(side*15,21,5,5,4,4,'f');
          block(side*13,20,8,3,2,2,'s');
          block(side*13,20,10,3,0,0,'h');
          oval(side*11,19,11,4,4,3,'d');
          for(let j=-2;j<=2;j+=2)block(side*11+j,20,14,0,1,0,'j');
          // Keep the characteristic coat pattern visible from the chase camera.
          for(let y=21;y<=34;y++){
            const dx=[0,2,4,6,8,9,1,5,3][index];
            const at=side*(dx+Math.floor((y-21)/5));
            for(let z=-8;z<0;z++)for(let i=0;i<2;i++){
              const v=map.get(key(at+side*i,y,z));
              if(v)v.c=[0,2,6,7,8].includes(index)?'w':'d';
            }
          }
          if(index%3===0)block(side*14,30,6,2,0,0,'h');
          if(index%3===1)block(side*16,26,7,1,1,0,'s');
          if(index%3===2)block(side*13,33,5,1,1,0,'w');
        }
        block(0,35,0,8,1,6,'s');block(0,34,7,2,1,0,'h');
        for(let j=0;j<10;j++)block(-5-j,34-Math.floor(j/2),-7,1,1,0,j===8?'h':'s');
        block(-12,22,13,2,2,1,'k');block(-12,22,15,2,2,0,'h');block(-12,22,16,1,1,0,'l');
      }else{
        // Compact bipedal body, moving paws, scarf and torch.
        for(let y=7;y<=21;y++){
          const w=y<9?5:y<17?6:5;
          for(let x=-w;x<=w;x++){
            const a=Math.abs(x),r=(y<9||y>19?4:5)-Math.max(0,a-w+2);
            for(let z=-r;z<=r;z++){
              let fur='c';
              if(index===0)fur=z<0&&a<5?'w':'d';
              if(index===1)fur=z<0&&a<=1?'d':'c';
              if(index===2)fur=z<0&&a>=2&&a<=4?'w':'d';
              if(index===4)fur=z<0?'c':'d';
              if(index===6)fur=z<0&&a<2?'w':'d';
              if(index===7&&z<0&&a===0)fur='w';
              if(index===8)fur=z<0&&a<2?'w':'d';
              if(z>=3&&a<4&&y>=12&&[1,3,5,7].includes(index))fur='w';
              put(x,y,z,fur);
            }
          }
        }
        for(const s of [-1,1]){
          // Paw tags -1/+1 rotate about the hip in the vertex shader.
          block(s*3,5,0,2,3,2,'d',s);
          block(s*3,1,1,2,1,3,'d',s);
          block(s*3,1,4,2,0,0,index===4?'b':'k',s);
          block(s*7,15,0,1,3,2,index===4?'d':'c');
          block(s*7,15,0,1,0,2,'s');
          block(s*8,s<0?13:10,s<0?3:1,1,2,2,'d');
        }
        block(0,20,0,6,1,6,'s');
        block(-3,19,-6,2,1,1,'s');
        block(-5,17,-6,2,1,1,'s');block(-7,16,-6,1,1,1,'s');
        block(-9,16,-6,1,1,1,'s');block(-10,17,-6,0,1,1,'h');
        block(-7,15,-6,1,0,1,'h');
        block(0,19,7,1,1,0,'h');put(0,19,8,'o');
        block(4,17,-5,1,2,1,'s');block(5,14,-5,1,1,1,'s');
        block(-8,15,6,1,1,3,'a');
        block(-8,15,9,2,2,1,'k');
        block(-8,15,11,2,2,0,'h');
        block(-8,15,12,1,1,0,'l');
      }
      // Curved, layered tails. The camera sees the distinguishing pattern from behind.
      const tailTypes={
        short:[6,2,'dddcww'],long:[12,1,'ccddccddccdd'],
        plume:[13,3,'ddwwwwdddwwww'],rings:[12,2,'ddccddccddcc'],
        fire:[13,3,'ccccttcccttcc'],brush:[9,2,'ccccccddd'],
        tuft:[7,2,'ddddwww'],sand:[7,2,'ccccwww'],brown:[8,2,'ccddccww']
      };
      const [length,radius,pattern]=tailTypes[tail];
      const tuft=new Map();
      for(let i=0;i<length;i++){
        const plume=index===2;
        const x=Math.round(i*(plume?.74:.82)),y=plume?9+i:9-Math.round(3*Math.sin(i/length*Math.PI))+(i>8?i-8:0);
        const z=-5-Math.min(6,i);
        const r=i===0||i===length-1?Math.max(1,radius-1):radius;
        // Sweep a rounded cross-section along the spine. Choose the nearest
        // sample in overlapping sections so the rings wrap all the way around.
        for(let dx=-r;dx<=r;dx++)for(let dy=-r;dy<=r;dy++)for(let dz=-r;dz<=r;dz++){
          const distance=dx*dx+dy*dy+dz*dz,at=key(x+dx,y+dy,z+dz);
          if(distance>r*r+1||x+dx>12||distance>=(tuft.get(at)??Infinity))continue;
          tuft.set(at,distance);
          put(x+dx,y+dy+(strong?4:0),z+dz,pattern[i],2);
        }
      }
    }
    // Measure the finished model, including ears and tail, for floor contact.
    if(!strong&&!cat){
      let left=0,right=0,height=0;
      for(const {x,y} of map.values()){
        left=Math.min(left,x-.5);right=Math.max(right,x+.5);height=Math.max(height,y+1);
      }
      bounds[index]={left:left*voxel,right:right*voxel,height:height*voxel};
    }
    // Emit only exposed faces. Stash the animation group in the unused UV channel.
    const vertices=[];
    for(const {x,y,z,c,part} of map.values()){
      const center=[x,y+.5,z],kind=c==='s'?8:c==='l'?3:9;
      for(let axis=0;axis<3;axis++)for(const sign of [-1,1]){
        const normal=[0,0,0];normal[axis]=sign;
        const adj=map.get(key(x+normal[0],y+normal[1],z+normal[2]));
        if(adj&&adj.part===part)continue;
        const shade=c==='s'||c==='l'||c==='g'?1:1-((x*x+3*y+7*z+128)%7)*.009;
        const color=palette[c].map(v=>v*shade);
        for(const [u,v] of [[-1,-1],[1,-1],[1,1],[-1,-1],[1,1],[-1,1]]){
          const pos=center.slice();
          pos[axis]+=.5*sign;pos[(axis+1)%3]+=.5*u;pos[(axis+2)%3]+=.5*v;
          // Bake ambient occlusion from three neighbours at each exposed corner.
          const outside=[x+normal[0],y+normal[1],z+normal[2]];
          const t=(axis+1)%3,b=(axis+2)%3;
          outside[t]+=u;
          const sideU=map.has(key(...outside));
          outside[b]+=v;
          const diagonal=map.has(key(...outside));
          outside[t]-=u;
          const sideV=map.has(key(...outside));
          const occlusion=sideU&&sideV?3:Number(sideU)+Number(sideV)+Number(diagonal);
          const ao=(c==='g'||c==='l')?1:1-.105*occlusion;
          vertices.push(pos[0]*voxel,pos[1]*voxel,pos[2]*voxel,...normal,...color,kind,part,ao);
        }
      }
    }
    return new Float32Array(vertices);
  }
  return {names:species.map(s=>s[0]),english:species.map(s=>s[1]),
    bounds(i){if(!bounds[i])this.mesh(i);return bounds[i]},
    mesh(i,form='normal'){
    const slot=form==='tiny'?18:form==='strong'?9+i:i;
    return cache[slot]??=build(i,form);
  }};
})();

