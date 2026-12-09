"use strict";
class MazeRenderer {
  constructor(canvas){
    const gl=canvas.getContext('webgl',{alpha:false,antialias:false,powerPreference:'high-performance'});
    if(!gl)throw Error('WebGL unavailable');this.gl=gl;this.canvas=canvas;
    const info=gl.getExtension('WEBGL_debug_renderer_info');
    const software=info&&/swiftshader|llvmpipe|software|basic render/i.test(gl.getParameter(info.UNMASKED_RENDERER_WEBGL));
    this.maxPixels=software?360*240:1280*720;
    this.pixelBudget=software?320*180:800*450;
    this.fastFrames=0;this.slowFrames=0;this.lastBudgetChange=0;
    this.lastDrawTime=0;this.artChanged=false;
    const vert=`
      attribute vec3 aPos,aNorm,aColor; attribute float aKind; attribute vec2 aUV;
      uniform vec3 uCamera,uForward,uActor; uniform float uAspect,uScale,uNear,uYaw,uMoving;
      varying vec3 vWorld,vNorm,vColor; varying float vKind,vDepth; varying vec2 vUV;
      vec3 yaw(vec3 p){return vec3(cos(uYaw)*p.x+sin(uYaw)*p.z,p.y,-sin(uYaw)*p.x+cos(uYaw)*p.z);}
      void main(){vec3 p=aPos,n=aNorm;if(uMoving>.5){p=yaw(p)+uActor;n=yaw(n);}
        vec3 delta=p-uCamera;vec3 right=vec3(-uForward.z,0.,uForward.x);
        vec3 up=cross(right,uForward);float d=dot(delta,uForward);
        gl_Position=vec4(dot(delta,right)*uScale/uAspect,dot(delta,up)*uScale,(d*(80.+uNear)-160.*uNear)/(80.-uNear),d);
        vWorld=p;vNorm=n;vColor=aColor;vKind=aKind;vDepth=d;vUV=aUV;}`;
    const frag=`
      precision highp float;
      varying vec3 vWorld,vNorm,vColor; varying float vKind,vDepth; varying vec2 vUV;
      uniform vec3 uActor,uHeading,uCamera; uniform sampler2D uAtlas,uWallArt; uniform float uTime,uFade,uMoving;
      float hash(vec2 p){return fract(sin(mod(dot(p,vec2(19.17,73.91)),137.))*4375.13);}
      float noise(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);}
      void main(){
        vec3 q=vWorld-uActor;float along=dot(q,uHeading);
        vec3 n=normalize(vNorm);vec2 uv=abs(n.y)>.6?vWorld.xz:vec2(abs(n.x)>.55?vWorld.z:vWorld.x,vWorld.y);
        float broad=noise(uv*1.3),grain=noise(uv*42.),micro=hash(floor(uv*210.));
        float speck=.69+.26*broad+.23*grain+.15*micro;
        vec3 base=vColor;float kind=vKind;
        bool floorSurface=(kind>.5&&kind<1.5)||(kind<-.5&&n.y>.9);
        if(kind<1.5){
          float wet=noise(vec2(uv.x*6.,uv.y*.65))*.58+noise(uv*1.6)*.42;
          speck*=.75+.42*smoothstep(.22,.7,wet);
          if(!floorSurface){float seams=min(abs(fract(uv.x/2.+.5)-.5)*2.,abs(fract(uv.y/1.1+.5)-.5)*1.1);
            speck*=mix(.43,1.,smoothstep(.004,.018,seams));speck*=.68+.32*smoothstep(0.,.6,vWorld.y);
            vec2 bolt=mod(uv+vec2(.18,.17),vec2(1.,1.1));speck*=1.-.55*(1.-smoothstep(.012,.026,length(bolt-vec2(.5,.55))));
          }else{float seam=min(abs(fract(uv.x+.5)-.5),abs(fract(uv.y/2.+.5)-.5)*2.);speck*=mix(.45,1.,smoothstep(.005,.022,seam));}
        }
        float pigment=0.;
        if(kind<-.5){
          float slot=floor(-kind-.5);
          vec2 tile=vec2(mod(slot,3.),floor(slot/3.));
          vec4 print=texture2D(uWallArt,(tile*340.+2.5+vUV*335.)/1024.);
          vec2 border=min(vUV,1.-vUV);
          float edge=smoothstep(.006,.046,min(border.x,border.y)-.019*(grain-.5));
          float grey=dot(print.rgb,vec3(.299,.587,.114));
          vec3 ink=.035+.94*pow(mix(vec3(grey),print.rgb,.64),vec3(.54))*vec3(.99,.97,.91);
          pigment=edge*print.a;
          base=mix(base,ink,pigment*(.94+.055*broad));
        }
        float lateral=length(q-uHeading*along-vec3(0.,q.y,0.));
        float spread=max(.42,along*.22+.30);float vy=vWorld.y-(1.18-along*.065);
        float beam=exp(-(lateral*lateral+vy*vy*.88)/(spread*spread))*smoothstep(-.2,.75,along)*exp(-max(0.,along)*.054);
        vec2 lp=mod(vWorld.xz,4.)-2.;float overhead=exp(-dot(lp,lp)*.37-abs(3.22-vWorld.y)*.64);
        float amb=.015+.004*max(n.y,0.)+.005*broad;
        // Reflected light on paper fades with the flashlight cone.
        // Normalise the paper grain so the concrete stains do not bury dark artwork.
        float spill=.24*smoothstep(.015,.42,beam)/(1.+.16*length(q.xz));
        float surfaceGrain=mix(speck,.82+.30*grain,pigment*.77);
        vec3 color=base*surfaceGrain*(vec3(.87,.96,.91)*(amb+pigment*spill)
          +vec3(1.08,.99,.73)*(beam*(1.43+.62*pigment)+overhead*.022));
        if(floorSurface){float shadow=exp(-dot(q.xz,q.xz)*3.4);color*=1.-.72*shadow;
          color+=vec3(.11,.12,.09)*pow(max(0.,noise(uv*vec2(1.5,9.))-.32),2.)*(beam+.07);}
        if(kind>2.5&&kind<3.5)color=base*(uMoving>.5?.7:.16);
        if(kind>3.5&&kind<4.5){vec4 tex=texture2D(uAtlas,vUV);if(tex.a<.4||uFade<.01)discard;color=mix(color,tex.rgb*(.71+.25*beam),uFade*tex.a);}
        if(kind>4.5&&kind<5.5){float edge=pow(1.-abs(dot(n,normalize(uCamera-vWorld))),5.);
          color=vec3(.014,.016,.014)+vec3(.014,.015,.012)*edge;}
        if(kind>5.5){
          if(micro>uFade)discard;
          float rim=pow(1.-abs(dot(n,normalize(uCamera-vWorld))),2.);
          color=base*(.38+.42*max(n.y,0.)+.36*rim)*(.62+.38*broad)*speck+vec3(.11,.15,.12)*rim;
          if(kind>6.5)color=base*(.82+.09*sin(uTime*4.));
        }
        float fog=1.-exp(-max(vDepth-2.,0.)*.046);color=mix(color,vec3(.007,.009,.008),min(.96,fog));
        // Fine airborne haze makes the handheld beam visible just beyond the bent forearm.
        if(uMoving<.5){
          vec3 right=vec3(-uHeading.z,0.,uHeading.x),ray=normalize(vWorld-uCamera);
          vec3 lamp=uActor+right*.38+vec3(0.,1.15,0.)+uHeading*.4;
          for(int i=0;i<4;i++){float t=4.3+float(i)*1.35;
            vec3 m=uCamera+ray*t-lamp;float s=dot(m,uHeading);
            float width=.12+max(0.,s)*.205;vec3 off=m-uHeading*s+right*min(.38,max(0.,s)*.10);
            color+=vec3(.019,.020,.013)*exp(-dot(off,off)/(width*width))*smoothstep(.0,.65,s)*smoothstep(t,t+.3,length(vWorld-uCamera));
          }
        }
        // Low-light camcorder response: fine sensor noise, muted colour and a soft black floor.
        float luma=dot(color,vec3(.299,.587,.114));
        float grainTime=mod(floor(uTime*12.),127.);
        float sensor=hash(floor(gl_FragCoord.xy)+vec2(grainTime,-grainTime))-.5;
        color=mix(vec3(luma),color,.85)*vec3(.98,1.01,1.0)+.0015+sensor*.009;
        gl_FragColor=vec4(color,1.);}`;
    const compile=(type,source)=>{let s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s};
    const prog=gl.createProgram();gl.attachShader(prog,compile(gl.VERTEX_SHADER,vert));gl.attachShader(prog,compile(gl.FRAGMENT_SHADER,frag));gl.linkProgram(prog);if(!gl.getProgramParameter(prog,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(prog));gl.useProgram(prog);
    this.attrs=['aPos','aNorm','aColor','aKind','aUV'].map(k=>gl.getAttribLocation(prog,k));this.u={};
    for(const k of ['Camera','Forward','Actor','Aspect','Scale','Near','Yaw','Moving','Heading','Time','Fade','Atlas','WallArt'])this.u[k]=gl.getUniformLocation(prog,'u'+k);
    this.atlas=this.makeAtlas();this.world=this.buffer(this.buildWorld());this.torso=this.buffer(this.person());this.legBuffer=gl.createBuffer();this.decalBuffer=gl.createBuffer();
    this.loadWallArt();gl.enable(gl.DEPTH_TEST);gl.clearColor(.005,.007,.006,1);this.lastStride=NaN;
  }
  loadWallArt(){
    const gl=this.gl,texture=gl.createTexture(),image=new Image();
    gl.uniform1i(this.u.WallArt,1);
    gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,texture);
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array(4));
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);gl.activeTexture(gl.TEXTURE0);
    image.onload=()=>{
      gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,texture);
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,image);
      gl.generateMipmap(gl.TEXTURE_2D);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
      gl.activeTexture(gl.TEXTURE0);this.artChanged=true;
    };
    image.src=WALL_ART.src;
  }
  buffer(data){const gl=this.gl,b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(data),gl.STATIC_DRAW);return {b,count:data.length/12}}
  bind(b){const gl=this.gl;gl.bindBuffer(gl.ARRAY_BUFFER,b);[3,3,3,1,2].forEach((size,i)=>{let a=this.attrs[i];gl.enableVertexAttribArray(a);gl.vertexAttribPointer(a,size,gl.FLOAT,false,48,[0,12,24,36,40][i])})}
  makeAtlas(){
    const c=document.createElement('canvas');c.width=1024;c.height=256;const g=c.getContext('2d');
    const panels=[['↓','返回出口'],['◇','地图道具'],['01','SECTOR'],['EXIT','出口']];
    panels.forEach(([icon,label],i)=>{let x=i*256;if(i<2){paintExitSign(g,x,i===0);return}g.fillStyle=i===3?'#a8bd92':'#9e9b82';g.textAlign='center';g.font='bold '+(i===3?65:100)+'px Arial';g.fillText(icon,x+128,133);g.font='bold 30px '+getComputedStyle(document.body).fontFamily;g.fillText(label,x+128,184);g.fillRect(x+70,202,116,3)});
    const gl=this.gl,t=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,t);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,c);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);return t;
  }
  buildWorld(){
    const a=[],wall=[.52,.53,.47],stone=[.32,.34,.30],metal=[.28,.30,.26],dark=[.17,.19,.17];
    const floorColor=[.46,.47,.40];
    box(a,20,-.1,20,40,.2,40,floorColor,1);box(a,20,3.64,20,40,.18,40,[.31,.33,.28],0);
    const thickness=Maze.wallThickness,outer=thickness+2*Maze.trimDepth;
    for(const w of Maze.segments){
      const h=w.axis==='h',x=w.x+(h?2:0),z=w.z+(h?0:2);
      box(a,x,1.8,z,h?Maze.tile+thickness:thickness,3.6,h?thickness:Maze.tile+thickness,wall,0);
      box(a,x,.14,z,h?Maze.tile+outer:outer,.28,h?outer:Maze.tile+outer,stone,2);
      box(a,x,3.18,z,h?Maze.tile+outer:outer,.15,h?outer:Maze.tile+outer,dark,2);
      for(const d of [-1,1]){
        const side=(thickness/2+.016)*d;
        box(a,x+(h?0:side),2.87,z+(h?side:0),h?4.02:.055,.045,h?.055:4.02,metal,2);
        box(a,x+(h?0:side),2.77,z+(h?side:0),h?4.02:.055,.033,h?.055:4.02,metal,2);
      }
      box(a,w.x,1.78,w.z,h?.20:outer,3.56,h?outer:.20,stone,0);
    }
    for(let z=0;z<10;z++)for(let x=0;x<10;x++){
      const X=x*4+2,Z=z*4+2;
      box(a,X,3.46,Z-1.8,4,.20,.17,metal,2);
      box(a,X+.6,3.43,Z,.065,.065,4,metal,2);
      if((x*2+z)%3===1 || (x===0&&z===0)){
        box(a,X,3.46,Z,1.18,.18,.32,dark,2);box(a,X,3.357,Z,1.02,.025,.19,[.73,.75,.58],3);
      }
    }
    // Wall stencils, and an exit marking embedded in the destination floor.
    for(const w of Maze.segments){
      if(w.axis==='h'&&((w.line+w.i*3)%9===3)){const x=w.x+1.05,z=w.z-thickness/2-.003;quad(a,[x,2.07,z],[x-.96,2.07,z],[x-.96,1.11,z],[x,1.11,z],[0,0,-1],[.4,.4,.34],4,2);}
    }
    this.addPrints(a,wall,floorColor);this.floorDecal(a,38,38,0,3,2.2);return a;
  }
  addPrints(vertices,wallColor,floorColor){
    const images=WALL_ART.sizes.map((_,index)=>index);
    const height=(3.64-.18/2)*.75; // Clear height up to the underside of the ceiling.
    const wallImages=shuffle([...images,...images]),floorImages=shuffle([...images,...images]);
    const candidates=[];
    for(const w of Maze.segments){
      for(const side of [-1,1]){
        if((w.line===0&&side<0)||(w.line===Maze.N&&side>0))continue;
        if(w.axis==='h'&&side<0&&(w.line+w.i*3)%9===3)continue;
        candidates.push({w,side,order:Math.random()});
      }
    }
    candidates.sort((a,b)=>a.order-b.order);
    // Give each playtest one early sighting, then distribute the rest throughout the maze.
    const entrance=candidates.find(c=>c.w.axis==='v'&&c.w.line===0&&c.w.i===1);
    if(entrance)candidates.unshift(entrance);
    const usedSegments=new Set();
    for(const {w,side} of candidates){
      const h=w.axis==='h',nx=h?0:side,nz=h?side:0,along=2;
      const offset=Maze.wallThickness/2+.006;
      const x=w.x+(h?along:nx*offset),z=w.z+(h?nz*offset:along);
      if(usedSegments.has(w))continue;
      usedSegments.add(w);
      const index=wallImages.pop(),[iw,ih]=WALL_ART.sizes[index];
      const naturalWidth=height*iw/ih,width=Math.min(2.65,naturalWidth);
      const y=1.72+(Math.random()-.5)*.12;
      const pt=(right,up)=>[x+nz*right*width/2,y+up*height/2,z-nx*right*width/2];
      quad(vertices,pt(-1,1),pt(1,1),pt(1,-1),pt(-1,-1),[nx,0,nz],wallColor,-1-index,0,width/naturalWidth);
      if(!wallImages.length)break;
    }
    const cells=[];
    for(let row=0;row<Maze.N;row++)for(let col=0;col<Maze.N;col++){
      if((row===0&&col===0)||(row===Maze.N-1&&col===Maze.N-1)||(row===2&&col===0))continue;
      cells.push([col,row]);
    }
    shuffle(cells);
    // One early floor print makes the new surface visible along the entrance corridor.
    cells.push([0,2]);
    for(const index of floorImages){
      const [col,row]=cells.pop(),[iw,ih]=WALL_ART.sizes[index];
      const length=height,naturalWidth=length*iw/ih,width=Math.min(2.65,naturalWidth);
      const x=(col+.5)*Maze.tile,z=(row+.5)*Maze.tile;
      const angle=Math.floor(Math.random()*4)*Math.PI/2;
      const cos=Math.cos(angle),sin=Math.sin(angle);
      const pt=(right,up)=>[x+(right*width*cos+up*length*sin)/2,.006,z+(right*width*sin-up*length*cos)/2];
      quad(vertices,pt(-1,1),pt(1,1),pt(1,-1),pt(-1,-1),[0,1,0],floorColor,-1-index,0,width/naturalWidth);
    }
  }
  floorDecal(data,x,z,dir,index,size,yaw=0){
    const [fx,fz]=Maze.facing(dir,yaw),rx=-fz,rz=fx;
    const pt=(side,along)=>[x+(rx*side+fx*along)*size/2,.017,z+(rz*side+fz*along)*size/2];
    quad(data,pt(-1,1),pt(1,1),pt(1,-1),pt(-1,-1),[0,1,0],[.4,.4,.34],4,index);
  }
  person(){
    const a=[],shirt=[.24,.26,.23],trousers=[.15,.17,.16],skin=[.38,.34,.27],hair=[.115,.112,.09];
    // Positive local X is the actor's left; the camera looks along local +Z.
    ringBody(a,[[.82,.19,.12],[.95,.219,.14],[1.22,.238,.145],[1.38,.27,.145],[1.43,.17,.115]],shirt);
    ringBody(a,[[.75,.17,.11],[.9,.19,.125]],trousers);
    ellipsoid(a,[0,1.445,0],[.075,.1,.078],skin);
    ellipsoid(a,[0,1.605,.01],[.151,.19,.149],skin);
    ellipsoid(a,[0,1.655,-.023],[.158,.155,.151],hair);
    for(const side of [-1,1]){
      const s=side;const right=s===-1,elbow=[s*(right?.38:.31),1.10,right?.045:0],hand=[s*(right?.40:.32),right?1.15:.88,right?.25:.04];
      limb(a,[s*.205,1.34,0],elbow,.094,.074,shirt);limb(a,elbow,hand,.073,.051,shirt);ellipsoid(a,hand,[.06,.065,.068],skin);

    }
    limb(a,[-.40,1.15,.17],[-.40,1.15,.37],.052,.056,[.22,.23,.20]);
    limb(a,[-.40,1.15,.33],[-.40,1.15,.42],.055,.08,[.32,.33,.28]);
    limb(a,[-.40,1.15,.42],[-.40,1.15,.425],.066,.066,[.82,.80,.61],3);return a;
  }
  legs(stride){
    const a=[],trousers=[.15,.17,.16],shoes=[.105,.11,.10];
    for(const s of [-1,1]){
      const angle=stride*.49*s,knee=[s*.113,.47,.32*Math.sin(angle)],foot=[s*.116,.11+.07*Math.max(0,-s*stride),.55*Math.sin(angle)];
      limb(a,[s*.105,.85,0],knee,.102,.081,trousers);limb(a,knee,foot,.083,.057,trousers);ellipsoid(a,[foot[0],foot[1]-.042,foot[2]+.054],[.076,.068,.136],shoes);
    }
    return a;
  }
  renderIfChanged(p,stride,t,illusion){
    const c=this.canvas;
    const moving=this.cameraActor!==p||this.drawX!==p.x||this.drawZ!==p.z||
      this.cameraRoad!==p.dir||this.drawYaw!==p.yaw||this.lastStride!==stride;
    if(!moving&&!illusion&&!this.hadIllusion&&!this.cameraSettling&&!this.artChanged&&
       this.cssWidth===c.clientWidth&&this.cssHeight===c.clientHeight&&this.dpr===window.devicePixelRatio){
      this.lastDrawTime=0;this.fastFrames=this.slowFrames=0;return;
    }
    // Use consecutive active frames only; time spent on a cover or standing still is free.
    if(this.lastDrawTime&&this.cameraActor===p){
      const interval=t-this.lastDrawTime;
      this.slowFrames=interval>.055?this.slowFrames+1:0;
      this.fastFrames=interval<.022?this.fastFrames+1:0;
      if(t-this.lastBudgetChange>1&&(this.slowFrames>=4||this.fastFrames>=45)){
        const factor=this.slowFrames>=4?.76:1.18;
        this.pixelBudget=Math.min(this.maxPixels,Math.max(256*144,this.pixelBudget*factor));
        this.lastBudgetChange=t;this.fastFrames=this.slowFrames=0;
      }
    }
    this.lastDrawTime=t;
    this.render(p,stride,t,illusion);
  }
  render(p,stride,t,illusion){
    const gl=this.gl,c=this.canvas,u=this.u;
    this.cssWidth=c.clientWidth;this.cssHeight=c.clientHeight;this.dpr=window.devicePixelRatio;
    const ratio=Math.min(this.dpr||1,1.35,Math.sqrt(this.pixelBudget/Math.max(1,this.cssWidth*this.cssHeight)));
    const width=Math.max(1,Math.round(this.cssWidth*ratio)),height=Math.max(1,Math.round(this.cssHeight*ratio));
    this.drawX=p.x;this.drawZ=p.z;this.drawYaw=p.yaw;this.hadIllusion=!!illusion;this.artChanged=false;
    if(c.width!==width||c.height!==height){c.width=width;c.height=height;gl.viewport(0,0,width,height)}
    const [fx,fz]=Maze.facing(p.dir,p.yaw),pitch=-.145-.13*(illusion?illusion.look:0);
    const clearance=Maze.cameraDistance(p,fx,fz);
    // Retract immediately at a wall and ease back out once the corner is clear.
    const sameRoad=this.cameraActor===p&&this.cameraRoad===p.dir;
    const dist=sameRoad&&clearance>this.followDistance
      ? clearance-(clearance-this.followDistance)*Math.exp(-6*Math.max(0,t-this.cameraTime))
      : clearance;
    this.cameraSettling=clearance-dist>.001;
    this.cameraActor=p;this.cameraRoad=p.dir;this.followDistance=dist;this.cameraTime=t;
    const aspect=width/height,scale=Math.max(1.12,1.82*dist/3.25);
    const eyeHeight=1.505+dist*.146+.32*Math.max(0,1-dist/1.65);
    const near=Math.min(.055,.085/Math.hypot(1,aspect/scale,1/scale));
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    gl.uniform3f(u.Camera,p.x-fx*dist,eyeHeight,p.z-fz*dist);gl.uniform3f(u.Forward,fx*Math.cos(pitch),Math.sin(pitch),fz*Math.cos(pitch));gl.uniform3f(u.Heading,fx,0,fz);gl.uniform3f(u.Actor,p.x,0,p.z);gl.uniform1f(u.Yaw,Math.atan2(fx,fz));gl.uniform1f(u.Aspect,aspect);gl.uniform1f(u.Scale,scale);gl.uniform1f(u.Near,near);gl.uniform1f(u.Time,t);gl.uniform1f(u.Moving,0);gl.uniform1f(u.Fade,1);
    this.bind(this.world.b);gl.drawArrays(gl.TRIANGLES,0,this.world.count);
    if(illusion){
      this.bind(this.decalBuffer);
      if(this.lastIllusion!==illusion){
        const a=[];
        if(illusion.kind==='item')buildProp(a,illusion);
        else this.floorDecal(a,illusion.x,illusion.z,illusion.dir,illusion.kind==='arrow'?0:1,illusion.size,illusion.yaw);
        gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(a),gl.DYNAMIC_DRAW);this.illusionCount=a.length/12;this.lastIllusion=illusion;
      }
      gl.uniform1f(u.Fade,illusion.alpha);gl.drawArrays(gl.TRIANGLES,0,this.illusionCount);gl.uniform1f(u.Fade,1)
    }
    gl.uniform1f(u.Moving,1);this.bind(this.torso.b);gl.drawArrays(gl.TRIANGLES,0,this.torso.count);
    this.bind(this.legBuffer);
    if(this.lastStride!==stride){const a=this.legs(stride);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(a),gl.DYNAMIC_DRAW);this.legCount=a.length/12;this.lastStride=stride}
    gl.drawArrays(gl.TRIANGLES,0,this.legCount);
  }
}
function shuffle(items){for(let end=items.length-1;end>0;end--){const pick=Math.floor(Math.random()*(end+1));[items[end],items[pick]]=[items[pick],items[end]]}return items}
function quad(a,p,q,r,s,n,color,kind,index=0,crop=1){const u0=kind<0?(1-crop)/2:index*.25+.001,u1=kind<0?(1+crop)/2:(index+1)*.25-.001;for(const [v,u,w] of [[p,u0,0],[q,u1,0],[r,u1,1],[p,u0,0],[r,u1,1],[s,u0,1]])a.push(...v,...n,...color,kind,u,w)}
function box(a,x,y,z,w,h,d,col,k){const X=w/2,Y=h/2,Z=d/2;const p=(i,j,l)=>[x+i*X,y+j*Y,z+l*Z];
  for(const s of [-1,1]){quad(a,p(s,1,-1),p(s,1,1),p(s,-1,1),p(s,-1,-1),[s,0,0],col,k);quad(a,p(-1,s,-1),p(1,s,-1),p(1,s,1),p(-1,s,1),[0,s,0],col,k);quad(a,p(-1,1,s),p(1,1,s),p(1,-1,s),p(-1,-1,s),[0,0,s],col,k)}}
function norm(v){let l=Math.hypot(...v)||1;return v.map(n=>n/l)}
function cross(a,b){return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]}
function rings(a,rows,col,k=5){for(let j=1;j<rows.length;j++)for(let i=0;i<rows[j].length;i++){
  const next=(i+1)%rows[j].length,p=rows[j-1][i],q=rows[j][i],r=rows[j][next],s=rows[j-1][next];
  const normal=norm(cross(q.map((v,h)=>v-p[h]),s.map((v,h)=>v-p[h])));quad(a,p,q,r,s,normal,col,k);
}}
function ringBody(a,rows,col,center=[0,0,0]){rings(a,rows.map(([y,rx,rz])=>Array.from({length:12},(_,i)=>{const t=i*Math.PI/6;return [center[0]+rx*Math.cos(t),center[1]+y,center[2]+rz*Math.sin(t)]})),col)}
function ellipsoid(a,p,r,col){ringBody(a,Array.from({length:9},(_,j)=>{let t=(j/8-.5)*Math.PI;return [Math.sin(t)*r[1],Math.cos(t)*r[0],Math.cos(t)*r[2]]}),col,p)}
function limb(a,p,q,r1,r2,col,k=5){const d=norm(q.map((v,i)=>v-p[i])),u=norm(cross(d,[1,0,0])),v=cross(u,d);const ring=(c,r)=>Array.from({length:10},(_,i)=>c.map((n,j)=>n+r*(u[j]*Math.cos(i*Math.PI/5)+v[j]*Math.sin(i*Math.PI/5))));rings(a,[ring(p,r1),ring(q,r2),ring(q,.001)],col,k)}

