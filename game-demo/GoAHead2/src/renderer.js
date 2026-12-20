"use strict";
function actorForm(p){return p.boostUntil?'strong':p.tinyUntil?'tiny':'normal'}
class MazeRenderer {
  constructor(canvas,world){
    const gl=canvas.getContext('webgl',{alpha:true,antialias:false,powerPreference:'high-performance'});
    if(!gl)throw Error('WebGL unavailable');this.gl=gl;this.canvas=canvas;
    const info=gl.getExtension('WEBGL_debug_renderer_info');
    const software=info&&/swiftshader|llvmpipe|software|basic render/i.test(gl.getParameter(info.UNMASKED_RENDERER_WEBGL));
    this.maxPixels=software?540*360:1280*720;
    this.pixelBudget=software?490*320:800*450;
    this.fastFrames=0;this.slowFrames=0;this.lastBudgetChange=0;
    this.lastDrawTime=0;this.artChanged=false;
    const vert=`
      attribute vec3 aPos,aNorm,aColor; attribute float aKind; attribute vec2 aUV;
      uniform vec3 uCamera,uForward,uModel,uDrop; uniform float uAspect,uScale,uNear,uYaw,uMoving,uPortrait,uStride,uHip;
      varying vec3 vWorld,vNorm,vColor; varying float vKind,vDepth; varying vec2 vUV;
      vec3 yaw(vec3 p){return vec3(cos(uYaw)*p.x+sin(uYaw)*p.z,p.y,-sin(uYaw)*p.x+cos(uYaw)*p.z);}
      void main(){vec3 p=aPos,n=aNorm;if(uMoving>.5){
          if(abs(aUV.x)==1.){
            float a=uStride*aUV.x*.56,dy=p.y-uHip;
            p.y=uHip+dy*cos(a)-p.z*sin(a)+.04*max(0.,-uStride*aUV.x);
            p.z=dy*sin(a)+p.z*cos(a);
          }else{
            if(aUV.x>1.5)p.x+=.14*uStride*max(0.,-p.z-.2);
            p.y+=.022*abs(uStride);
          }
          if(uDrop.z>0.){
            mat2 roll=mat2(uDrop.x,uDrop.y,-uDrop.y,uDrop.x);
            p.xy=roll*(p.xy-vec2(0.,uDrop.z));
            n.xy=roll*n.xy;
          }
          p=yaw(p)+uModel;n=yaw(n);
        }
        if(uPortrait>.5){
          float tilt=uPortrait>1.5?.04:.115;
          float y=p.y-(uPortrait>1.5?1.18:.80);
          float zoom=uPortrait>1.5?1.98:1.10;
          gl_Position=vec4(p.x*zoom,(y-tilt*p.z)*zoom,-p.z-tilt*y,1.);
          vNorm=n;vColor=aColor;vKind=aKind;vDepth=0.;vWorld=p;vUV=aUV;
          return;
        }
        vec3 delta=p-uCamera;vec3 right=vec3(-uForward.z,0.,uForward.x);
        vec3 up=cross(right,uForward);float d=dot(delta,uForward);
        gl_Position=vec4(dot(delta,right)*uScale/uAspect,dot(delta,up)*uScale,(d*(80.+uNear)-160.*uNear)/(80.-uNear),d);
        vWorld=p;vNorm=n;vColor=aColor;vKind=aKind;vDepth=d;vUV=aUV;}`;
    const frag=`
      precision highp float;
      varying vec3 vWorld,vNorm,vColor; varying float vKind,vDepth; varying vec2 vUV;
      uniform vec3 uActor,uHeading,uCamera,uBand,uModel; uniform sampler2D uAtlas,uWallArt,uBoard; uniform float uTime,uFade,uMoving,uLight,uLens,uPortrait,uBlind,uBoost,uForm;
      float hash(vec2 p){return fract(sin(mod(dot(p,vec2(19.17,73.91)),137.))*4375.13);}
      float noise(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);}
      // Face normals keep the voxel steps. A curved fill and grazing light
      // describe the volume of the entire head rather than each tiny cube.
      vec3 animalLight(vec3 n,vec3 view,float fill){
        vec3 local=vWorld-uModel;
        if(uForm<-.5)local=local*3.90;
        if(uForm>.5)local.y*=.73;
        bool fallingBody=uMoving>1.5&&uMoving<2.5;
        vec3 center=fallingBody?vec3(0.):vec3(0.,local.y>.83?1.16:.51,0.);
        vec3 roundN=normalize(local-center+n*.095);
        vec3 side=normalize(vec3(view.z,0.,-view.x));
        float slope=dot(roundN,side);
        float top=clamp(roundN.y*.55+.45*n.y,-1.,1.);
        float edge=smoothstep(.64,.99,abs(slope)+max(0.,top)*.41);
        float sun=.84+.25*top-.13*slope+.105*dot(n,view);
        float occlusion=vUV.y*(1.-.18*exp(-abs(local.y-.79)*14.));
        vec3 fur=vKind<8.5?uBand:vColor;
        vec3 ink=fur*vec3(1.,.95,.97)*sun*fill;
        ink+=vec3(.033,.048,.115)*max(0.,1.-sun*.67);
        ink+=mix(vec3(1.,.50,.17),vec3(.21,.85,1.),smoothstep(-.3,.4,slope))
          *(.40*edge+.16*max(0.,top))*(.18+.82*fill);
        if(vKind>7.5&&vKind<8.5){
          float fold=smoothstep(.765,.81,local.y);
          ink=mix(ink,uBand*(.73+.44*fold+.09*top),.8);
        }
        if(vKind<4.)ink=mix(vec3(.15,.19,.29),vec3(1.,1.,.79),uLens);
        // Compress the brightest fur while retaining small specular highlights.
        ink=min(ink,vec3(.82)+.34*max(vec3(0.),ink-.82));
        return ink*occlusion;
      }
      void main(){
        if(uPortrait>.5){
          gl_FragColor=vec4(animalLight(normalize(vNorm),vec3(0.,0.,1.),1.05),1.);return;
        }
        if(vKind>13.5){
          float alpha=(1.-smoothstep(.12,1.,dot(vUV,vUV)))*vColor.r;
          gl_FragColor=vec4(.01,.016,.035,alpha);return;
        }
        if(vKind>12.5){
          vec3 panel=texture2D(uBoard,vUV).rgb;
          gl_FragColor=vec4(panel*(uBlind>.5?.014:.64+.26*uLight),1.);return;
        }
        if(vKind>11.5){
          gl_FragColor=vec4(vColor,vUV.y);
          return;
        }
        vec3 q=vWorld-uActor;float along=dot(q,uHeading);
        vec3 n=normalize(vNorm);vec2 uv=abs(n.y)>.6?vWorld.xz:vec2(abs(n.x)>.55?vWorld.z:vWorld.x,vWorld.y);
        vec3 ray=normalize(vWorld-uCamera);
        float lateral=length(q-uHeading*along-vec3(0.,q.y,0.));
        float spread=max(.48,along*.23+.36),vy=vWorld.y-(.61+along*.046);
        float beam=uLight*exp(-(lateral*lateral+vy*vy*.8)/(spread*spread))*smoothstep(-.2,.75,along)*exp(-max(0.,along)*.065);
        if(uMoving>.5){
          float fill=uMoving>2.5?.47+.51*uLight:uMoving>1.5?.83:.19+.50*uLight+.51*beam;
          vec3 lit=animalLight(n,-ray,fill);
          if(uForm>.5){
            lit+=vec3(.22,.125,.02)*(.24+max(0.,n.y));
            lit+=vec3(.13,.065,.015)*(1.-smoothstep(.12,.56,abs(dot(n,ray))));
          }
          if(uMoving<1.5){
            lit*=exp(-max(vDepth-4.,0.)*.09);
            if(uBlind>.5)lit*=.02;
          }
          gl_FragColor=vec4(lit*(uBoost>.5?1.11:.94),1.);return;
        }
        vec3 base=vColor;float kind=vKind;
        bool floorSurface=(kind>.5&&kind<1.5)||(kind<-.5&&n.y>.9);
        float broad=noise(uv*1.4),grain=noise(uv*31.),micro=hash(floor(uv*190.));
        float wet=noise(uv*(floorSurface?vec2(3.,8.):vec2(6.,.63)));
        float speck=.53+.26*broad+.12*grain+.06*micro+.22*wet;
        float joint=1.;
        if(kind<1.5){
          vec2 tile=floorSurface?vec2(1.,2.):vec2(2.,1.1);
          vec2 crack=abs(fract(uv/tile+.5)-.5)*tile;
          float seam=min(crack.x,crack.y);
          joint=smoothstep(.003,.017,seam);
          speck*=.32+.68*joint+.17*(1.-smoothstep(.017,.028,seam));
          if(!floorSurface){
            speck*=.50+.50*smoothstep(0.,.9,vWorld.y);
            vec2 bolt=abs(fract(uv/tile+.5)-.5)*tile;
            speck*=.35+.65*smoothstep(.018,.031,length(bolt-.105));
          }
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
        // Match pools of cyan light to the lamp in every second cell.
        vec2 cell=floor(vWorld.xz*.25);
        vec2 lp=mod(vWorld.xz,4.)-2.;
        float station=1.-mod(cell.x+cell.y,2.);
        float d2=dot(lp,lp);
        float overhead=(.24+.76*station)*exp(-d2*.44);
        float level=clamp(vWorld.y/3.4,0.,1.);
        float cold=overhead*(.42+.78*level)+.05;
        float spill=.23*smoothstep(.015,.42,beam)/(1.+.16*length(q.xz));
        vec3 gold=vec3(1.,.69,.32),aqua=vec3(.12,.76,1.);
        vec3 ambient=vec3(.047,.083,.195)*(.56+.44*level)+aqua*cold*.83;
        float nearLight=exp(-.38*dot(q.xz,q.xz))*uLight;
        vec3 color=base*mix(speck,.82+.30*grain,pigment*.77)*
          (ambient+vec3(1.22,.94,.58)*(beam*(1.53+.63*pigment)+nearLight*.235+pigment*spill));
        if(floorSurface){
          // A virtual emitter under the wet floor gives a view-dependent reflection.
          vec2 refl=uCamera.xz+(vWorld.xz-uCamera.xz)*(1.+3.36/max(.5,uCamera.y));
          vec2 r=mod(refl,4.)-2.;
          float gloss=smoothstep(.38,.84,wet*.51+broad*.26+grain*.23)*joint;
          float streak=exp(-dot(r,r)*1.8)*(1.-mod(dot(floor(refl*.25),vec2(1.)),2.));
          color+=aqua*(.07+gloss)*(.66*streak+.14*overhead);
          color+=gold*gloss*(beam*.42+nearLight*.18);
          float contact=exp(-dot(q.xz,q.xz)*4.);
          color*=1.-.92*contact;
        }
        if(kind>2.5&&kind<3.5)color=base*1.6;
        if(kind>9.5&&kind<10.5){
          float stripe=step(.52,fract(uv.x*5.+uv.y*3.));
          color=mix(vec3(.036,.048,.072),gold*(.35+.59*beam),stripe)*speck;
        }
        if(kind>10.5)color=vec3(1.,.18,.07)*(.83+.17*step(.4,fract(uv.y*16.)));
        // Red spill on the wall below each recessed warning lamp.
        if(!floorSurface&&abs(n.y)<.6){
          float ax=mod(uv.x+2.,8.)-4.;
          color+=vec3(.91,.054,.012)*exp(-abs(ax)*3.8-abs(uv.y-2.33)*2.9);
        }
        if(kind>3.5&&kind<4.5){vec4 tex=texture2D(uAtlas,vUV);if(tex.a<.4||uFade<.01)discard;color=mix(color,tex.rgb*(.71+.25*beam),uFade*tex.a);}
        if(kind>4.5&&kind<5.5){float edge=pow(1.-abs(dot(n,normalize(uCamera-vWorld))),5.);
          color=vec3(.014,.016,.014)+vec3(.014,.015,.012)*edge;}
        if(kind>5.5&&kind<7.5){
          if(micro>uFade)discard;
          float rim=pow(1.-abs(dot(n,normalize(uCamera-vWorld))),2.);
          color=base*(.38+.42*max(n.y,0.)+.36*rim)*(.62+.38*broad)*speck+vec3(.11,.15,.12)*rim;
          if(kind>6.5)color=base*(.82+.09*sin(uTime*4.));
        }
        float fog=1.-exp(-max(vDepth-2.,0.)*.067);
        color=mix(color,vec3(.018,.054,.105),fog);
        color*=.43+.57*uLight;
        // Fine airborne haze makes the handheld beam visible just beyond the bent forearm.
        if(uMoving<.5&&uLight>.5){
          vec3 right=vec3(-uHeading.z,0.,uHeading.x),ray=normalize(vWorld-uCamera);
          vec3 lamp=uActor+right*.38+vec3(0.,.62,0.)+uHeading*.4;
          for(int i=0;i<4;i++){float t=2.6+float(i)*1.52;
            vec3 m=uCamera+ray*t-lamp;float s=dot(m,uHeading);
            float width=.12+max(0.,s)*.205;vec3 off=m-uHeading*s+right*min(.38,max(0.,s)*.10);
            color+=vec3(.125,.075,.019)*exp(-dot(off,off)/(width*width))*smoothstep(.0,.65,s)*smoothstep(t,t+.3,length(vWorld-uCamera));
          }
        }
        // Haze is only integrated along the unobstructed portion of the view ray.
        if(ray.y>-.32&&uLight>.5){
          float depth=length(vWorld-uCamera);
          for(int i=0;i<3;i++){
            float t=3.+float(i)*3.;
            vec3 samplePos=uCamera+ray*t;
            vec2 delta=mod(samplePos.xz,4.)-2.;
            float pool=1.-mod(dot(floor(samplePos.xz*.25),vec2(1.)),2.);
            float cone=max(.24,1.38-.34*samplePos.y);
            float visibility=smoothstep(t-.5,t+.5,depth)*smoothstep(-.32,-.18,ray.y);
            color+=aqua*.11*pool*exp(-dot(delta,delta)/(cone*cone))*visibility;
            // Soft halo around the nearest visible ceiling luminaires.
            vec3 toLamp=samplePos-uCamera-vec3(delta.x,samplePos.y-3.35,delta.y);
            float lampDepth=dot(toLamp,ray);
            vec3 miss=toLamp-ray*lampDepth;
            float radius2=dot(miss,miss);
            float inFront=(1.-smoothstep(depth,depth+.27,lampDepth))*(1.-smoothstep(1.15,2.,max(abs(delta.x),abs(delta.y))));
            color+=aqua*.30*pool*exp(-radius2*3.4)*inFront*visibility;

          }
        }
        // The power-up lights the whole corridor independently of battery charge.
        if(uBoost>.5){
          vec3 fill=base*vec3(1.,.95,.88)*speck*(.92+.16*n.y);
          color=color*1.27+fill*(1.-.72*fog);
        }else color*=.80;
        if(uBlind>.5)color*=.016;
        gl_FragColor=vec4(color,1.);}`;
    const compile=(type,source)=>{let s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s};
    const prog=gl.createProgram();gl.attachShader(prog,compile(gl.VERTEX_SHADER,vert));gl.attachShader(prog,compile(gl.FRAGMENT_SHADER,frag));gl.linkProgram(prog);if(!gl.getProgramParameter(prog,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(prog));gl.useProgram(prog);
    this.attrs=['aPos','aNorm','aColor','aKind','aUV'].map(k=>gl.getAttribLocation(prog,k));this.u={};
    for(const k of ['Portrait','Blind','Stride','Camera','Forward','Actor','Model','Band','Light','Lens','Aspect','Scale','Near','Yaw','Moving','Heading','Time','Fade','Atlas','WallArt','Board','Hip','Form','Boost','Drop'])this.u[k]=gl.getUniformLocation(prog,'u'+k);
    this.atlas=this.makeAtlas();this.world=this.buffer(world);this.animalBuffers=[];this.decalBuffer=gl.createBuffer();
    this.inkBuffer=gl.createBuffer();this.boardBuffer=gl.createBuffer();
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
  buffer(data){const gl=this.gl,b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,data instanceof Float32Array?data:new Float32Array(data),gl.STATIC_DRAW);return {b,count:data.length/12}}
  bind(b){const gl=this.gl;gl.bindBuffer(gl.ARRAY_BUFFER,b);[3,3,3,1,2].forEach((size,i)=>{let a=this.attrs[i];gl.enableVertexAttribArray(a);gl.vertexAttribPointer(a,size,gl.FLOAT,false,48,[0,12,24,36,40][i])})}
  makeAtlas(){
    const c=document.createElement('canvas');c.width=1024;c.height=256;const g=c.getContext('2d');
    const panels=[['↓','返回出口'],['◇','地图道具'],['01','SECTOR'],['EXIT','出口']];
    panels.forEach(([icon,label],i)=>{let x=i*256;if(i<2){paintExitSign(g,x,i===0);return}g.fillStyle=i===3?'#a8bd92':'#9e9b82';g.textAlign='center';g.font='bold '+(i===3?65:100)+'px Arial';g.fillText(icon,x+128,133);g.font='bold 30px '+getComputedStyle(document.body).fontFamily;g.fillText(label,x+128,184);g.fillRect(x+70,202,116,3)});
    const gl=this.gl,t=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,t);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,c);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);return t;
  }
  drawBoard(w){
    const {gl,u}=this;
    if(!this.boardTexture){
      const c=document.createElement('canvas');c.width=c.height=1024;
      const g=c.getContext('2d');
      const steel=g.createLinearGradient(0,0,0,1024);
      steel.addColorStop(0,'#151c29');steel.addColorStop(.35,'#48576a');steel.addColorStop(1,'#151f32');
      g.fillStyle=steel;g.fillRect(0,0,1024,1024);
      for(let i=0;i<8;i++){
        g.fillStyle='#070e19';g.fillRect(i*128,0,6,1024);
        g.fillStyle='#546079';g.fillRect(i*128+6,0,3,1024);
      }
      for(const y of [80,473,929]){
        g.fillStyle='#111722';g.fillRect(0,y-8,1024,78);
        g.fillStyle='#f8ad33';
        for(let i=-1;i<10;i++){
          g.beginPath();g.moveTo(i*128,y);g.lineTo(i*128+62,y);
          g.lineTo(i*128+110,y+60);g.lineTo(i*128+48,y+60);g.fill();
        }
      }
      g.fillStyle='#101521';g.fillRect(16,156,992,300);
      g.strokeStyle='#ffa733';g.lineWidth=10;g.strokeRect(24,163,976,286);
      g.textAlign='center';g.textBaseline='middle';
      g.font='900 183px "Microsoft YaHei","Noto Sans SC",sans-serif';
      g.fillStyle='#fff1be';g.fillText('o(￣▽￣)ｄ',512,304,922);
      for(const x of [45,979])for(const y of [184,428,577,898]){
        g.fillStyle='#91a5bb';g.beginPath();g.arc(x,y,9,0,Math.PI*2);g.fill();
      }
      this.boardTexture=gl.createTexture();
      gl.uniform1i(u.Board,2);gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D,this.boardTexture);
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,c);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
      gl.activeTexture(gl.TEXTURE0);
    }
    this.bind(this.boardBuffer);
    if(this.board!==w){
      const data=[];
      for(const [s,y] of [[-1,3.35],[1,3.35],[1,0],[-1,3.35],[1,0],[-1,0]]){
        data.push(w.x-s*w.fz*w.half,y,w.z+s*w.fx*w.half,-w.fx,0,-w.fz,1,1,1,13,(s+1)*.5,y?0:1);
      }
      gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(data),gl.DYNAMIC_DRAW);
      this.board=w;
    }
    gl.drawArrays(gl.TRIANGLES,0,6);
  }
  static buildWorld(){
    const a=[],wall=[.52,.53,.47],stone=[.32,.34,.30],metal=[.28,.30,.26],dark=[.17,.19,.17];
    const floorColor=[.46,.47,.40];
    const size=Maze.extent,mid=size/2;
    box(a,mid,-.1,mid,size,.2,size,floorColor,1);box(a,mid,Maze.ceiling+.09,mid,size,.18,size,[.31,.33,.28],0);
    const thickness=Maze.wallThickness,outer=thickness+2*Maze.trimDepth;
    for(const w of Maze.segments){
      const h=w.axis==='h',x=w.x+(h?2:0),z=w.z+(h?0:2);
      box(a,x,1.8,z,h?Maze.tile+thickness:thickness,3.6,h?thickness:Maze.tile+thickness,wall,0);
      box(a,x,.14,z,h?Maze.tile+outer:outer,.28,h?outer:Maze.tile+outer,stone,2);
      box(a,x,3.18,z,h?Maze.tile+outer:outer,.15,h?outer:Maze.tile+outer,dark,2);
      for(const d of [-1,1]){
        const side=(thickness/2+.016)*d;
        // Framed wall bays, hazard paint and a narrow beacon housing.
        const trim=(along,y,length,height,depth,col,k=2)=>{
          const out=d*(thickness/2+depth*.5+.001);
          box(a,x+(h?along:out),y,z+(h?out:along),h?length:depth,height,h?depth:length,col,k);
        };
        trim(0,1.75,.33,2.96,.038,dark);
        trim(0,1.02,.28,.56,.043,stone,10);
        if((h?x:z)%8===2){
          trim(0,2.35,.25,.49,.042,metal);
          trim(0,2.35,.145,.335,.044,metal,11);
        }
        trim(0,.32,4,.042,.044,metal);
        // Angled brackets follow solid walls, leaving each junction open.
        const bracket=(lateral,y,offset)=>[x+(h?lateral:d*(thickness/2+offset)),y,z+(h?d*(thickness/2+offset):lateral)];
        const lower=[bracket(-.14,2.74,.04),bracket(.14,2.74,.04)];
        const upper=[bracket(-.14,3.50,.71),bracket(.14,3.50,.71)];
        quad(a,lower[0],lower[1],upper[1],upper[0],h?[0,-.66,d*.75]:[d*.75,-.66,0],metal,2);
        for(let i=0;i<2;i++){
          const offset=(2*i-1)*.14;
          quad(a,lower[i],upper[i],bracket(offset,3.50,.04),lower[i],h?[2*i-1,0,0]:[0,0,2*i-1],stone,2);
        }
        box(a,x+(h?0:side),2.87,z+(h?side:0),h?4.02:.055,.045,h?.055:4.02,metal,2);
        box(a,x+(h?0:side),2.77,z+(h?side:0),h?4.02:.055,.033,h?.055:4.02,metal,2);
      }
      box(a,w.x,1.78,w.z,h?.20:outer,3.56,h?outer:.20,stone,0);
    }
    for(let z=0;z<Maze.N;z++)for(let x=0;x<Maze.N;x++){
      const X=x*4+2,Z=z*4+2;
      box(a,X,3.46,Z-1.8,4,.20,.17,metal,2);
      box(a,X+.6,3.43,Z,.065,.065,4,metal,2);
      if((x+z)%2===0){
        box(a,X,3.46,Z,1.18,.18,.32,dark,2);box(a,X,3.357,Z,1.02,.025,.19,[.35,.93,1],3);
      }
    }
    // Wall stencils. Neither starting point is an exit.
    for(const w of Maze.segments){
      if(w.axis==='h'&&((w.line+w.i*3)%9===3)){const x=w.x+1.05,z=w.z-thickness/2-.003;quad(a,[x,2.07,z],[x-.96,2.07,z],[x-.96,1.11,z],[x,1.11,z],[0,0,-1],[.4,.4,.34],4,2);}
    }
    this.addPrints(a,wall,floorColor);return a;
  }
  static addPrints(vertices,wallColor,floorColor){
    const images=WALL_ART.sizes.map((_,index)=>index);
    const height=Maze.ceiling*.75; // Clear height up to the underside of the ceiling.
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
  // Portraits use the game mesh, with the same palette, scarf and lamp.
  portrait(canvas,animal,id,yaw,head=false){
    const {gl,u}=this,size=canvas.width;
    if(this.canvas.width!==size||this.canvas.height!==size)this.canvas.width=this.canvas.height=size;
    gl.viewport(0,0,size,size);
    gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    gl.uniform1f(u.Portrait,head?2:1);gl.uniform1f(u.Moving,1);
    this.drawAnimal({animal,id,x:0,z:0,dir:0,yaw,lamp:true},0);
    const ctx=canvas.getContext('2d');
    ctx.clearRect(0,0,size,size);ctx.drawImage(this.canvas,0,0);
    gl.uniform1f(u.Portrait,0);gl.clearColor(.005,.007,.006,1);
    this.cameraActor=null;
  }
  renderIfChanged(p,t,other,blind=false){
    const stride=Math.sin(p.gait),illusion=p.illusion;
    const [fx,fz]=Maze.facing(p.dir,p.yaw);
    const dx=other.x-p.x,dz=other.z-p.z;
    const front=p.keys.has(p.control.front)&&!blind;
    const along=dx*fx+dz*fz;
    const peer=front?(along<=0&&dx*dx+dz*dz<24*24?other:null):
      p.ghost??(along>-4&&dx*dx+dz*dz<24*24?other:null);
    const peerPose=peer?[peer.x,peer.z,peer.dir,peer.yaw,peer.gait,peer.lamp,peer.animal,actorForm(peer)].join('/'):null;
    const peerChanged=this.peerPose!==peerPose;
    this.peerPose=peerPose;
    const c=this.canvas;
    // Also draw the first clean frame once the last fleck has faded.
    const fading=(!!p.burst||p.blockerBursts.length>0)&&!blind&&!front;
    // Redraw during free fall and once at rest, even with both players idle.
    const falling=p.blockers.length>0&&t*1000<p.blockers[p.blockers.length-1].lands;
    const changed=this.form!==actorForm(p)||this.wall!==p.wall||falling||this.falling||fading||this.hadBurst||this.blockers!==p.blockers||this.blind!==blind||this.front!==front;
    this.falling=falling;this.hadBurst=fading;
    this.form=actorForm(p);this.wall=p.wall;
    this.front=front;
    this.blockers=p.blockers;this.blind=blind;
    const moving=changed||this.light!==p.lamp||this.cameraActor!==p||this.drawX!==p.x||this.drawZ!==p.z||
      this.drawYaw!==p.yaw||this.lastStride!==stride;
    if(!peerChanged&&!moving&&!illusion&&!this.hadIllusion&&!this.cameraSettling&&!this.artChanged&&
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
        this.pixelBudget=Math.min(this.maxPixels,Math.max(360*240,this.pixelBudget*factor));
        this.lastBudgetChange=t;this.fastFrames=this.slowFrames=0;
      }
    }
    this.lastDrawTime=t;
    this.render(p,stride,t,illusion,peer);
  }
  render(p,stride,t,illusion,peer){
    const gl=this.gl,c=this.canvas,u=this.u;
    this.cssWidth=c.clientWidth;this.cssHeight=c.clientHeight;this.dpr=window.devicePixelRatio;
    const ratio=Math.min(this.dpr||1,1.35,Math.sqrt(this.pixelBudget/Math.max(1,this.cssWidth*this.cssHeight)));
    const width=Math.max(1,Math.round(this.cssWidth*ratio)),height=Math.max(1,Math.round(this.cssHeight*ratio));
    this.drawX=p.x;this.drawZ=p.z;this.drawYaw=p.yaw;this.hadIllusion=!!illusion;this.artChanged=false;
    if(c.width!==width||c.height!==height){c.width=width;c.height=height;gl.viewport(0,0,width,height)}
    const [fx,fz]=Maze.facing(p.dir,p.yaw);
    // Ease towards the outer shoulder when two silhouettes would overlap.
    // Test the entire offset ray, including the corner directly behind the actor.
    let target=0;
    const obstacle=p.blockers[0]??p.blockerBursts[0];
    const subject=this.front?null:(obstacle??peer);
    if(subject){
      const dx=subject.x-p.x,dz=subject.z-p.z,along=dx*fx+dz*fz;
      if(along>0&&along<12&&Maze.clearPath(p,subject)){
        const across=dx*fz-dz*fx;
        if(obstacle){
          // Offset the chase camera enough to see the body on the floor.
          // Keep the same shoulder through the ink burst, even at a standstill.
          const side=Math.abs(across)<.15?Math.sign(this.shoulder)||1:Math.sign(across);
          const reach=Math.min(.72,1.16/Maze.cameraDistance(p,fx,fz));
          target=side*reach*Math.min(1,(12-along)/5)*Math.min(1,Math.max(0,1.65-Math.abs(across)));
        }else{
          target=(p.id===0?-1:1)*.32*Math.min(1,(12-along)/4)*Math.max(0,1-Math.abs(across)/1.65);
        }
      }
    }
    const old=this.cameraActor===p?this.shoulder:0;
    const blend=1-Math.exp(-5*Math.min(.08,Math.max(0,t-(this.cameraTime??t))));
    this.shoulder=old+(target-old)*blend;
    const backX=fx-fz*this.shoulder,backZ=fz+fx*this.shoulder;
    const clearance=wallRay(p.wall,p,-backX,-backZ,Maze.cameraDistance(p,backX,backZ));
    // Retract immediately at a wall and ease back out once the corner is clear.
    const tracking=this.cameraActor===p;
    const dist=tracking&&clearance>this.followDistance
      ? clearance-(clearance-this.followDistance)*Math.exp(-6*Math.max(0,t-this.cameraTime))
      : clearance;
    this.cameraSettling=clearance-dist>.001||Math.abs(target-this.shoulder)>.001;
    this.cameraActor=p;this.followDistance=dist;this.cameraTime=t;
    // Open the view and tilt down when the wall forces the lens near the ears.
    const close=Math.max(0,Math.min(1,(2.8-dist)/1.55));
    const portrait=this.front?Maze.frontCamera(p):null;
    const giant=!!p.boostUntil,tiny=!!p.tinyUntil;
    if(portrait){
      if(giant)portrait.eye=1.54;
      if(tiny)portrait.eye=.61;
      const d=wallRay(p.wall,p,fx,fz,Math.hypot(portrait.x-p.x,portrait.z-p.z));
      portrait.x=p.x+fx*d;portrait.z=p.z+fz*d;
    }
    const pitch=portrait?portrait.pitch:(tiny?-.26:giant?-.18:-.145)-.22*close-.13*(illusion?illusion.look:0);
    const aspect=width/height,scale=portrait?(giant?1.48:1.92)*Math.min(1,aspect/.86):
      Math.max(.85,(giant?1.55:1.82)*dist/3.25)*Math.min(1,Math.max(.68,aspect/1.15));
    const eyeHeight=(giant?2.19:tiny?.96:1.57)+dist*.145+.34*Math.max(0,1-dist/1.65);
    const near=Math.min(.055,.085/Math.hypot(1,aspect/scale,1/scale));
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    gl.uniform1f(u.Blind,this.blind?1:0);
    this.light=p.lamp;gl.uniform1f(u.Light,p.lamp||giant?1:0);gl.uniform1f(u.Boost,giant?1:0);
    if(portrait)gl.uniform3f(u.Camera,portrait.x,portrait.eye,portrait.z);
    else gl.uniform3f(u.Camera,p.x-backX*dist,eyeHeight,p.z-backZ*dist);
    const viewCos=(portrait?-1:1)*Math.cos(pitch);
    gl.uniform3f(u.Forward,fx*viewCos,Math.sin(pitch),fz*viewCos);
    gl.uniform3f(u.Heading,fx,0,fz);gl.uniform3f(u.Actor,p.x,0,p.z);gl.uniform1f(u.Yaw,Math.atan2(fx,fz));gl.uniform1f(u.Aspect,aspect);gl.uniform1f(u.Scale,scale);gl.uniform1f(u.Near,near);gl.uniform1f(u.Time,t);gl.uniform1f(u.Moving,0);gl.uniform1f(u.Fade,1);
    this.bind(this.world.b);gl.drawArrays(gl.TRIANGLES,0,this.world.count);
    if(p.wall)this.drawBoard(p.wall);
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
    gl.uniform1f(u.Moving,1);
    this.lastStride=stride;
    if(!this.blind&&!portrait)this.drawAnimal(p,stride);
    if(peer)this.drawAnimal(peer,Math.sin(peer.gait));
    if(p.blockers.length){
      const shadows=[];
      gl.uniform1f(u.Moving,2);
      for(const b of p.blockers){
        if(portrait&&(b.x-p.x)*fx+(b.z-p.z)*fz>0)continue;
        const pose=fallPose(b,t*1000);
        this.drawAnimal(b,0,pose);
        // The contact shadow lengthens as the body rolls onto its side.
        const length=.56+.49*Math.abs(Math.sin(pose.angle));
        const opacity=.60/(1+pose.y-b.rest);
        for(const [u,v] of [[-1,-1],[1,-1],[1,1],[-1,-1],[1,1],[-1,1]]){
          shadows.push(b.x+b.ax*u*length-b.az*v*.56,.014,b.z+b.az*u*length+b.ax*v*.56,
            0,1,0,opacity,0,0,14,u,v);
        }
      }
      if(shadows.length)this.drawTranslucent(new Float32Array(shadows));
    }
    if(this.hadBurst){
      if(p.burst)this.drawBurst(p.burst,t,fx,fz);
      for(const event of p.blockerBursts)this.drawBurst(event,t,fx,fz);
    }
    if(portrait){
      // Only the local model is redrawn here, never geometry beyond the wall.
      gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.uniform3f(u.Camera,portrait.actorX,portrait.eye,portrait.actorZ);
      gl.uniform1f(u.Moving,3);
      this.drawAnimal(p,stride);
    }
  }
  drawBurst(event,t,fx,fz){
    const age=(t*1000-event.start)/burstDuration;
    if(age<0||age>=1)return;
    this.drawTranslucent(inkBurst(event,age,fx,fz));
  }
  drawTranslucent(data){
    const {gl,u}=this;
    gl.uniform1f(u.Moving,0);
    this.bind(this.inkBuffer);
    gl.bufferData(gl.ARRAY_BUFFER,data,gl.STREAM_DRAW);
    // Respect the depth of the player, walls and other animals.
    gl.depthMask(false);gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(gl.TRIANGLES,0,data.length/12);
    gl.disable(gl.BLEND);gl.depthMask(true);
  }
  drawAnimal(p,stride,drop=null){
    const {gl,u}=this;
    const [fx,fz]=Maze.facing(p.dir,p.yaw);
    gl.uniform1f(u.Lens,p.lamp?1:0);
    gl.uniform3f(u.Model,p.x,drop?drop.y:0,p.z);
    if(drop)gl.uniform3f(u.Drop,Math.cos(drop.angle),Math.sin(drop.angle),p.pivot);
    else gl.uniform3f(u.Drop,1,0,0);
    gl.uniform1f(u.Yaw,Math.atan2(fx,fz));
    gl.uniform3fv(u.Band,p.id===2?[1,.15,.24]:p.id===0?[1,.315,.055]:[.21,.96,.83]);
    gl.uniform1f(u.Stride,stride);
    const form=actorForm(p);
    gl.uniform1f(u.Form,form==='strong'?1:form==='tiny'?-1:0);
    gl.uniform1f(u.Hip,form==='strong'?.49:form==='tiny'?.06:.33);
    const key=form==='tiny'?'tiny':form+p.animal;
    const mesh=this.animalBuffers[key]??=this.buffer(Animals.mesh(p.animal,form));
    this.bind(mesh.b);gl.drawArrays(gl.TRIANGLES,0,mesh.count);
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
function limb(a,p,q,r1,r2,col,k=5){const d=norm(q.map((v,i)=>v-p[i])),u=norm(cross(d,[1,0,0])),v=cross(u,d);const ring=(c,r)=>Array.from({length:10},(_,i)=>c.map((n,j)=>n+r*(u[j]*Math.cos(i*Math.PI/5)+v[j]*Math.sin(i*Math.PI/5))));rings(a,[ring(p,r1),ring(q,r2),ring(q,.001)],col,k)}

