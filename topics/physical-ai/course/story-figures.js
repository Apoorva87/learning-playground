// Drawings share one blue object, one amber target and one coordinate frame.
window.drawStoryFigure = function (canvas, id, alternate) {
  const width = canvas.clientWidth || 570;
  const cover = Boolean(canvas.dataset.cover);
  const height = cover ? width*.60 : Math.max(220, Math.min(365,width*.62));
  const ratio = Math.min(2,window.devicePixelRatio || 1);
  canvas.width = width*ratio; canvas.height = height*ratio; canvas.style.height = height+'px';
  const g=canvas.getContext('2d'); g.setTransform(ratio*width/570,0,0,ratio*height/340,0,0);
  const aqua='#7fe0ce',blue='#77adff',gold='#ffd188',white='#e7f4f4',muted='#adc7cb',slate='#1c3e4b';
  const f = alternate ? 1 : 0;
  const fs=cover ? 15 : Math.max(13,11.5*570/width);
  function text(x,y,value,color=white,size=fs,align='left'){
    if(cover && (y<40||y>275))return;
    g.fillStyle=color;g.font='550 '+size+'px system-ui, sans-serif';g.textAlign=align;g.fillText(value,x,y,align==='left'?Math.max(36,552-x):530);g.textAlign='left';
  }
  function line(points,color,weight=2,dash=[]){
    g.beginPath();points.forEach(([x,y],i)=>i?g.lineTo(x,y):g.moveTo(x,y));g.lineWidth=weight;g.strokeStyle=color;g.setLineDash(dash);g.stroke();g.setLineDash([]);
  }
  function poly(points,color){
    g.beginPath();points.forEach(([x,y],i)=>i?g.lineTo(x,y):g.moveTo(x,y));g.closePath();g.fillStyle=color;g.fill();
  }
  function rect(x,y,w,h,color){g.fillStyle=color;g.fillRect(x,y,w,h);}
  function disk(x,y,r,color){g.fillStyle=color;g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fill();}
  function cube(x,y,size=16){
    poly([[x,y-size],[x+size,y-size*.47],[x,y],[x-size,y-size*.47]],'#a9caff');
    poly([[x-size,y-size*.47],[x,y],[x,y+size],[x-size,y+size*.48]],'#659be9');
    poly([[x,y],[x+size,y-size*.47],[x+size,y+size*.48],[x,y+size]],'#335fa7');
  }
  function gripper(x,y){
    line([[x,y-65],[x,y-28]],'#a5c1c6',13);
    line([[x-20,y+7],[x-20,y-17],[x-9,y-29],[x+9,y-29],[x+20,y-17],[x+20,y+7]],'#b5cccd',5);
  }
  function grid(x,y,w,h,dx,dy) {
    for(let i=0;i<=w;i+=dx)line([[x+i,y],[x+i,y+h]],'#315260',.8);
    for(let i=0;i<=h;i+=dy)line([[x,y+i],[x+w,y+i]],'#315260',.8);
  }
  function arrow(x,y,ex,ey,col){
    line([[x,y],[ex,ey]],col,2.5);
    const a=Math.atan2(ey-y,ex-x);
    poly([[ex,ey],[ex-10*Math.cos(a-.43),ey-10*Math.sin(a-.43)],[ex-10*Math.cos(a+.43),ey-10*Math.sin(a+.43)]],col);
  }
  function panelTitle(value){text(28,36,value,muted,fs);}
  function tray(x,y){g.strokeStyle=gold;g.lineWidth=3;g.strokeRect(x-26,y-19,52,38);}
  function bench(){
    panelTitle(f?'Joint space':'Camera frame');
    const p=(x,y,z)=>[273+x*1.13-y*.66,226+x*.22+y*.38-z*.98];
    const quad=(coords,color)=>poly(coords.map(a=>p(...a)),color);
    quad([[-130,-78,0],[160,-78,0],[160,75,0],[-130,75,0]],'#284c59');
    for(let x=-125;x<=160;x+=15)line([p(x,-78,0),p(x,75,0)],'#41626d',1);
    for(let y=-75;y<=75;y+=15)line([p(-130,y,0),p(160,y,0)],'#41626d',1);
    const base=p(-80,5,0),s=p(-80,5,30),e=p(-110,-10,145),w=p(20,13,78),h=p(29,21,40),b=p(29,21,12);
    const camera=p(110,-40,133),foot=p(110,-40,0);
    line([foot,camera],'#74939b',10);rect(camera[0]-16,camera[1]-5,35,16,'#c2d4d3');disk(camera[0]-11,camera[1]+8,6,'#182e39');
    if(!f)poly([camera,[b[0]-41,b[1]+14],[b[0]+44,b[1]+21]],'rgba(125,225,206,.20)');
    g.lineCap='round';line([base,s],'#90a5a9',33);
    for(const [aa,bb,ww] of [[s,e,23],[e,w,19],[w,h,11]]){
      line([aa,bb],'#53727e',ww+6);line([aa,bb],'#bbced0',ww);
      line([[aa[0]-2,aa[1]-3],[bb[0]-2,bb[1]-3]],'#edf3eb',ww*.32);
    }
    for(const [xx,yy] of [s,e,w]){disk(xx,yy,12,'#92aab3');disk(xx,yy,7,'#365864');disk(xx,yy,3,f?gold:'#b9cfcd');}
    const [gx,gy]=h;line([[gx-12,gy+19],[gx-12,gy+4],h,[gx+12,gy+4],[gx+12,gy+19]],'#cddcd7',4);
    const cc=p(113,0,1);
    line([[-25,-15],[25,-15],[25,15],[-25,15],[-25,-15]].map(([x,y])=>[cc[0]+x,cc[1]+y*.65]),gold,2);
    cube(...b,13);
    if(f){text(55,98,'q₂',gold);line([[82,94],e],gold,1);text(75,218,'q₁',gold);line([[96,213],s],gold,1);}
    else {text(387,64,'RGB',aqua);line([[404,70],camera],aqua,1);}
    text(28,311,f?'Angles → gripper pose':'Pixels → observation');
  }
  function signal(){
    panelTitle('Carry distance from pickup');const x=v=>68+v*36;
    grid(68,83,432,165,36,33);line([[68,249],[500,249]],muted);
    [0,3,6,9,12].forEach(v=>text(x(v),276,String(v),muted,fs,'center'));
    text(530,276,'cm',muted);tray(x(12),200);
    if(id==='state'){
      const center=f?5:6,sigma=f?1:.447;
      const shape=[];for(let i=0;i<=132;i++){const n=i/11;shape.push([x(n),244-114*Math.exp(-.5*((n-center)/sigma)**2)]);}
      poly([[x(0),244],...shape,[x(12),244]],'rgba(124,224,207,.18)');line(shape,aqua,3);
      line([[x(center),132],[x(center),244]],aqua,1,[3,4]);cube(x(center),124,13);
      text(28,316,'x = '+center.toFixed(2)+' cm     σ = '+(f?'1.00':'0.45')+' cm',aqua);
    } else {
      const end=f?9:10;cube(x(6),196);arrow(x(6)+22,193,x(end)-19,193,gold);
      g.globalAlpha=.73;cube(x(end),196);g.globalAlpha=1;
      text(x(6),155,'6 cm',white,fs,'center');text(x(end),155,end+' cm',gold,fs,'center');
      text(28,316,f?'6 + 0.75 × 4 = 9 cm':'6 + 1.00 × 4 = 10 cm',aqua);
    }
  }
  function camera(){
    panelTitle(id==='marigold'?(f?'Estimated relative depth':'Illustrated RGB frame'):(f?'Two descriptors per patch':'Vision input   224 × 224'));
    const sx=46,sy=62,n=13;rect(sx,sy,208,208,slate);
    for(let j=0;j<16;j++)for(let i=0;i<16;i++){
      const onBlock=i>=5 && i<=8 && j>=5 && j<=8, onTray=i>10 && j>8 && j<14;
      let col=onBlock?'#568ff3':onTray?'#b5a57c':'#446069';
      if(id==='marigold' && f) col=onBlock?'#d5f1de':onTray?'#8fbcaf':'#48685e';
      rect(sx+i*n,sy+j*n,n-.7,n-.7,col);
    }
    const bx=sx+6*n,by=sy+6*n;g.strokeStyle=gold;g.lineWidth=2;g.strokeRect(bx,by,n,n);
    arrow(271,162,312,162,muted);
    if(id==='marigold'){
      for(let j=0;j<12;j++)for(let i=0;i<12;i++){
        const block=i>=4 && i<=6 && j>=4 && j<=6;
        const tone= f ? (block?195:i>8&&j>6?141:83):Math.floor(65+43*Math.sin(i*4+j*9));
        rect(330+14*i,78+14*j,14,14,'rgb('+tone+','+(tone+16)+','+(tone+18)+')');
      }
      text(28,309,f?'Relative ordering needs a metric anchor.':'The depth sample begins in noise.',aqua);
    }else{
      for(let row=0;row<9;row++)for(let col=0;col<12;col++){
        const color=col<6?'#76b5c7':'#b399cf';g.globalAlpha=.4+.55*Math.abs(Math.sin(row*2+col));rect(330+col*14,77+row*17,12,14,color);
      }g.globalAlpha=1;text(330,264,f?'2,176 features':'Patch descriptors',aqua);
      text(28,309,'256 spatial positions',white);
    }
  }
  function route(){
    panelTitle(id==='planning'?'Feasibility in table coordinates':'A candidate as a sequence of positions');
    grid(47,62,467,198,39,33);const a=[84,183],b=[486,183];tray(...b);
    rect(257,144,57,68,'#b78362');line([[257,144],[314,144]],gold,3);text(285,133,'Fixture',gold,fs,'center');
    const pts=id==='diffuser' && !f ? [a,[135,102],[185,217],[210,98],[287,231],[341,118],[375,211],[439,127],b]:
      f?[a,[180,183],[216,103],[353,103],[397,183],b]:[a,b];
    line(pts,f?aqua:gold,3,f?[]:[6,4]);pts.forEach(p=>disk(...p,4,f?aqua:gold));cube(...a,13);
    text(28,309,f?'A candidate goes around the fixture.':id==='diffuser'?'A noisy trajectory has no guarantee of feasibility.':'The direct candidate intersects the fixture.',white);
  }
  function slip(){
    panelTitle(id==='evaluation'?'Independent scoring view':'Observe the grasp');
    grid(55,88,455,162,35,27);const gy=133;
    const cx=id==='evaluation'?372:293;gripper(cx,gy);
    const targetX=id==='evaluation'?cx:442;tray(targetX,235);
    const by=f?(id==='evaluation'?226:204):gy+9;
    cube(cx+(f&&id!=='evaluation'?22:0),by,17);
    if(f){line([[cx+3,gy+23],[cx+8,by-20]],gold,2,[4,5]);}
    text(28,309,id==='evaluation'?(f?'Outcome: block settled inside tray':'Decision: wait for the object to settle'):(f?'Observation: object separated from gripper':'Observation: object follows gripper'),aqua);
  }
  function clocks(){
    panelTitle('Image capture to target consumption');const x=v=>62+v*4.4;
    grid(62,74,440,164,44,32);const end=f?94:44;
    [[0,6,102,'#8bc8ca'],[6,end-3,149,blue],[end-3,end,195,gold]].forEach(([a,b,y,c])=>rect(x(a),y,x(b)-x(a),13,c));
    line([[x(80),71],[x(80),233]],gold,1,[4,4]);text(x(80),58,'80 ms limit',gold,fs,'center');
    text(61,263,'0 ms',muted);text(501,263,'100 ms',muted,fs,'right');
    text(28,310,end+' ms at the servo',f?gold:aqua);
  }
  function rows(){
    const train=id==='training';panelTitle(train?'Read one recorded transition':'Action coordinates by time');
    if(train){
      const labels=f?['State at t','Command at t','State at t+1']:['View at t','Task at t','Command at t'];
      labels.forEach((name,i)=>{const x=57+i*164;rect(x,100,130,100,'#284b56');text(x+65,231,name,muted,fs,'center');
        if(i===0 || (f && i===2)){cube(x+49+(i===2?32:0),149,16);}else if(name==='Task at t'){text(x+65,156,'“carry”',gold,20,'center');}else arrow(x+29,152,x+99,152,blue);
        if(i<2)arrow(x+132,151,x+159,151,muted);
      });text(28,309,f?'Learn to predict the outcome.':'Learn to imitate the command.',aqua);
    }else{
      const cols=f?8:1;for(let j=0;j<7;j++)for(let i=0;i<cols;i++){
        g.globalAlpha=.3+.65*Math.abs(Math.cos(j+.5*i));rect(95+i*42,70+j*24,34,17,blue);
      }g.globalAlpha=1;text(95,268,f?'8 proposed instants':'One decision time',muted);
      text(28,310,f?'Several time slots × action coordinates':'One time slot × action coordinates',aqua);
    }
  }
  const bg=g.createLinearGradient(0,0,570,340);bg.addColorStop(0,'#244651');bg.addColorStop(1,'#132d3a');
  g.fillStyle=bg;g.fillRect(0,0,570,340);
  if(id==='body')bench();
  else if(id==='state'||id==='world')signal();
  else if(id==='marigold'||id==='openvla')camera();
  else if(id==='planning'||id==='diffuser')route();
  else if(id==='control')clocks();
  else if(id==='safety-model'||id==='evaluation')slip();
  else if(id==='dreamer')imagine();
  else rows();
  // Two small camera frames: what the model imagined before the frame, and what arrived.
  function imagine(){
    panelTitle(f?'Observed frame at the next tick':'Imagined frame from the prior');
    const x=v=>70+v*35, frame=(left,top,w,h)=>{rect(left,top,w,h,'#203f4b');g.strokeStyle='#4d6f78';g.lineWidth=1.5;g.strokeRect(left,top,w,h);};
    frame(48,70,472,170);grid(48,70,472,170,39,34);
    line([[x(0),205],[x(12),205]],'#5d7f86',1,[4,5]);
    g.fillStyle='#e9c9ae';g.beginPath();g.ellipse(x(6),205,52,14,0,0,Math.PI*2);g.fill();text(x(6),178,'fixture',muted,fs,'center');
    tray(x(12),205);text(x(0),262,'0',muted,fs,'center');text(x(6),262,'6',muted,fs,'center');text(x(12),262,'12 cm',muted,fs,'center');
    const imagined=9.63, observed=8.01;
    g.globalAlpha=f?.35:1;cube(x(imagined),205,15);g.globalAlpha=1;
    text(x(imagined),146,'imagined '+imagined+' cm',gold,fs,'center');
    if(f){
      cube(x(observed),205,15);text(x(observed),128,'observed '+observed+' cm',aqua,fs,'center');
      arrow(x(imagined)-20,232,x(observed)+18,232,gold);text(x(9),252,'surprise',gold,fs,'center');
    }
    text(28,309,f?'Surprise at this tick: 13.88 nats (2.90 one tick earlier).':'Prior only: the learned model expects 9.63 cm.',aqua);
  }
};
