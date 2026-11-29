// An orthographic drawing of the teaching case. Poses illustrate the loop.
(() => {
  const canvas = document.getElementById('bench');
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const W = 780, H = 400;
  const project = ([x,y,z]) => [375 + 1.55*x - 1.08*y, 245 + .44*x + .62*y - 1.18*z];
  const stages = [
    ['Observe','The camera sees the block. Encoders report the arm’s joint positions.'],
    ['Decide','The policy selects a grasp target from the observation and instruction.'],
    ['Act','The gripper carries the block toward the tray as the controller tracks its target.'],
    ['Check','A new observation checks whether the released block is inside the tray.']
  ];
  let stage = 0;
  function poly(points, fill, stroke) {
    ctx.beginPath();
    points.map(project).forEach(([x,y],i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    if (stroke) {ctx.strokeStyle=stroke;ctx.lineWidth=1;ctx.stroke();}
  }
  function line(a,b,color,width=1) {
    const [x,y]=project(a), [u,v]=project(b);
    ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();
  }
  function box(x,y,z,w,d,h,colors) {
    const X=x+w,Y=y+d,Z=z+h;
    poly([[x,Y,z],[X,Y,z],[X,Y,Z],[x,Y,Z]],colors[1]);
    poly([[X,y,z],[X,Y,z],[X,Y,Z],[X,y,Z]],colors[2]);
    poly([[x,y,Z],[X,y,Z],[X,Y,Z],[x,Y,Z]],colors[0]);
  }
  function cylinder(x,y,z,r,h,colors) {
    const ring = Array.from({length:48},(_,i)=>[x+r*Math.cos(i*Math.PI/24),y+r*Math.sin(i*Math.PI/24),z+h]);
    const sides = ring.map((a,i) => [a,ring[(i+1)%ring.length]]).sort(([a],[b])=> project(a)[1]-project(b)[1]);
    sides.forEach(([a,b])=>poly([a,b,[b[0],b[1],z],[a[0],a[1],z]],a[0]>x?colors[2]:colors[1]));
    poly(ring,colors[0]);
  }
  function shadow(x,y,rx,ry){
    const [sx,sy]=project([x,y,0]);ctx.beginPath();ctx.ellipse(sx,sy,rx,ry,.1,0,Math.PI*2);ctx.fillStyle='rgba(49,78,85,.12)';ctx.fill();
  }
  function link(a,b,w){
    ctx.lineCap='round';line(a,b,'#526b76',w+4);
    line(a,b,'#8da7b2',w);line([a[0],a[1],a[2]+3],[b[0],b[1],b[2]+3],'#d5e2e6',w*.78);
    line([a[0],a[1],a[2]+5],[b[0],b[1],b[2]+5],'#edf4f4',w*.48);
  }
  function joint(pos,r){
    const [cx,cy]=project(pos);
    for(const [dx,dy,rr,col] of [[2,3,r+1,'#526b76'],[0,0,r,'#c8d8dd'],[-1,-1,r*.73,'#73909e'],[-2,-2,r*.47,'#566f7d'],[-3,-3,r*.2,'#d7e7e9']]){
      ctx.beginPath();ctx.ellipse(cx+dx,cy+dy,rr*.92,rr,-.2,0,2*Math.PI);ctx.fillStyle=col;ctx.fill();
    }
  }
  function label(pos,x,y,caption){
    const [a,b]=project(pos);
    const scale = W / Math.max(canvas.clientWidth, 260);
    ctx.font = '600 ' + Math.max(15, 11*scale) + 'px system-ui';
    const right = x + ctx.measureText(caption).width;
    const edge = a > right ? right + 4 : a < x ? x - 4 : a;
    const baseline = a >= x && a <= right ? y - 16 : y - 5;
    ctx.beginPath();ctx.moveTo(a,b);ctx.lineTo(edge,baseline);ctx.strokeStyle='#587985';ctx.lineWidth=1.2;ctx.stroke();
    ctx.fillStyle='#254951';ctx.fillText(caption,x,y);
  }
  function draw(){
    const ratio = Math.max(1,Math.min(window.devicePixelRatio||1,2));
    canvas.width = W*ratio;canvas.height = H*ratio;ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.fillStyle='#e3eef1';ctx.fillRect(0,0,W,H);
    const slab=['#d5e4e6','#95acb4','#a4bac0'];
    box(-145,-92,-8,300,191,8,slab);
    for(let x=-140;x<=150;x+=15) line([x,-92,.1],[x,99,.1],'#bed2d6');
    for(let y=-90;y<99;y+=15) line([-145,y,.1],[155,y,.1],'#bed2d6');
    // Observer and its field of view.
    const camera=[67,-78,119];
    box(57,-85,1,16,12,114,['#c5d8dc','#839ba5','#617f8d']);
    box(50,-86,109,37,25,23,['#95acb5','#435f6d','#6d8792']);
    box(58,-61,112,16,9,13,['#557382','#223f4d','#304e5e']);
    if(stage===0||stage===3) {
      const target=stage===0?[30,28,0]:[107,5,2];
      poly([camera,[target[0]-20,target[1]+15,1],[target[0]+23,target[1]+13,1]],'rgba(39,139,150,.14)');
      ctx.setLineDash([5,5]);line(camera,[target[0]-20,target[1]+15,1],'#588f96');line(camera,[target[0]+23,target[1]+13,1],'#588f96');ctx.setLineDash([]);
    }
    // The shallow goal tray.
    box(79,-22,0,58,54,4,['#9fbfc3','#668b92','#769ba2']);
    for (const [x,y,w,d] of [[79,-22,58,3],[79,-19,3,48],[134,-19,3,48],[79,29,58,3]]) box(x,y,4,w,d,5,['#648790','#416976','#537b85']);
    const dest = stage===3?[108,5,4]:stage===2?[69,17,46]:[30,30,0];
    shadow(-77,17,68,19);shadow(dest[0],dest[1],19,6);
    cylinder(-77,17,0,34,9,['#8ca6b0','#587480','#708a96']);
    cylinder(-77,17,9,28,19,['#dce6e8','#9bb2bc','#b4c7cd']);
    cylinder(-77,17,28,24,8,['#b6c9cf','#6c8792','#879eaa']);
    const shoulder=[-77,17,46], elbow=[-104,-3,132];
    const wrist=[dest[0]-5,dest[1]-2,(stage===3?80:stage===0?71:dest[2]+53)];
    const tip=[dest[0],dest[1],wrist[2]-25];
    link(shoulder,elbow,31);link(elbow,wrist,24);link(wrist,tip,18);
    joint(shoulder,20);joint(elbow,17);joint(wrist,13);
    cylinder(tip[0],tip[1],tip[2]-5,8,9,['#78939e','#435e69','#597581']);
    box(dest[0]-8,dest[1]-8,dest[2],16,16,16,['#5ba7ff','#246ab2','#184c8d']);
    for(const dir of [-1,1]){
      const gap=stage===2?10:14;
      const pivot=[tip[0]+dir*gap,tip[1],tip[2]-9];
      line(tip,pivot,'#415e6a',6);line(pivot,[pivot[0],pivot[1],pivot[2]-14],'#314e5a',5);
    }
    if(stage===1){ctx.setLineDash([5,4]);line([30,30,19],[30,30,47],'#ae4c25',2);ctx.setLineDash([]);}
    if(stage===2){ctx.setLineDash([5,4]);line(dest,[108,5,4],'#ae4c25',2);ctx.setLineDash([]);}
    label(camera,594,51,'Camera');
    label([-102,-3,131],48,63,'Robot arm');
    label([110,29,7],588,327,'Goal tray');
    label(dest,stage===3?462:332,stage===3?350:338,'Blue block');
    document.getElementById('bench-caption').textContent=stages[stage][1];
    buttons.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===stage)));
  }
  const buttons=stages.map(([name],i)=>{
    const b=document.createElement('button');b.type='button';b.textContent=name;
    b.addEventListener('click',()=>{stage=i;draw()});document.getElementById('bench-steps').append(b);return b;
  });
  draw();
  new ResizeObserver(draw).observe(canvas);
})();
