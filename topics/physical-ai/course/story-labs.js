// Small numerical instruments embedded exactly where the calculation is introduced.
for (const figure of document.querySelectorAll('figure[data-instrument]')) {
  const kind=figure.dataset.instrument;
  const canvas=figure.querySelector('canvas'),control=figure.querySelector('select,input'),out=figure.querySelector('output');
  const g=canvas.getContext('2d');
  function label(x,y,value,col='#274956',size=15){
    g.fillStyle=col;g.font='550 '+size+'px system-ui';g.fillText(value,x,y);
  }
  function line(x1,y1,x2,y2,c,w=2){
    g.beginPath();g.moveTo(x1,y1);g.lineTo(x2,y2);g.strokeStyle=c;g.lineWidth=w;g.stroke();
  }
  function dot(x,y,r,c){g.fillStyle=c;g.beginPath();g.arc(x,y,r,0,2*Math.PI);g.fill();}
  function draw(){
    const w=canvas.getBoundingClientRect().width;if(w<1)return;
    const dpr=Math.min(devicePixelRatio||1,2);
    canvas.width=Math.round(w*dpr);canvas.height=Math.round(canvas.width*.32);
    g.setTransform(canvas.width/640,0,0,canvas.height/205,0,0);
    g.fillStyle='#eef4f0';g.fillRect(0,0,640,205);
    const a='#1b796c',b='#bf713c',muted='#a4bcb9',v=Number(control.value);
    if(kind==='sensors'){
      const rows=[['RGB8',640*480*3*30],['Depth16',640*480*2*30],['7 angles · FP32',7*4*1000]];
      rows.forEach(([name,bytes],i)=>{
        const y=41+55*i;label(20,y,name);line(170,y-6,605,y-6,'#d5e3dc',14);
        line(170,y-6,170+435*bytes/rows[0][1],y-6,i===v?b:muted,14);
        if(i===v)dot(170+435*bytes/rows[0][1],y-6,5,'#804217');
      });
      out.textContent=rows[v][0]+' produces '+(rows[v][1]/1e6).toFixed(3)+' MB/s of example payload. RGB8 and 16-bit depth use 640 × 480 at 30 Hz. Seven float angles arrive at 1 kHz. Protocol headers and extra copies are excluded.';
    }else if(kind==='ik'){
      const distance=v===2?Math.hypot(12,11):Math.hypot(12,6), scale=15, base=202, baseline=102, linkLength=8;
      const reach=Math.min(distance,2*linkLength);
      // Two equal links put the elbow on the perpendicular bisector of the reach.
      const elbowX=base+scale*reach/2;
      const height=scale*Math.sqrt(linkLength**2-(reach/2)**2);
      const elbowY=baseline+(v===0?-height:height);
      const tip=base+scale*reach, target=base+scale*distance;
      line(42,baseline,597,baseline,muted,1);
      line(base,baseline,elbowX,elbowY,a,8);line(elbowX,elbowY,tip,baseline,'#538b94',8);
      dot(base,baseline,9,'#254c57');dot(elbowX,elbowY,9,'#294c54');
      if(tip!==target)dot(tip,baseline,5,'#294c54');
      dot(target,baseline,7,b);
      label(base-75,baseline+28,'Base');label(Math.min(target+12,520),baseline+(v===2?28:6),'Tray '+distance.toFixed(1)+' cm',b);
      label(elbowX+16,elbowY+(v===0?8:-12),'Elbow',a);
      out.textContent=(v===2?'A tray moved to (12, 11) lies 16.3 cm from the shoulder, beyond the two links’ combined 16 cm reach. No elbow angle reaches it.':(v===0?'Upper elbow: q₁ ≈ +59.6°, q₂ ≈ −66.0°.':'Lower elbow: q₁ ≈ −6.5°, q₂ ≈ +66.0°.')+' Both links are 8 cm long and the tray stays at (12, 6) cm.')+' The drawing turns the view so the shoulder-to-tray line runs left to right.';
    }else if(kind==='memory'){
      const steps=['Belief at t','Action','Prior at t+1',v?'Imagine on':'Posterior'];
      steps.forEach((name,i)=>{
        const xx=22+i*155,yy=90;g.fillStyle=i===3?(v?'#f4dfc5':'#bfdfd2'):'#d6e5e1';g.fillRect(xx,yy,135,45);
        label(xx+10,yy+28,name,'#193f47',15);
        if(i<3){line(xx+135,yy+22,xx+153,yy+22,a);line(xx+148,yy+16,xx+154,yy+22,a);}
      });
      if(!v){label(468,37,'New image',b);line(515,47,515,85,b,3);}else{label(323,36,'No new observation',b);line(360,46,360,85,b,3);}
      out.textContent=v?'In imagination, sample the next latent from the action-conditioned prior. Further model errors can accumulate.':'During observation, image features update the prior into a posterior. This state starts the next observed or imagined transition.';
    }else if(kind==='servo'){
      const start=50,end=591;
      label(25,32,'Policy target',a);label(25,122,'Servo updates',a);
      line(start,69,end,69,muted);line(start,152,end,152,muted);
      for(let i=0;i<=20;i++){const x=start+(end-start)*i/20;line(x,140,x,161,'#609589',2);}
      for(let i=0;i<=20;i+=v){const x=start+(end-start)*i/20;dot(x,69,7,b);line(x,78,x,134,'#c3a88d',1);}
      label(38,188,'0 ms');label(552,188,'20 ms');
      out.textContent='In this illustrative 20 ms window a new target arrives every '+v+' ms. The 1 kHz servo takes '+v+' updates per outer-loop interval. It can correct joint error while tracking the same target.';
    }else if(kind==='episode'){
      const rows=[[222,97,233,71],[225.25,89.31,229,83],[227.59,84.53,229,86]];
      const X=value=>98+(value-220)*25,Y=value=>32+(value-70)*5;
      for(let i=0;i<3;i++){
        const [xx,yy]=rows[i];if(i>0)line(X(rows[i-1][0]),Y(rows[i-1][1]),X(xx),Y(yy),muted,2);
        dot(X(xx),Y(yy),5,muted);
      }
      const [xx,yy,tx,ty]=rows[v];line(X(xx),Y(yy),X(tx),Y(ty),b,2);
      dot(X(xx),Y(yy),9,a);dot(X(tx),Y(ty),7,b);
      label(460,87,'● Observed',a);label(460,120,'● Target',b);
      out.textContent='Frame '+v+' at '+(v/10).toFixed(1)+' s · observed ('+xx+', '+yy+') · commanded ('+tx+', '+ty+'). Rounded values from the recorded PushT episode below.';
    }
    canvas.setAttribute('aria-label',out.textContent);
  }
  control.addEventListener('input',draw);
  new ResizeObserver(entries=>{if(entries[0].contentRect.width>0)draw();}).observe(figure);
  draw();
}
