(() => {
  const slider = document.querySelector('#inference');
  function bar(name, start, width) {
    const segment = document.querySelector('[data-bar="'+name+'"]');
    segment.style.left = (100*start/150)+'%';
    segment.style.width = (100*width/150)+'%';
  }
  function update() {
    const compute = Number(slider.value), finish = 6 + compute + 3;
    const margin = 80 - finish;
    document.querySelector('#compute').textContent = compute+' ms';
    bar('prep',0,6); bar('model',6,compute); bar('wire',6+compute,3); bar('budget',0,80);
    document.querySelector('#timing').textContent = 'The target reaches the servo at '+finish+' ms. '+
      (margin < 0 ? 'It is '+(-margin)+' ms too old for this exercise.' : 'It meets the age limit with '+margin+' ms to spare.');
    document.querySelector('#budget').textContent = 'Capture-to-command age = 6 + '+compute+' + 3 = '+finish+' ms. '+
      (finish<=100 ? 'Finished by the next policy slot.' : 'Missed the next policy slot by '+(finish-100)+' ms.');
  }
  slider.addEventListener('input',update);update();
})();
