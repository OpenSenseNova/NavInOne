// Replay the recorded model outputs. Node positions are a diagram, not metric poses.
const layout = [
  [76,100,'couch'], [131,100,'table'], [185,100,'hall'], [185,150,'door'],
  [239,100,'stairs'], [239,42,'hall'], [183,42,'dress'], [127,42,'bed'],
  [71,42,'bath'], [21,42,'dress'], [300,42,'bed'], [21,100,'bath'],
  [46,150,'game'], [104,150,'kitchen']
];
const targets = ['book','table','cup'];
const labels = {move_forward:'Forward',turn_left:'Turn left',turn_right:'Turn right',stop:'Stop'};
const svgNS = 'http://www.w3.org/2000/svg';
const clamp = x => Math.max(0,Math.min(x,1));
const smooth = x => (1-Math.cos(clamp(x)*Math.PI))/2;
function icon(name) {
  const svg=document.createElementNS(svgNS,'svg');
  const use=document.createElementNS(svgNS,'use');
  use.setAttribute('href','#ni-'+name);
  svg.setAttribute('viewBox','0 0 24 24');
  svg.setAttribute('aria-hidden','true');
  svg.append(use);
  return svg;
}

function element(parent, tag, classname, text) {
  const el=document.createElement(tag);
  el.className=classname;
  if (text) el.textContent=text;
  parent.append(el);
  return el;
}

// One short, live caption per decision. Keep it still between changes, including on pause.
function caption(el, symbol, before, emphasis, after='', tone='') {
  const text=before+emphasis+after;
  if(el.textContent===text) return;
  const line=document.createElement('span');
  line.append(before);
  element(line,'strong','',emphasis);
  line.append(after);
  el.dataset.tone=tone;
  el.replaceChildren(icon(symbol),line);
}

function row(el, actions) {
  el.replaceChildren();
  for (const action of actions) {
    const cell=element(el,'span', action);
    cell.title=labels[action];
    cell.append(icon(action));
  }
  el.setAttribute('aria-label',actions.map(a=>labels[a]).join(', '));
}

function highlight(el, current, verdict='') {
  Array.from(el.children).forEach((cell,i)=>{
    cell.classList.toggle('past', i<current);
    cell.classList.toggle('now', i===current);
    if (!cell.classList.contains('stop')) return;
    // Scrubbing back within this chunk must restore the pending stop icon.
    const result=i===current ? verdict : '';
    const symbol=result==='verified'?'check':result==='rejected'?'cross':'stop';
    const use=cell.querySelector('use');
    if (use.getAttribute('href')==='#ni-'+symbol) return;
    use.setAttribute('href','#ni-'+symbol);
    cell.classList.toggle('verified',result==='verified');
    cell.classList.toggle('rejected',result==='rejected');
    cell.title=result ? 'Stop '+result : labels.stop;
  });
}

// One evidence window contains five consecutive observations, each with three views.
function evidence(el, target, index, rejected=false) {
  el.replaceChildren();
  const header=element(el,'div','verdict');
  header.append(icon(target));
  const status=element(header,'span','');
  status.append(icon(rejected?'cross':'check'));
  const strip=element(el,'div','evidence');
  for(let i=0;i<5;i++) {
    const group=element(strip,'span','');
    for(let j=0;j<3;j++) {
      const thumb=element(group,'i','');
      thumb.style.backgroundPosition=(j*50)+'% '+((index*5+i)/14*100)+'%';
    }
  }
  el.classList.toggle('rejected',rejected);
  return p=>{
    el.classList.toggle('decided',p>.76);
    const at=Math.floor(clamp((p-.08)/.65)*5);
    for(let i=0;i<5;i++) strip.children[i].classList.toggle('scanned',i<=at);
  };
}

export function createHarness(panel,data,locate,reduce) {
  const find=s=>panel.querySelector(s);
  const {nodes,chunks,matches,goals}=data.decisions;
  const challenges=document.querySelectorAll('[data-challenge]');
  const memory=find('.memory');
  const plot=find('.memory-plot');
  const connections=find('.connections');
  const compare=find('.association');
  const history=find('.visual-history');
  const actions=find('.action-chunk');
  const bubble=find('.stop-check');
  const cards=find('.decomposition');
  const status=find('.replay-sequence .replay-caption');
  const explorationEnd=chunks[2].step-1;
  const goalButtons=panel.querySelectorAll('.replay-goals button');
  const motion=()=>!reduce.matches;
  let lastChunk, lastRegion, active;
  function select(n) {
    if (active===n) return;
    active=n;
    challenges.forEach((item,i)=>{
      if (i+1===n) item.setAttribute('aria-current','true');
      else item.removeAttribute('aria-current');
    });
  }

  // Keep all node anchors fixed as branches appear. Show only visited regions.
  const markers=nodes.map(({name,step,parent},i)=>{
    const [x,y,symbol]=layout[i];
    let edge;
    if (parent!==null) {
      edge=document.createElementNS(svgNS,'path');
      const [a,b]=layout[parent];
      edge.setAttribute('d','M'+a+' '+b+'L'+x+' '+y);
      edge.setAttribute('pathLength','1');
      connections.append(edge);
    }
    const pin=element(plot,'button','memory-node');
    pin.type='button';
    pin.style.left=x/360*100+'%';
    pin.style.top=y/174*100+'%';
    pin.append(icon(symbol));
    const same=nodes.filter(n=>n.name===name);
    const title=name[0].toUpperCase()+name.slice(1)+(same.length>1?' '+(same.indexOf(nodes[i])+1):'');
    pin.title=title+' · Step '+step;
    pin.setAttribute('aria-label', 'Locate '+title);
    pin.addEventListener('click',()=>locate(step-1,title));
    return {pin,edge,title,step};
  });
  function graph(index, region, animate) {
    markers.forEach(({step,pin,edge},i)=>{
      const visited=index>=step;
      pin.hidden=!visited;
      edge?.classList.toggle('known',visited);
      pin.classList.toggle('here',region===i);
      if(animate && region===i && lastRegion!==region && visited && motion()) {
        pin.animate([{scale:.45,opacity:.5},{scale:1.15,offset:.7},{scale:1,opacity:1}],{duration:380});
      }
    });
    const name=markers[region]?.title || '';
    find('.memory-heading span').textContent=name;
    lastRegion=region;
  }
  const thumbs=Array.from({length:5},()=>element(history,'span',''));
  function navigationCaption(index) {
    if(!index) return caption(status,'goals','The agent splits the instruction into ','three ordered subgoals','.');
    if(index<explorationEnd) return caption(status,'search','The agent ','moves and turns',' to see more of the room.');
    if(index<chunks[4].step) return caption(status,'graph','','Recent views and the room graph',' guide the next moves.');
    if(index===data.steps.length-1) return caption(status,'check','','All three goals complete.','','confirmed');
    const target=data.goals.find(g=>g.step>index).name;
    if(data.steps[index].action==='stop') return caption(status,'check','The agent moves on to the ',target,'.','confirmed');
    caption(status,'search','Searching for the ',target,'.');
  }
  function update(index, animate) {
    const at=index===0?0:chunks.findLastIndex(c=>c.step<=index);
    const chunk=chunks[at];
    const stop=data.steps[index].action==='stop';
    const region=index ? chunk.region : null;
    navigationCaption(index);
    if(chunk!==lastChunk || region!==lastRegion) {
      graph(index,region,animate);
      const sequence=data.steps.slice(chunk.step,chunks[at+1]?.step).map(s=>s.action);
      row(actions,sequence);
      if(animate && motion()) {
        for (const source of [history,plot]) source.animate([
          {boxShadow:'0 0 0 2px #7656ee88'},{boxShadow:'0 0 0 3px transparent'}
        ],{duration:360});
        actions.animate([{opacity:.35,transform:'translateY(4px)'},{opacity:1,transform:'none'}],{duration:220});
      }
      lastChunk=chunk;
    }
    if (!index) select(1);
    else if (stop) select(4);
    else if (index<explorationEnd) select(2);
    else if (index<chunks[4].step) select(3);
    else if (chunk.region===chunks[at-1].region) select(2);
    else select(3);
    highlight(actions, index-chunk.step,stop?'verified':'');
    thumbs.forEach((thumb,i)=>{
      const frame=index-5+i;
      thumb.style.backgroundPosition=frame<0?'':(frame%24/23*100)+'% '+(Math.floor(frame/24)/18*100)+'%';
      thumb.classList.toggle('filled',frame>=0);
    });
    if(animate && index && motion()) history.animate([{transform:'translateX(5px)'},{transform:'none'}],{duration:170});
    if(index===data.steps.length-1 && animate && motion()) {
      for (const el of [find('.route-lines'),plot]) el?.animate([{filter:'none'},{filter:'drop-shadow(0 0 5px #7751ff)'},{filter:'none'}],{duration:1500});
    }
  }

  // Timed inserts share the player's clock. Scrubbing skips them entirely.
  function intro() {
    select(1);
    cards.replaceChildren();
    const sentence=element(cards,'div','instruction-parts');
    const items=goals.map((text,i)=>{
      const part=element(sentence,'div','goal-'+targets[i]);
      part.append(icon(targets[i]));
      element(part,'span','',text[0].toUpperCase()+text.slice(1)+'.');
      return part;
    });
    cards.hidden=false;
    const words=panel.querySelectorAll('.demo-instruction strong');
    const offsets=items.map((item,i)=>{
      const a=item.getBoundingClientRect();
      const delta=target=>{
        const b=target.getBoundingClientRect();
        return [b.left-a.left+(b.width-a.width)/2, b.top-a.top+(b.height-a.height)/2];
      };
      return [delta(words[i]),delta(goalButtons[i])];
    });
    return p=>{
      const end=smooth((p-.77)/.23);
      cards.style.opacity=clamp(p*10)*(1-end);
      items.forEach((item,i)=>{
        const delay=p-.06-i*.125;
        const appear=reduce.matches?1:smooth(delay/.235);
        words[i].style.backgroundColor=delay>0&&delay<.235?'var(--accent)':'';
        item.style.opacity=appear;
        if (motion()) {
          const [origin,dest]=offsets[i];
          const x=origin[0]*(1-appear)+dest[0]*end;
          const y=origin[1]*(1-appear)+dest[1]*end;
          item.style.transform='translate('+x+'px,'+y+'px) scale('+(.28+.72*appear-end*.6)+')';
        }
      });
    };
  }
  function association(match) {
    select(3);
    const {same,step,stored}=match;
    const node=chunks.find(c=>c.step===step).region;
    find('.memory-heading span').textContent=nodes[node].name[0].toUpperCase()+nodes[node].name.slice(1);
    const offset=matches.indexOf(match)*2;
    caption(status,'graph','The agent compares ','current and stored panoramas','.');
    compare.replaceChildren();
    compare.classList.toggle('same',same);
    compare.hidden=false;
    const groups=['Current','Memory'].map((title,i)=>{
      const side=element(compare,'div','pano-group');
      element(side,'strong','',title);
      const tiles=element(side,'div','pano-tiles');
      for(let j=0;j<12;j++) {
        const tile=element(tiles,'i','');
        tile.style.backgroundPosition=(j/11*100)+'% '+((offset+i)/3*100)+'%';
      }
      return side;
    });
    const result=element(compare,'b','comparison',same?'=':'≠');
    const offsets=groups.map((side,i)=>{
      const [x,y]=layout[i?stored:node];
      const frame=plot.getBoundingClientRect(), rect=side.getBoundingClientRect();
      return [frame.left+x/360*frame.width-rect.left-rect.width/2,
              frame.top+y/174*frame.height-rect.top-rect.height/2];
    });
    let decided=false, joined=false;
    return p=>{
      const verdict=smooth((p-.44)/.15);
      const end=smooth((p-.73)/.26);
      result.style.opacity=verdict*(1-end);
      compare.style.opacity=1-end;
      if(p>.55 && !decided) {
        decided=true;
        if(same) caption(status,'graph','','Same staircase.',' The agent reuses the existing node.','confirmed');
        else caption(status,'graph','','Different hallway.',' The agent adds a new node.');
      }
      groups.forEach((side,i)=>{
        const [dx,dy]=offsets[i];
        if(motion()) side.style.transform='translate('+dx*end+'px,'+dy*end+'px) scale('+(1-.91*end)+')';
      });
      if(p>.78 && !joined) {
        joined=true;
        graph(step,node,true);
        if(same) {
          locate(step-1,markers[node].title,true);
          if (motion()) markers[node].pin.animate([
            {background:'#21815c',boxShadow:'0 0 0 2px #279d6566'},
            {background:'#21815c',boxShadow:'0 0 0 12px #279d6500',offset:.75},
            {background:'var(--primary)'}
          ],{duration:1300});
        }
      }
    };
  }
  function verify(i) {
    select(4);
    bubble.hidden=false;
    const show=evidence(bubble,targets[i],i);
    const goal=data.goals[i];
    caption(status,'eye','Was the ',goal.name,' visible in the last five steps?');
    if(chunks.some(c=>c.step===goal.step)) row(actions,['stop']);
    highlight(actions, actions.children.length-1);
    return p=>{
      bubble.style.opacity=clamp(p*10)*clamp((1-p)*9);
      show(p);
      if(p>.76) caption(status,'check','',goal.name[0].toUpperCase()+goal.name.slice(1)+' confirmed.',' The agent can stop.','confirmed');
    };
  }
  function begin(index) {
    if(index===0) return intro();
    if(index===explorationEnd+1) return;
    const match=matches.find(m=>m.step===index);
    return match ? association(match) : verify(data.goals.findIndex(g=>g.step===index));
  }
  function clear() {
    cards.hidden=bubble.hidden=compare.hidden=true;
    panel.querySelectorAll('.demo-instruction strong').forEach(word=>word.style.backgroundColor='');
    lastChunk=null;
  }
  history.hidden=memory.hidden=find('.replay-sequence').hidden=false;
  return {update,begin,clear,explorationEnd};
}

// Keep this second episode completely separate from the main timeline.
export function setupCorrection(panel, getData, pause) {
  const dialog=panel.querySelector('.correction');
  const scene=dialog.querySelector('.correction-scene');
  const status=dialog.querySelector('.replay-caption');
  const queue=dialog.querySelector('.correction-actions');
  const replay=dialog.querySelector('.correction-footer button');
  let frame,record;
  function run() {
    cancelAnimationFrame(frame);
    const start=performance.now();
    let current=-1,show;
    function tick(time) {
      // The first animation frame can predate the dialog's performance.now() sample.
      const elapsed=Math.max(0,time-start)/4000;
      const i=Math.min(2,Math.floor(elapsed));
      const p=clamp(elapsed-i);
      if(i!==current) {
        current=i;
        show=evidence(scene,'couch',i,i<2);
        dialog.querySelector('strong').textContent='Couch · Step '+record.steps[i];
        caption(status,'eye','Is the ','couch',' visible in these views?');
        row(queue,['stop']);
        highlight(queue,0);
      }
      show(p*1.42);
      if(i===2 && p>.54) {
        caption(status,'check','','Couch confirmed.',' The agent stops.','confirmed');
        highlight(queue,0,'verified');
      }
      if(i<2 && p>.54) {
        caption(status,'cross','','Stop rejected.',' The agent plans new actions.','rejected');
        if(p<.76) highlight(queue,0,'rejected');
        else {
          if(queue.children.length===1) row(queue,record.actions[i]);
          highlight(queue,Math.min(record.actions[i].length-1,Math.floor((p-.76)/.24*record.actions[i].length)));
        }
      }
      if(elapsed<3) frame=requestAnimationFrame(tick);
    }
    tick(start);
  }
  dialog.addEventListener('close',()=>cancelAnimationFrame(frame));
  replay.addEventListener('click',run);
  document.querySelector('[data-correction]').addEventListener('click',async()=>{
    pause();
    try {
      const sprite=new Image();
      sprite.src='media/demo/correction.webp';
      const [d]=await Promise.all([getData(),sprite.decode()]);
      record=d.correction;
      dialog.showModal();
      run();
    } catch {
      panel.querySelector('.replay-message').textContent='Could not load the rejected stop. Please retry.';
    }
  });
}
