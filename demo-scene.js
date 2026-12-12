import * as T from './media/demo/vendor/three-0.180.0.js';

// The survey and raw poses share Habitat's right-handed, Y-up metric frame.
// Only the display model stretches the stairwell to separate the floors.
const floors = [-2.92010092735, 0.07694787532];
const gap = 6.25;
const center = new T.Vector3(-4.34, 0, -2.95);
function location(step) {
  const [x, y, z] = step.position;
  const fraction = T.MathUtils.smoothstep(y, floors[0] + .1, floors[1] - .15);
  const height = y - floors[0] + fraction * (gap - floors[1] + floors[0]);
  return new T.Vector3(x, height + .21, z);
}

function createAgent() {
  const agent = new T.Group();
  const shape = new T.Shape();
  shape.moveTo(0, .42);
  shape.lineTo(-.26, -.26);
  shape.lineTo(0, -.15);
  shape.lineTo(.26, -.26);
  shape.closePath();
  const geo = new T.ExtrudeGeometry(shape, { depth: .14, bevelThickness: .025, bevelSize: .025, bevelSegments: 2 });
  geo.rotateX(-Math.PI / 2);
  const arrow = new T.Mesh(geo, new T.MeshStandardMaterial({color: 0x372479}));
  const rim = new T.Mesh(geo, new T.MeshBasicMaterial({color: 0xffffff}));
  rim.scale.set(1.24, .74, 1.24);
  agent.add(rim, arrow);
  const sector = new T.CircleGeometry(1.06, 40, Math.PI/4, Math.PI/2);
  sector.rotateX(-Math.PI / 2);
  agent.add(new T.Mesh(sector, new T.MeshBasicMaterial({
    color: 0x6741f0, opacity: .31, transparent: true, depthWrite: false, side: T.DoubleSide
  })));
  // The cutaway walls can be in front of the agent from some camera angles.
  for (const [i, mesh] of agent.children.entries()) {
    mesh.renderOrder = i + 1;
    mesh.material.depthTest = false;
    mesh.material.depthWrite = false;
  }
  return agent;
}

export async function createScene(stage, data, jump, lost) {
  const {scene: building} = await new T.GLTFLoader().loadAsync('media/demo/scene.glb');
  const lower = building.getObjectByName('Level1');
  const upper = building.getObjectByName('Level2');
  const stairs = building.getObjectByName('Stairs');
  upper.position.y = gap;
  stairs.scale.y = gap / 3;
  building.traverse(obj => {
    if (obj.isMesh) obj.castShadow = obj.receiveShadow = true;
  });
  const renderer = new T.WebGLRenderer({alpha: true, antialias: true});
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFSoftShadowMap;
  renderer.shadowMap.autoUpdate = false;
  const canvas = renderer.domElement;
  canvas.setAttribute('aria-label', 'Two-floor navigation scene. Drag to rotate and scroll to zoom.');
  const scene = new T.Scene();
  const camera = new T.OrthographicCamera(-1, 1, 1, -1, .1, 120);
  const sun = new T.DirectionalLight(0xfff3df, 2.22);
  sun.position.copy(center).add(new T.Vector3(-9, 14, 7));
  sun.target.position.copy(center);
  sun.castShadow = true;
  Object.assign(sun.shadow.camera, {left:-10,right:10,bottom:-10,top:10,near:.1,far:48});
  sun.shadow.mapSize.set(1536,1536);
  sun.shadow.normalBias = .02;
  sun.shadow.bias = -.0002;
  const agent = createAgent();
  scene.add(building, agent, sun, sun.target, new T.HemisphereLight(0xfffcff,0xf4e3de,2.04));
  const controls = new T.OrbitControls(camera, canvas);
  controls.enablePan = false;
  controls.minZoom = .83;
  controls.maxZoom = 3;
  controls.rotateSpeed = .65;
  controls.maxPolarAngle = 1.27;
  controls.enableZoom = false;
  canvas.addEventListener('pointerdown', () => { controls.enableZoom = true; }, true);
  canvas.addEventListener('pointerleave', e => {
    if (e.pointerType === 'mouse' && !e.buttons) controls.enableZoom = false;
  });

  // Project the world-space paths into a single overlay so line width and hit targets
  // stay legible at every zoom, including paths beside furniture.
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns,'svg');
  svg.classList.add('route-lines');
  svg.setAttribute('aria-hidden','true');
  const stops = data.goals.map(g => g.step);
  const routes = stops.map((end,i) => {
    const goal = stage.closest('.replay').querySelectorAll('.replay-goals button')[i];
    const color = getComputedStyle(goal).getPropertyValue('--route').trim();
    const paths = ['#ffffff',color].map(c => {
      const path = document.createElementNS(ns,'path');
      path.setAttribute('fill','none');
      path.setAttribute('stroke',c);
      path.setAttribute('stroke-linecap','round');
      path.setAttribute('stroke-linejoin','round');
      svg.append(path);
      return path;
    });
    return {paths, start: stops[i-1] || 0, end};
  });
  const pins = [0, ...stops].map((step, i) => {
    const pin = document.createElement(i ? 'button' : 'span');
    pin.className = i ? 'stop-pin' : 'start-pin';
    pin.textContent = i || '★';
    if (i) {
      pin.type = 'button';
      pin.title = data.goals[i-1].name + ' · Step ' + step;
      pin.setAttribute('aria-label','Jump to ' + pin.title);
      pin.addEventListener('click',() => jump(step));
    } else pin.title = 'Start';
    return pin;
  });
  const leader = document.createElementNS(ns, 'path');
  leader.setAttribute('stroke','#302b41');
  leader.setAttribute('stroke-width','1.5');
  svg.append(leader);
  const labels = ['First floor','Second floor'].map(name => {
    const label = document.createElement('span');
    label.className = 'level-label';
    label.textContent = name;
    return label;
  });
  const points = data.steps.map(location);
  const rotations = data.steps.map(step => new T.Quaternion().fromArray(step.rotation));
  const projected = new T.Vector3();
  let width, height, floor = 0, index = 0, part = 0;
  const visible = p => !floor || (floor === 1 ? p.y <= gap/2 : p.y >= gap/2);
  function screen(p) {
    projected.copy(p).project(camera);
    return [(1+projected.x)*width/2,(1-projected.y)*height/2];
  }
  function place(el,x,y) {
    el.style.transform = 'translate(' + x + 'px,' + y + 'px) translate(-50%,-50%)';
  }
  function draw() {
    if (!width || !height) return;
    const next = Math.min(index+1,points.length-1);
    agent.position.lerpVectors(points[index],points[next],part);
    agent.quaternion.slerpQuaternions(rotations[index],rotations[next],part);
    agent.visible = visible(agent.position) && !stops.includes(index);
    renderer.render(scene,camera);
    for (const route of routes) {
      let d = '', penDown = false;
      const end = Math.min(index,route.end);
      for (let i=route.start; i<=end; i++) {
        const point = points[i];
        if (!visible(point)) { penDown=false; continue; }
        const [x,y]=screen(point);
        d += (penDown ? 'L' : 'M') + x.toFixed(1) + ',' + y.toFixed(1);
        penDown=true;
      }
      if (part && penDown && index < route.end && agent.visible) d+='L'+screen(agent.position).join(',');
      for (const path of route.paths) path.setAttribute('d',d);
    }
    leader.removeAttribute('d');
    pins.forEach((pin,i) => {
      const step = stops[i-1] || 0;
      const pos = points[step];
      const nearAgent = agent.visible && pos.distanceTo(agent.position) < .48;
      pin.hidden = index < step || !visible(pos) || nearAgent;
      if (pin.hidden) return;
      let [x,y] = screen(pos);
      // The starting position is only 59 cm from the second stop.
      if (!i && index >= stops[1] && visible(points[stops[1]])) {
        const [sx,sy] = screen(points[stops[1]]);
        const distance = Math.hypot(x-sx,y-sy);
        const spacing = width < 460 ? 25 : 33;
        if (distance < spacing) {
          const dx = (x-sx) / (distance || 1), dy = (y-sy) / (distance || 1);
          leader.setAttribute('d','M'+x+','+y+'L'+(sx+spacing*dx)+','+(sy+spacing*dy));
          x = sx+spacing*dx;
          y = sy+spacing*dy;
        }
      }
      place(pin,x,y);
    });
    labels.forEach((label,i) => {
      label.hidden = !!floor;
      if (!floor) place(label, width < 460 ? 46 : 68, height*(i ? .12 : .59));
    });
  }
  function resize() {
    width = stage.clientWidth;
    height = stage.clientHeight;
    if (!width || !height) return;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio,2));
    renderer.setSize(width,height,false);
    const size = Math.max((floor ? 9.5 : 13.1)/height,14.75/width);
    camera.left = -size*width/2; camera.right = -camera.left;
    camera.top = size*height/2; camera.bottom = -camera.top;
    camera.updateProjectionMatrix();
    routes.forEach(({paths}) => paths.forEach((p,i) => p.setAttribute('stroke-width', Math.min(i ? 4 : 7, width/(i ? 152 : 85)))));
    draw();
  }
  function setFloor(value) {
    floor = value;
    lower.visible = value!==2;
    upper.visible = value!==1;
    stairs.visible = !value;
    controls.minPolarAngle = value ? .28 : 1.04;
    renderer.shadowMap.needsUpdate = true;
    controls.target.copy(center);
    controls.target.y = (value ? (value-1)*gap : gap/2) + .38;
    camera.position.copy(controls.target).add(new T.Vector3(8,value ? 18 : 11.8,20));
    camera.zoom = 1;
    controls.update();
    resize();
  }
  const observer = new ResizeObserver(resize);
  stage.append(canvas,svg,...pins,...labels);
  observer.observe(stage);
  controls.addEventListener('change',draw);
  canvas.addEventListener('webglcontextlost', lost);
  setFloor(0);
  return {
    setFloor,
    containsStep: step => visible(points[step]),
    update(step, fraction) {
      index = step;
      part = fraction;
      draw();
    },
    dispose() {
      observer.disconnect();
      controls.dispose();
      canvas.removeEventListener('webglcontextlost',lost);
      scene.traverse(obj => {
        obj.geometry?.dispose();
        obj.material?.dispose();
      });
      sun.shadow.dispose();
      renderer.dispose();
      for (const node of [canvas,svg,...pins,...labels]) node.remove();
    }
  };
}
