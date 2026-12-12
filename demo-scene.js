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

// The quadruped is a visual avatar. Its origin and heading always come from
// the recorded base pose, including while turning in place and on stairs.
function createAgent(model, steps) {
  const agent = new T.Group();
  const body = model.getObjectByName('Body');
  const legs = ['FrontLeft','FrontRight','RearLeft','RearRight'].map(name => ({
    hip: model.getObjectByName(name),
    knee: model.getObjectByName(name+'Knee'),
    foot: model.getObjectByName(name+'Foot')
  }));
  const reachLimit = -legs[0].knee.position.y - legs[0].foot.position.y;
  const padHeight = .029;
  const sector = new T.CircleGeometry(1.32, 40, Math.PI/4, Math.PI/2);
  sector.rotateX(-Math.PI / 2);
  const view = new T.Mesh(sector, new T.MeshBasicMaterial({
    color: 0x6741f0, opacity: .25, transparent: true, depthWrite: false, side: T.DoubleSide
  }));
  const contact = new T.RingGeometry(0,1,32,6);
  const opacity = [];
  const vertices = contact.attributes.position;
  for (let i=0; i<vertices.count; i++) {
    const radius = Math.hypot(vertices.getX(i),vertices.getY(i));
    opacity.push(1,1,1,1 - T.MathUtils.smoothstep(radius,.28,1));
  }
  contact.setAttribute('color',new T.Float32BufferAttribute(opacity,4));
  const shade = new T.Mesh(contact, new T.MeshBasicMaterial({
    color: 0x281942, vertexColors: true, opacity: .29, transparent: true, depthWrite: false, side: T.DoubleSide
  }));
  shade.rotation.x = -Math.PI/2;
  shade.scale.set(.39,.62,1);
  shade.position.z = -.055;
  // The route is slightly above the floor. Place the feet back on the surface.
  model.position.y = shade.position.y = view.position.y = -.16;
  agent.add(model, shade, view);

  // A diagonal pair swings once per moving action. Solve the two equal leg
  // links from the desired foot position so scrubbing never restarts the gait.
  const stride = steps.map(({action}, i) => {
    if (action === 'move_forward') {
      const [x,,z] = steps[i-1].position;
      return Math.hypot(steps[i].position[0]-x, steps[i].position[2]-z);
    }
    return action === 'turn_right' ? .11 : action === 'turn_left' ? -.11 : 0;
  });
  function reach(i, side, scale) {
    if (!stride[i]) return 0;
    return steps[i].action === 'move_forward' ? stride[i] / scale : -side * stride[i];
  }
  function pose(step, part, scale) {
    const swing = stride[step+1] ? Math.sin(part * Math.PI) : 0;
    const support = step % 2 ? 1 : -1;
    agent.scale.setScalar(scale);
    body.position.y = .5 + .009 * swing;
    for (const leg of legs) {
      const {hip} = leg;
      const side = Math.sign(hip.position.x);
      const end = Math.sign(hip.position.z);
      const stance = side * end === support;
      const motion = reach(step+1,side,scale);
      const from = motion && stride[step] ? -(reach(step,side,scale)+motion)/4 : 0;
      const to = motion && stride[step+2] ? (motion+reach(step+2,side,scale))/4 : 0;
      const offset = T.MathUtils.lerp(from,to,stance ? part : T.MathUtils.smoothstep(part,0,1));
      // Both knees fold toward the rear. Keep the feet flat at full stride
      // by lowering the shoulder line just enough to stay within reach.
      leg.z = (end < 0 ? -.096 : -.018) + (stance ? offset : -offset);
      leg.lift = stance ? 0 : .09 * swing;
      const maxDrop = Math.sqrt((reachLimit - .006) ** 2 - leg.z ** 2);
      body.position.y = Math.min(body.position.y, maxDrop + leg.lift + padHeight);
    }
    for (const {hip, knee, foot, z, lift} of legs) {
      const drop = body.position.y - padHeight - lift;
      const bend = -Math.acos(Math.hypot(z,drop) / reachLimit);
      hip.rotation.x = bend - Math.atan2(z,drop);
      knee.rotation.x = -2 * bend;
      foot.rotation.x = -hip.rotation.x - knee.rotation.x;
    }
  }
  return {agent, pose};
}

// A soft trail of visited positions on each floor, independent of the camera.
// This is an exploration cue, not a simulated visibility mask.
function exploration(building, points) {
  const sheet = document.createElement('canvas');
  sheet.width=384;
  sheet.height=768;
  const ctx=sheet.getContext('2d');
  const mask=new T.CanvasTexture(sheet);
  mask.flipY=false;
  mask.generateMipmaps=false;
  mask.minFilter=mask.magFilter;
  const materials=new Set();
  building.traverse(obj=>{ if(obj.isMesh) materials.add(obj.material); });
  for(const mat of materials) {
    mat.onBeforeCompile = shader=>{
      shader.uniforms.visits={value:mask};
      shader.vertexShader='varying vec3 surveyPoint;\n'+shader.vertexShader.replace(
        '#include <begin_vertex>',
        '#include <begin_vertex>\n surveyPoint=(modelMatrix*vec4(position,1.)).xyz;');
      shader.fragmentShader='uniform sampler2D visits; varying vec3 surveyPoint;\n'+shader.fragmentShader.replace(
        '#include <colorspace_fragment>',
        `#include <colorspace_fragment>
         vec2 uvFloor=(surveyPoint.xz-vec2(-4.34,-2.95))/16.0+0.5;
         uvFloor.y=(uvFloor.y+step(3.125,surveyPoint.y))*.5;
         float visited=texture2D(visits,uvFloor).r;
         float shade=dot(gl_FragColor.rgb,vec3(.3,.6,.1));
         vec3 pale=mix(vec3(.89,.89,.94),vec3(shade),.49);
         gl_FragColor.rgb=mix(pale,gl_FragColor.rgb,visited);`);
    };
  }
  let previous=-1;
  return {mask, update(index) {
    if(index===previous) return;
    if(index<previous) { ctx.clearRect(0,0,384,768); previous=-1; }
    for(let i=previous+1;i<=index;i++) {
      const p=points[i];
      if(i && p.distanceTo(points[i-1])<.03) continue;
      const x=192+(p.x-center.x)*24, y=192+(p.z-center.z)*24+(p.y>gap/2?384:0);
      const glow=ctx.createRadialGradient(x,y,32,x,y,62);
      glow.addColorStop(0,'white');
      glow.addColorStop(1,'rgba(255,255,255,0)');
      ctx.fillStyle=glow;
      ctx.fillRect(x-62,y-62,124,124);
    }
    if(index===points.length-1) {
      ctx.fillStyle='white';
      ctx.fillRect(0,0,384,768);
    }
    mask.needsUpdate=true;
    previous=index;
  }};
}

export async function createScene(stage, data, jump, lost) {
  const loader = new T.GLTFLoader();
  const [{scene: building}, {scene: model}] = await Promise.all([
    loader.loadAsync('media/demo/scene.glb'), loader.loadAsync('media/demo/quadruped.glb')
  ]);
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
  canvas.setAttribute('aria-label', 'Two-floor navigation scene with a robot dog representing the agent. Drag to rotate and scroll to zoom.');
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
  const sky = new T.HemisphereLight(0xfffcff,0xf4e3de,2.04);
  scene.add(building, sun, sun.target, sky);
  // Render separately so cutaway walls cannot hide the robot, but its own
  // parts occlude one another normally, even from behind.
  const {agent, pose} = createAgent(model, data.steps);
  const foreground = new T.Scene();
  const key = new T.DirectionalLight(0xffffff, 2.3);
  key.position.set(-4, 8, 5);
  const rim = new T.DirectionalLight(0xeceaff, 1.1);
  rim.position.set(5,3,-6);
  foreground.add(agent, key, rim, sky.clone());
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
  // Mask in viewport coordinates, independent of the changing path bounds.
  const mask = document.createElementNS(ns,'mask');
  mask.id = 'agent-clearance';
  mask.setAttribute('maskUnits','userSpaceOnUse');
  const background = document.createElementNS(ns,'rect');
  background.setAttribute('fill','white');
  background.setAttribute('width','100%');
  background.setAttribute('height','100%');
  const cutout = document.createElementNS(ns,'circle');
  const headCutout = cutout.cloneNode();
  // The raised sensor head can cross earlier trails when the dog turns.
  const sensor = new T.Vector3();
  mask.append(background,cutout,headCutout);
  const trails = document.createElementNS(ns,'g');
  trails.setAttribute('mask','url(#agent-clearance)');
  svg.append(mask,trails);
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
      trails.append(path);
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
  const stopLeader = leader.cloneNode();
  stopLeader.setAttribute('stroke','#237f5c');
  svg.append(stopLeader);
  const labels = ['First floor','Second floor'].map(name => {
    const label = document.createElement('span');
    label.className = 'level-label';
    label.textContent = name;
    return label;
  });
  const points = data.steps.map(location);
  const visits=exploration(building,points);
  const bubble=stage.querySelector('.stop-check');
  const marker=stage.querySelector('.region-pin');
  let located, markerTimer;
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
    agent.visible = visible(agent.position);
    const pxPerMeter = height * camera.zoom / (camera.top-camera.bottom);
    const minSize = width < 460 ? 34 : 48;
    const scale = T.MathUtils.clamp(minSize / pxPerMeter, .88, 1.65);
    const size = scale * pxPerMeter;
    pose(index, part, scale);
    visits.update(index);
    renderer.render(scene,camera);
    const [ax,ay] = screen(agent.position);
    const clamp=T.MathUtils.clamp;
    const margin=Math.min(width*.42,143);
    const bx=clamp(ax,margin,width-margin);
    bubble.style.left=(agent.visible?bx:width/2)+'px';
    // Upper-floor stops on small screens leave no room above the robot.
    const below=ay-size*.95<132 && ay<height*.6;
    bubble.classList.toggle('below',below);
    bubble.style.top=(below ? clamp(ay+size*.35,8,height-126) : clamp(ay-size*.95,126,height-8))+'px';
    bubble.style.setProperty('--tip',clamp(ax-bx,18-margin,margin-18)+'px');
    if(located) {
      const [mx,my]=screen(located);
      marker.hidden=!visible(located);
      place(marker,clamp(mx,44,width-44),clamp(my,38,height-20));
    }
    if (agent.visible) {
      renderer.autoClear = false;
      renderer.clearDepth();
      renderer.render(foreground,camera);
      renderer.autoClear = true;
      cutout.setAttribute('cx',ax);
      cutout.setAttribute('cy',ay - .28*size);
      const [hx,hy] = screen(sensor.set(0,.63,-.44).applyMatrix4(agent.matrixWorld));
      headCutout.setAttribute('cx',hx);
      headCutout.setAttribute('cy',hy);
    }
    cutout.setAttribute('r',agent.visible ? size*.54 : 0);
    headCutout.setAttribute('r',agent.visible ? size*.22 : 0);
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
    stopLeader.removeAttribute('d');
    pins.forEach((pin,i) => {
      const step = stops[i-1] || 0;
      const pos = points[step];
      let [x,y] = screen(pos);
      const nearAgent = agent.visible && Math.hypot(ax-x,ay-y) < .76*size;
      pin.hidden = index < step || !visible(pos) || (!i && nearAgent);
      if (pin.hidden) return;
      if (nearAgent) {
        // Keep the verified stop clickable above the robot while it waits.
        const top = y - size * .94;
        stopLeader.setAttribute('d','M'+x+','+(top+9)+'V'+(top-11));
        y = top - 11;
      }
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
      if (floor) return;
      if (width < 600) place(label, width - (width < 460 ? 48 : 64), i ? 20 : height*.625);
      else place(label, 68, height*(i ? .1 : .566));
    });
  }
  // Fit the actual floor outlines when rotating, without changing user zoom.
  // Run only on camera changes, never on each step of the replay.
  building.updateMatrixWorld();
  const viewMatrix = new T.Matrix4();
  function frameBuilding() {
    if (!width || !height) return;
    camera.updateMatrixWorld();
    let x = 0, y = 0;
    for (const level of [lower,upper]) {
      if (!level.visible) continue;
      const vertices = level.geometry.attributes.position;
      viewMatrix.multiplyMatrices(camera.matrixWorldInverse,level.matrixWorld);
      for (let i=0; i<vertices.count; i++) {
        projected.fromBufferAttribute(vertices,i).applyMatrix4(viewMatrix);
        x = Math.max(x,Math.abs(projected.x));
        y = Math.max(y,Math.abs(projected.y));
      }
    }
    const size = Math.max((floor ? 8.6 : 12.4)/height, 2.08*x/width, 2.08*y/height);
    camera.left = -size*width/2; camera.right = -camera.left;
    camera.top = size*height/2; camera.bottom = -camera.top;
    camera.updateProjectionMatrix();
    draw();
  }
  function resize() {
    width = stage.clientWidth;
    height = stage.clientHeight;
    if (!width || !height) return;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio,2));
    renderer.setSize(width,height,false);
    routes.forEach(({paths}) => paths.forEach((p,i) => p.setAttribute('stroke-width', Math.min(i ? 4 : 7, width/(i ? 152 : 85)))));
    frameBuilding();
  }
  function setFloor(value) {
    floor = value;
    lower.visible = value!==2;
    upper.visible = value!==1;
    stairs.visible = !value;
    controls.minPolarAngle = value ? .28 : 1.04;
    renderer.shadowMap.needsUpdate = true;
    controls.target.copy(center);
    controls.target.y = (value ? (value-1)*gap : gap/2) + .57;
    if (value === 1) controls.target.x -= .84;
    camera.position.copy(controls.target).add(new T.Vector3(6.75,value ? 18 : 11.8,20));
    camera.zoom = 1;
    controls.update();
    resize();
  }
  const observer = new ResizeObserver(resize);
  stage.append(canvas,svg,...pins,...labels);
  observer.observe(stage);
  controls.addEventListener('change',frameBuilding);
  canvas.addEventListener('webglcontextlost', lost);
  setFloor(0);
  return {
    setFloor,
    locate(step,title) {
      located=points[step];
      if(camera.zoom>1) {camera.zoom=1;camera.updateProjectionMatrix();}
      marker.textContent=title;
      clearTimeout(markerTimer);
      draw();
      markerTimer=setTimeout(()=>{located=null;marker.hidden=true;},1850);
    },
    containsStep: step => visible(points[step]),
    update(step, fraction) {
      index = step;
      part = fraction;
      draw();
    },
    dispose() {
      clearTimeout(markerTimer);
      marker.hidden=true;
      visits.mask.dispose();
      observer.disconnect();
      controls.dispose();
      canvas.removeEventListener('webglcontextlost',lost);
      for (const layer of [scene,foreground]) layer.traverse(obj => {
        obj.geometry?.dispose();
        obj.material?.dispose();
      });
      sun.shadow.dispose();
      renderer.dispose();
      for (const node of [canvas,svg,...pins,...labels]) node.remove();
    }
  };
}
