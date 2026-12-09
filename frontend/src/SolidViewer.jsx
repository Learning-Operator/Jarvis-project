import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { paintOf } from "./paint.js";

// Arbitrary objects as simple solids. Units are centimetres; scene axes are x right, y up, z toward you,
// so a build's (x, y, z) becomes scene (x, z, y). Mirrors solid.py, which does the real checking.
const PLATE = 1;
const PALETTE = ["#d8433b", "#e8742a", "#f2cb32", "#3aa655", "#2f66c8", "#7a4bb0", "#e67aa6", "#6fb6e6", "#7a4e2d", "#9a9a9a"];
const hue = (kind) => { let h = 0; for (const c of kind) h = (h * 31 + c.charCodeAt(0)) >>> 0; return PALETTE[h % PALETTE.length]; };

function dimsOf(text) {
  const m = /^\s*([\d.]+)\s*[x×]\s*([\d.]+)\s*[x×]\s*([\d.]+)/i.exec(String(text || ""));
  return m ? [Number(m[1]), Number(m[2]), Number(m[3])] : null;
}

function extentsOf(shape, [l, w, h], axis) {
  if (shape === "sphere") { const d = Math.max(l, w, h); return [d, d, d]; }
  if (shape === "cylinder") { w = Math.max(w, h); h = w; }
  return { x: [l, w, h], y: [w, l, h], z: [w, h, l] }[axis] || [l, w, h];
}

function boxOf(e) {
  const a = e.attributes || {};
  const dims = dimsOf(a.dims_cm);
  if (!dims || !["box", "cylinder", "sphere"].includes(a.shape) || !e.location || e.location.length < 3) return null;
  const [dx, dy, dz] = extentsOf(a.shape, dims, a.axis || "x");
  const [x, y, z] = e.location;
  return { shape: a.shape, axis: a.axis || "x", x, y, z, dx, dy, dz };
}

function partsOf(build, step) {
  if (build?.geometry_states?.length) {
    const states = build.animation && build.geometry_before_states?.length ? build.geometry_before_states : build.geometry_states;
    const state = states.find((entry) => entry.step === step) || states.at(-1);
    return { skipped: 0, parts: state.parts.map((part) => {
      const [lo, hi] = part.bounds_mm;
      return { ...part, step: state.step, x: lo[0] / 10, y: lo[1] / 10, z: lo[2] / 10,
        dx: (hi[0]-lo[0])/10, dy: (hi[1]-lo[1])/10, dz: (hi[2]-lo[2])/10 };
    }) };
  }
  const out = [];
  let skipped = 0;
  for (const s of build?.steps || []) {
    for (const e of s.adds || []) {
      const b = boxOf(e);
      if (b) out.push({ ...b, step: s.index, color: paintOf(e.attributes?.color) || hue(e.kind) });
      else skipped += 1;
    }
  }
  return { parts: out, skipped };
}

function clearGroup(group) {
  for (const child of [...group.children]) {
    child.traverse((object) => {
      object.geometry?.dispose();
      const materials=Array.isArray(object.material) ? object.material : [object.material];
      materials.forEach((material) => material?.dispose());
    });
    group.remove(child);
  }
}

function detailedPrimitive(part, color, current) {
  const [x,y,z] = part.size_mm.map((value) => value / 10);
  let geometry;
  if (part.shape === "box") geometry = new RoundedBoxGeometry(x,y,z,3,Math.min(x,y,z)*.055);
  else if (part.shape === "cylinder") {
    geometry = new THREE.CylinderGeometry(1,1,1,48);
    geometry.scale(x/2,z,y/2); geometry.rotateX(Math.PI/2);
  } else { geometry = new THREE.SphereGeometry(1,40,24); geometry.scale(x/2,y/2,z/2); }
  const surface = part.surface || "plastic";
  const tint = new THREE.Color(paintOf(color) || color || "#adb0b6");
  if (Math.max(tint.r,tint.g,tint.b) < .025) tint.set("#303139");
  const material = new THREE.MeshPhysicalMaterial({ color:tint,
    roughness:surface === "rubber" ? .88 : surface === "metal" ? .3 : .32,
    metalness:surface === "metal" ? .65 : 0,
    clearcoat:surface === "plastic" ? .28 : 0, clearcoatRoughness:.25,
    transparent:surface === "glass", opacity:surface === "glass" ? .42 : 1,
  });
  const mesh = new THREE.Mesh(geometry,material);
  const [px,py,pz] = part.pose.position;
  mesh.position.set(px/10,pz/10,-py/10);
  const [w,qx,qy,qz] = part.pose.rotation;
  mesh.quaternion.setFromAxisAngle(new THREE.Vector3(1,0,0),-Math.PI/2)
    .multiply(new THREE.Quaternion(qx,qy,qz,w));
  if (current) material.emissive.set("#667080");
  material.emissiveIntensity = current ? .06 : 0;
  return mesh;
}

function buildMesh(p, current) {
  const g = new THREE.Group();
  let geo;
  for (const detail of p.visual_details || []) g.add(detailedPrimitive(detail, detail.color, false));
  if (p.render_primitive) {
    g.add(detailedPrimitive(p.render_primitive,p.color,current));
    return g;
  }
  if (p.polygons_mm) {
    const positions = [];
    for (const polygon of p.polygons_mm) {
      for (let i = 1; i < polygon.length - 1; i++) {
        for (const [x, y, z] of [polygon[0], polygon[i], polygon[i+1]]) positions.push(x/10, z/10, -y/10);
      }
    }
    geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    geo.computeVertexNormals();
    const body = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
      color: paintOf(p.color) || p.color || "#e5e5e2", side: THREE.DoubleSide,
      roughness: 0.72, metalness: 0, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
    }));
    g.add(body);
    g.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo, 18),
      new THREE.LineBasicMaterial({ color: current && p.changed ? "#bfc3cb" : "#777b84", transparent: true, opacity: 0.55 })));
    return g;
  }
  if (p.shape === "box") geo = new THREE.BoxGeometry(p.dx, p.dz, p.dy);
  else if (p.shape === "sphere") geo = new THREE.SphereGeometry(p.dx / 2, 28, 20);
  else {
    const r = Math.max(p.dx, p.dy, p.dz) === p.dz ? p.dx / 2 : Math.min(p.dx, p.dy, p.dz) / 2;
    const len = p.axis === "x" ? p.dx : p.axis === "y" ? p.dy : p.dz;
    geo = new THREE.CylinderGeometry(r, r, len, 32);
    if (p.axis === "x") geo.rotateZ(Math.PI / 2);
    if (p.axis === "y") geo.rotateX(Math.PI / 2);
  }
  const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
    color: p.color, roughness: 0.55, metalness: 0.05,
    emissive: new THREE.Color(current ? p.color : "#000000"), emissiveIntensity: current ? 0.22 : 0,
  }));
  mesh.position.set(p.x + p.dx / 2, p.z + p.dz / 2, p.y + p.dy / 2);
  g.add(mesh);
  if (current) {
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geo, 30), new THREE.LineBasicMaterial({ color: "#c9cdd4" }));
    edges.position.copy(mesh.position);
    g.add(edges);
  }
  return g;
}

/**
 * Draws a build in 3D. `step` = show parts through that step (the parts added in it are highlighted);
 * omit it to show the finished build. Drag to turn it, scroll to zoom.
 */
export default function SolidViewer({ build, step, highlight = true, interactive = true, spin = false, label = "3D view of the build", onReferenceFrame }) {
  const host = useRef(null);
  const three = useRef(null);
  const referenceCallback = useRef(onReferenceFrame);
  referenceCallback.current = onReferenceFrame;
  const [problem, setProblem] = useState("");
  const [skipped, setSkipped] = useState(0);

  useEffect(() => {
    const el = host.current;
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      setProblem("This browser cannot draw 3D here.");
      return undefined;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    el.appendChild(renderer.domElement);
    renderer.domElement.style.display = "block";
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(32, 1, 0.5, 20000);
    scene.add(new THREE.HemisphereLight("#ffffff", "#34343b", 1.3));
    const sun = new THREE.DirectionalLight("#ffffff", 1.6);
    sun.position.set(14, 24, 10);
    scene.add(sun);
    const fill = new THREE.DirectionalLight("#e5e9f2", 0.65);
    fill.position.set(-12, 8, -10);
    scene.add(fill);
    const rim = new THREE.DirectionalLight("#c7d7ef", 1.8);
    rim.position.set(-8,12,-18); scene.add(rim);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    renderer.setClearColor(0x0b0b0d, 1);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.enabled = interactive;
    controls.enablePan = false;
    const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    controls.autoRotate = spin && !reduce;
    controls.autoRotateSpeed = 1.4;
    const parts = new THREE.Group();
    scene.add(parts);
    const floor = new THREE.Group();
    scene.add(floor);
    three.current = { scene, camera, controls, parts, floor, renderer };

    const resize = () => {
      const w = el.clientWidth || 300;
      const h = el.clientHeight || 220;
      renderer.setSize(w, h, false);
      renderer.domElement.style.width = "100%";
      renderer.domElement.style.height = "100%";
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    };
    const ro = new ResizeObserver(resize);
    ro.observe(el);
    resize();
    let raf;
    const loop = () => {
      three.current?.animate?.(performance.now());
      controls.update();
      renderer.render(scene, camera);
      raf = requestAnimationFrame(loop);
    };
    loop();
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      controls.dispose();
      clearGroup(parts);
      clearGroup(floor);
      renderer.dispose();
      el.removeChild(renderer.domElement);
      three.current = null;
    };
  }, [interactive, spin]);

  useEffect(() => {
    const t = three.current;
    if (!t || !build) return;
    const { parts, skipped: nSkipped } = partsOf(build, step);
    setSkipped(nSkipped);
    // Frame the finished build so the camera does not jump while stepping.
    const box = new THREE.Box3();
    parts.forEach((p) => {
      box.expandByPoint(new THREE.Vector3(p.x, p.z * PLATE, (build.geometry_states ? -p.y : p.y)));
      box.expandByPoint(new THREE.Vector3(p.x + p.dx, (p.z + p.dz) * PLATE + 0.5, (build.geometry_states ? -(p.y + p.dy) : p.y + p.dy)));
    });
    if (build.geometry_states) {
      // Include the complete motion envelope so later robot poses/folds stay in frame.
      for (const state of [...build.geometry_states,...(build.geometry_before_states || [])]) for (const part of state.parts) {
        for (const visible of [part, ...(part.visual_details || [])]) {
          const [lo,hi] = visible.bounds_mm;
          box.expandByPoint(new THREE.Vector3(lo[0]/10,lo[2]/10,-lo[1]/10));
          box.expandByPoint(new THREE.Vector3(hi[0]/10,hi[2]/10,-hi[1]/10));
        }
      }
    }
    for (const arrow of build.motion_arrows || []) for (const point of [arrow.from_mm,arrow.to_mm,arrow.via_mm].filter(Boolean)) {
      box.expandByPoint(new THREE.Vector3(point[0]/10,point[2]/10,-point[1]/10));
    }
    if (box.isEmpty()) box.set(new THREE.Vector3(0, 0, 0), new THREE.Vector3(1, 1, 1));
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const radius = size.length() * 0.5 + 1;                 // bounding sphere of the whole build
    if (!t.framed || t.framed !== build) {
      t.controls.target.copy(center);
      const halfV = (t.camera.fov * Math.PI) / 360;
      const halfH = Math.atan(Math.tan(halfV) * t.camera.aspect);
      const dist = (radius / Math.sin(Math.min(halfV, halfH))) * 1.08;     // fits the sphere in both directions
      t.controls.minDistance = dist * 0.15;
      t.controls.maxDistance = dist * 4;
      t.camera.position.set(center.x + dist * 0.62, center.y + dist * 0.52, center.z + dist * 0.78);
      t.controls.update();
      t.framed = build;
    }
    // Keep the guide uncluttered: the model and movement arrows provide spatial context.
    clearGroup(t.floor);

    t.animate=null;
    clearGroup(t.parts);
    const through = step ?? Infinity;
    parts.filter((p) => p.step <= through).forEach((p,index) => {
      const group=buildMesh(p,highlight && step!=null && p.step===step);
      group.userData.partId=p.id;
      group.traverse((object) => {
        if (object.isMesh && object.material?.polygonOffset) {
          object.material.polygonOffsetFactor=1+index*.25;
          object.material.polygonOffsetUnits=1+index*.25;
        }
      });
      t.parts.add(group);
    });
    const world=([x,y,z]) => new THREE.Vector3(x/10,z/10,-y/10);
    const motions=build.animation?.motions || [];
    for (const motion of motions) {
      if (motion.kind !== "move") continue;
      const part = parts.find((item) => item.id === motion.id);
      if (!part) continue;
      const start = new THREE.Vector3(part.x + part.dx/2, part.z + part.dz/2, -part.y - part.dy/2);
      const delta = world(motion.delta_mm), length = delta.length();
      if (length > .05) t.floor.add(new THREE.ArrowHelper(delta.normalize(), start, length, 0xd7dce5,
        Math.min(.55, length*.18), Math.min(.25, length*.08)));
    }
    const ease=(x) => x*x*(3-2*x);
    const apply=(progress,opacity=1) => {
      const matrices=new Map();
      motions.forEach((motion,index) => {
        const fraction=ease(Math.max(0,Math.min(1,progress*motions.length-index)));
        let matrix;
        if (motion.kind==="move") {
          const delta=world(motion.delta_mm).multiplyScalar(fraction);
          matrix=new THREE.Matrix4().makeTranslation(delta.x,delta.y,delta.z);
        } else {
          const pivot=world(motion.pivot_mm),axis=world(motion.axis).normalize();
          const rotation=new THREE.Matrix4().makeRotationAxis(axis,THREE.MathUtils.degToRad(motion.angle_deg)*fraction);
          matrix=new THREE.Matrix4().makeTranslation(pivot.x,pivot.y,pivot.z)
            .multiply(rotation).multiply(new THREE.Matrix4().makeTranslation(-pivot.x,-pivot.y,-pivot.z));
        }
        const existing=matrices.get(motion.id) || new THREE.Matrix4();
        matrices.set(motion.id,matrix.multiply(existing));
      });
      t.parts.children.forEach((group) => {
        (matrices.get(group.userData.partId) || new THREE.Matrix4()).decompose(group.position,group.quaternion,group.scale);
        group.traverse((object) => {
          const materials=Array.isArray(object.material) ? object.material : [object.material];
          materials.filter(Boolean).forEach((material) => {
            material.userData.baseOpacity ??= material.opacity;
            material.transparent=true;
            material.opacity=material.userData.baseOpacity*opacity;
          });
        });
      });
    };
    // A verification reference is the exact end pose, never an intermediate animation frame.
    apply(1);
    if (!build.illustrative && step!=null && referenceCallback.current) {
      t.renderer.render(t.scene,t.camera);
      referenceCallback.current({step,image:t.renderer.domElement.toDataURL("image/jpeg",0.8)});
    }
    if (motions.length) {
      const started=performance.now();
      const duration=Math.max(1800,Math.min(5000,build.animation.duration_ms || 3000));
      const cycle=duration+1900;
      t.animate=(now) => {
        const elapsed=(now-started)%cycle;
        const progress=Math.max(0,Math.min(1,(elapsed-550)/duration));
        const opacity=Math.min(1,elapsed/220,(cycle-elapsed)/300);
        apply(progress,Math.max(0,opacity));
      };
      apply(0);
    }
  }, [build, step, highlight, interactive, spin]);

  return (
    <div className="vp-3d" role="img" aria-label={label}>
      <div ref={host} className="vp-3d-host" />
      {problem && <p className="vp-3d-note">{problem}</p>}
      {skipped > 0 && !problem && <p className="vp-3d-note">{skipped} part{skipped === 1 ? "" : "s"} without a known size not drawn.</p>}
    </div>
  );
}
