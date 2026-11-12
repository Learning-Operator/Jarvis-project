import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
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

function partsOf(build) {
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

function buildMesh(p, current) {
  const g = new THREE.Group();
  let geo;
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
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geo, 30), new THREE.LineBasicMaterial({ color: "#f2b84b" }));
    edges.position.copy(mesh.position);
    g.add(edges);
  }
  return g;
}

/**
 * Draws a build in 3D. `step` = show parts through that step (the parts added in it are highlighted);
 * omit it to show the finished build. Drag to turn it, scroll to zoom.
 */
export default function SolidViewer({ build, step, highlight = true, interactive = true, spin = false, label = "3D view of the build" }) {
  const host = useRef(null);
  const three = useRef(null);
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
    scene.add(new THREE.HemisphereLight("#ffffff", "#1d3a34", 1.15));
    const sun = new THREE.DirectionalLight("#ffffff", 1.6);
    sun.position.set(14, 24, 10);
    scene.add(sun);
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
      controls.update();
      renderer.render(scene, camera);
      raf = requestAnimationFrame(loop);
    };
    loop();
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      controls.dispose();
      renderer.dispose();
      el.removeChild(renderer.domElement);
      three.current = null;
    };
  }, [interactive, spin]);

  useEffect(() => {
    const t = three.current;
    if (!t || !build) return;
    const { parts, skipped: nSkipped } = partsOf(build);
    setSkipped(nSkipped);
    // Frame the finished build so the camera does not jump while stepping.
    const box = new THREE.Box3();
    parts.forEach((p) => {
      box.expandByPoint(new THREE.Vector3(p.x, p.z * PLATE, p.y));
      box.expandByPoint(new THREE.Vector3(p.x + p.dx, (p.z + p.dz) * PLATE + 0.5, p.y + p.dy));
    });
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
    // floor: a mat with a stud grid
    while (t.floor.children.length) t.floor.remove(t.floor.children[0]);
    const span = Math.ceil(Math.max(size.x, size.z) + 4);
    const grid = new THREE.GridHelper(span, Math.max(2, Math.round(span / 5)), "#3d6a5e", "#27483f");
    grid.position.set(center.x, -0.01, center.z);
    t.floor.add(grid);

    while (t.parts.children.length) t.parts.remove(t.parts.children[0]);
    const through = step ?? Infinity;
    parts.filter((p) => p.step <= through).forEach((p) => t.parts.add(buildMesh(p, highlight && step != null && p.step === step)));
  }, [build, step, highlight, interactive, spin]);

  return (
    <div className="vp-3d" role="img" aria-label={label}>
      <div ref={host} className="vp-3d-host" />
      {problem && <p className="vp-3d-note">{problem}</p>}
      {skipped > 0 && !problem && <p className="vp-3d-note">{skipped} part{skipped === 1 ? "" : "s"} without a known size not drawn.</p>}
    </div>
  );
}
