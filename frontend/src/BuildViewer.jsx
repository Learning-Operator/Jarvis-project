import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { paintOf } from "./paint.js";

// 1 stud = 1 unit. A plate is 0.4 tall, a brick 1.2 (real LEGO proportions).
const PLATE = 0.4;
const KIND = /^(brick|plate|tile)_(\d+)x(\d+)$/;
const HEIGHT = { brick: 3, plate: 1, tile: 1 };

function boxOf(e) {
  const m = KIND.exec(e.kind);
  if (!m || !e.location || e.location.length < 3) return null;
  const [short, long] = [Number(m[2]), Number(m[3])].sort((a, b) => a - b);
  const alongX = ((e.orientation || 0) % 180) === 0;
  const [x, y, z] = e.location;
  return { family: m[1], x, y, z, dx: alongX ? long : short, dy: alongX ? short : long, dz: HEIGHT[m[1]] };
}

function partsOf(build) {
  const out = [];
  let skipped = 0;
  for (const s of build?.steps || []) {
    for (const e of s.adds || []) {
      const b = boxOf(e);
      if (b) out.push({ ...b, step: s.index, color: paintOf(e.attributes?.color) || "#b9bcbc" });
      else skipped += 1;
    }
  }
  return { parts: out, skipped };
}

const studGeo = new THREE.CylinderGeometry(0.3, 0.3, 0.18, 20);

function buildMesh(p, current) {
  const g = new THREE.Group();
  const h = p.dz * PLATE;
  const body = new THREE.Mesh(
    new THREE.BoxGeometry(p.dx - 0.04, h - 0.02, p.dy - 0.04),
    new THREE.MeshStandardMaterial({
      color: p.color, roughness: 0.38, metalness: 0,
      emissive: new THREE.Color(current ? p.color : "#000000"), emissiveIntensity: current ? 0.22 : 0,
    }),
  );
  body.position.set(p.dx / 2, h / 2, p.dy / 2);
  g.add(body);
  if (p.family !== "tile") {
    const mat = body.material;
    for (let i = 0; i < p.dx; i += 1) {
      for (let j = 0; j < p.dy; j += 1) {
        const s = new THREE.Mesh(studGeo, mat);
        s.position.set(i + 0.5, h + 0.08, j + 0.5);
        g.add(s);
      }
    }
  }
  if (current) {
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(body.geometry), new THREE.LineBasicMaterial({ color: "#f2b84b" }));
    edges.position.copy(body.position);
    g.add(edges);
  }
  g.position.set(p.x, p.z * PLATE, p.y);
  return g;
}

/**
 * Draws a build in 3D. `step` = show parts through that step (the parts added in it are highlighted);
 * omit it to show the finished build. Drag to turn it, scroll to zoom.
 */
export default function BuildViewer({ build, step, highlight = true, interactive = true, spin = false, label = "3D view of the build" }) {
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
    const camera = new THREE.PerspectiveCamera(32, 1, 0.1, 4000);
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
      box.expandByPoint(new THREE.Vector3(p.x + p.dx, (p.z + p.dz) * PLATE + 0.2, p.y + p.dy));
    });
    if (box.isEmpty()) box.set(new THREE.Vector3(0, 0, 0), new THREE.Vector3(1, 1, 1));
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const radius = Math.max(size.x, size.y, size.z) * 0.5 + 1;
    if (!t.framed || t.framed !== build) {
      t.controls.target.copy(center);
      const dist = radius / Math.tan((t.camera.fov * Math.PI) / 360) * 0.95;
      t.camera.position.set(center.x + dist * 0.62, center.y + dist * 0.52, center.z + dist * 0.78);
      t.controls.update();
      t.framed = build;
    }
    // floor: a mat with a stud grid
    while (t.floor.children.length) t.floor.remove(t.floor.children[0]);
    const span = Math.ceil(Math.max(size.x, size.z) + 4);
    const grid = new THREE.GridHelper(span, span, "#3d6a5e", "#27483f");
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
      {skipped > 0 && !problem && <p className="vp-3d-note">{skipped} part{skipped === 1 ? "" : "s"} of unusual shape not drawn.</p>}
    </div>
  );
}
