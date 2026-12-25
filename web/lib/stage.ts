import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { FPS, getSkin, JOINTS, STRIDE } from "./api";

export const COLORS = ["#5e9bff", "#2fd0c3"] as const;
const GAP = 0.8;

type Figure = { mesh: THREE.SkinnedMesh; group: THREE.Group; bones: THREE.Bone[]; poses: Float32Array };

/** One-metre squares made of short segments: lines that run past the camera are not drawn on every GPU. */
function floorGrid(half: number) {
  const at: number[] = [];
  for (let i = -half; i <= half; i++) {
    for (let j = -half; j < half; j++) at.push(i, 0, j, i, 0, j + 1, j, 0, i, j + 1, 0, i);
  }
  const geometry = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(at, 3));
  return new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color: "#2f4470" }));
}

/** Two skinned bodies on one floor, driven by per-frame global joint poses. */
export class Stage {
  frame = 0;
  playing = true;
  speed = 1;
  loop = true;
  onFrame: (frame: number, total: number) => void = () => {};
  private figures: Figure[] = [];
  private overlay = false;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(32, 1, 0.1, 60);
  private renderer: THREE.WebGLRenderer;
  private controls: OrbitControls;
  private sun = new THREE.DirectionalLight("#ffffff", 2.6);
  private timer = new THREE.Timer();
  private focus = new THREE.Vector3(0, 0.9, 0);
  private grid = floorGrid(24);
  private observer: ResizeObserver;

  constructor(private host: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    host.appendChild(this.renderer.domElement);

    this.scene.background = new THREE.Color("#0c1424");
    this.scene.fog = new THREE.Fog("#0c1424", 8, 22);
    this.scene.add(new THREE.HemisphereLight("#c9dcff", "#16213a", 1.5));
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    this.sun.shadow.normalBias = 0.02;
    Object.assign(this.sun.shadow.camera, { left: -4, right: 4, top: 4, bottom: -4, far: 16 });
    this.scene.add(this.sun, this.sun.target);
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(200, 200),
      new THREE.MeshLambertMaterial({ color: "#070d1b" }),
    );
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    this.scene.add(floor, this.grid);

    this.camera.position.set(0, 1.5, 5.4);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.copy(this.focus);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = 1.55;
    this.controls.minDistance = 1.5;
    this.controls.maxDistance = 14;
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(host);
    this.renderer.setAnimationLoop(() => this.tick());
  }

  async load() {
    const skin = await getSkin();
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(skin.position, 3));
    geometry.setAttribute("skinIndex", new THREE.BufferAttribute(skin.joint, 4));
    geometry.setAttribute("skinWeight", new THREE.BufferAttribute(skin.weight, 4));
    geometry.setIndex(new THREE.BufferAttribute(skin.index, 1));
    geometry.computeVertexNormals();
    this.figures = COLORS.map((color) => {
      const material = new THREE.MeshStandardMaterial({ color, roughness: 0.55, metalness: 0.05 });
      const mesh = new THREE.SkinnedMesh(geometry, material);
      const group = new THREE.Group();
      const bones = Array.from({ length: JOINTS }, () => new THREE.Bone());
      const inverses = bones.map((_, i) => new THREE.Matrix4().fromArray(skin.inverse, i * 16));
      group.add(mesh, ...bones);
      group.visible = false;
      mesh.castShadow = true;
      mesh.frustumCulled = false;
      mesh.bind(new THREE.Skeleton(bones, inverses), new THREE.Matrix4());
      this.scene.add(group);
      return { mesh, group, bones, poses: new Float32Array() };
    });
    this.setOverlay(this.overlay);
  }

  get total() {
    return Math.min(...this.figures.map((f) => f.poses.length / STRIDE));
  }

  /** Keep frames before `cut`, then append. cut = 0 starts a new motion. */
  append(cut: number, poses: Float32Array[]) {
    this.figures.forEach((f, i) => {
      const next = new Float32Array(cut * STRIDE + poses[i].length);
      next.set(f.poses.subarray(0, cut * STRIDE));
      next.set(poses[i], cut * STRIDE);
      f.poses = next;
      f.group.visible = true;
    });
    if (cut === 0) this.frame = 0;
  }

  setOverlay(on: boolean) {
    this.overlay = on;
    this.figures.forEach(({ group, mesh }, i) => {
      group.position.x = on ? 0 : (i - 0.5) * 2 * GAP;
      const m = mesh.material as THREE.MeshStandardMaterial;
      m.transparent = on;
      m.opacity = on ? 0.6 : 1;
      m.needsUpdate = true;
    });
  }

  dispose() {
    this.observer.disconnect();
    this.controls.dispose();
    this.renderer.setAnimationLoop(null);
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }

  private resize() {
    const { clientWidth: w, clientHeight: h } = this.host;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.fov = w < h ? 48 : 32;
    this.camera.updateProjectionMatrix();
  }

  private pose(f: Figure) {
    const last = f.poses.length / STRIDE - 1;
    const a = Math.min(Math.floor(this.frame), last);
    const b = Math.min(a + 1, last);
    const mix = this.frame - a;
    const pa = new THREE.Vector3();
    const qa = new THREE.Quaternion();
    f.bones.forEach((bone, j) => {
      const i = a * STRIDE + j * 7;
      const k = b * STRIDE + j * 7;
      bone.position.fromArray(f.poses, i).lerp(pa.fromArray(f.poses, k), mix);
      bone.quaternion.fromArray(f.poses, i + 3).slerp(qa.fromArray(f.poses, k + 3), mix);
    });
  }

  private tick() {
    this.timer.update();
    const dt = Math.min(this.timer.getDelta(), 0.1);
    const total = this.figures.length ? this.total : 0;
    if (total > 0) {
      if (this.playing) this.frame += dt * FPS * this.speed;
      if (this.frame > total - 1) this.frame = this.loop && this.playing ? 0 : total - 1;
      this.figures.forEach((f) => this.pose(f));
      this.follow(dt);
      this.onFrame(this.frame, total);
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  /** Move camera and light with the pair, so walking motions stay in view and orbiting still works. */
  private follow(dt: number) {
    const mid = new THREE.Vector3();
    this.figures.forEach((f) => mid.add(f.bones[0].position).add(f.group.position));
    mid.divideScalar(this.figures.length).setY(0.9);
    const jump = mid.distanceTo(this.focus) > 3;
    const move = mid.sub(this.focus).multiplyScalar(jump ? 1 : 1 - Math.exp(-3 * dt));
    this.focus.add(move);
    this.camera.position.add(move);
    this.controls.target.add(move);
    this.sun.position.copy(this.focus).add(new THREE.Vector3(2.5, 6, 3.5));
    this.sun.target.position.copy(this.focus);
    this.grid.position.set(Math.round(this.focus.x), 0.002, Math.round(this.focus.z));
  }
}
