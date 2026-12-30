// Interactive view of a trained splat, starting from the photo's own viewpoint.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";

export async function openSplat(box, url, view, background) {
  const renderer = new THREE.WebGLRenderer({ antialias: false });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  box.append(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(view.fov * 1.15, 1, 0.01, 1000);
  const target = new THREE.Vector3(...view.target), eye = new THREE.Vector3(...view.eye);
  camera.up.set(...view.up);  // must be set before the controls are created
  camera.position.copy(eye);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  const distance = eye.distanceTo(target);
  controls.minDistance = distance * 0.1;
  controls.maxDistance = distance * 4;
  controls.autoRotateSpeed = 4;
  controls.target.copy(target);
  controls.update();
  scene.add(new SparkRenderer({ renderer }));
  // the splat is stored unrotated in COLMAP's coordinates, the same ones the cameras above use
  const mesh = new SplatMesh({ url });
  scene.add(mesh);
  const size = () => {
    const { clientWidth: w, clientHeight: h } = box;
    if (!w || !h) return;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  const watch = new ResizeObserver(size);
  watch.observe(box);
  size();
  const api = {
    background: (c) => { scene.background = new THREE.Color(c); },
    spin: (on) => { controls.autoRotate = on; },
    reset: () => { camera.position.copy(eye); controls.target.copy(target); controls.update(); },
    close: () => { renderer.setAnimationLoop(null); watch.disconnect(); controls.dispose(); mesh.dispose(); renderer.dispose(); renderer.forceContextLoss(); renderer.domElement.remove(); },
  };
  api.background(background);
  renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
  try { await mesh.initialized; } catch (e) { api.close(); throw e; }
  return api;
}
