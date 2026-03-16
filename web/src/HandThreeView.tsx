import { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import type { HandConfig, HandName } from './api';

export type FingerState = 'open' | 'middle' | 'close';

interface HandThreeViewProps {
  hand: HandName;
  handConfig: HandConfig;
  fingerStates: FingerState[];
  detectedIds: number[];
  motorDegrees?: Record<number, number>;
  openCommandDeg?: number;
  closeCommandDeg?: number;
  selectedMotorSlot?: number | null;
  onFingerClick: (fingerIndex: number) => void;
  onMotorClick?: (motorSlot: number, motorId: number) => void;
  className?: string;
  showLegend?: boolean;
}

const FINGER_LABELS = [
  { id: 1, name: 'Index', isThumb: false },
  { id: 2, name: 'Middle', isThumb: false },
  { id: 3, name: 'Ring', isThumb: false },
  { id: 4, name: 'Thumb', isThumb: true },
] as const;

const FINGER_LAYOUT = [
  { x: -1.18, y: 1.02, z: 0.88, base: { x: 0.0, y: 0.0, z: 0.0 } },
  { x: -0.22, y: 1.06, z: 0.96, base: { x: 0.0, y: 0.0, z: 0.0 } },
  { x: 0.76, y: 0.98, z: 0.86, base: { x: 0.0, y: 0.0, z: 0.0 } },
  { x: -2.04, y: 0.48, z: -0.34, base: { x: 0.16, y: -0.56, z: 0.9 } },
] as const;

const MOTOR_LAYOUT = [
  { x: -1.18, y: -0.22, z: 0.42, rotY: 0.0 },
  { x: -0.22, y: -0.2, z: 0.46, rotY: 0.0 },
  { x: 0.76, y: -0.24, z: 0.4, rotY: 0.0 },
  { x: -1.84, y: -0.36, z: -0.32, rotY: -0.56 },
] as const;

interface FingerSceneNode {
  group: THREE.Group;
  distalPivot: THREE.Group;
  mats: THREE.MeshStandardMaterial[];
  baseRotX: number;
  baseRotY: number;
  baseRotZ: number;
  motionScale: number;
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function toNumberArray(value: unknown): number[] {
  if (!Array.isArray(value)) {
    return [];
  }
  return value.map((x) => Number(x)).filter((x) => Number.isFinite(x));
}

function normalizeMotorDirections(value: unknown): number[] {
  const raw = Array.isArray(value) ? value : [];
  const out: number[] = [];
  for (let i = 0; i < 8; i += 1) {
    const n = Number(raw[i]);
    out.push(n >= 0 ? 1 : -1);
  }
  return out;
}

function directionForSlot(cfg: HandConfig, slot: number): number {
  const dirs = normalizeMotorDirections(cfg.motor_direction);
  return dirs[Math.max(0, Math.min(7, slot))] >= 0 ? 1 : -1;
}

function closeSignForPair(hand: HandName, pairIndex: number): number {
  if (hand === 'left') {
    return pairIndex === 3 ? 1 : -1;
  }
  return 1;
}

function sideScaleForPair(pairIndex: number): number {
  if (pairIndex === 1) {
    return 0;
  }
  return 0.52;
}

function sideSignForPair(hand: HandName, pairIndex: number): number {
  if (pairIndex === 1) {
    return 0;
  }
  if (pairIndex === 0) {
    return hand === 'right' ? 1 : -1;
  }
  return hand === 'right' ? -1 : 1;
}

function stateCloseNorm(state: FingerState): number {
  if (state === 'open') {
    return 0;
  }
  if (state === 'close') {
    return 1;
  }
  return 0.5;
}

function closeNormToPoseAngle(norm: number): number {
  return 0.06 + clamp(norm, 0, 1) * 1.2;
}

function closeSideFromPairTargets(
  cfg: HandConfig,
  pairIndex: number,
  targetA: number,
  targetB: number
): { close: number; side: number } {
  const base = pairIndex * 2;
  const mids = toNumberArray(cfg.middle_pos_deg);
  const midA = Number.isFinite(Number(mids[base])) ? Number(mids[base]) : 0;
  const midB = Number.isFinite(Number(mids[base + 1])) ? Number(mids[base + 1]) : 0;
  const dirA = directionForSlot(cfg, base);
  const dirB = directionForSlot(cfg, base + 1);
  const closeSign = closeSignForPair(cfg.hand, pairIndex);
  const sideSign = sideSignForPair(cfg.hand, pairIndex);
  const sideScale = sideScaleForPair(pairIndex);

  const qA = clamp((targetA - midA) * dirA, -180, 180);
  const qB = clamp((targetB - midB) * dirB, -180, 180);
  const sideRaw = clamp((qA + qB) * 0.5, -120, 120);
  return {
    close: clamp(((qA - qB) * 0.5) / closeSign, -180, 180),
    side: sideScale > 1e-6 && Math.abs(sideSign) > 1e-6
      ? clamp(sideRaw / (sideSign * sideScale), -120, 120)
      : 0,
  };
}

function closeNormFromTelemetry(
  closeDeg: number,
  openCommandDeg: number,
  closeCommandDeg: number
): number {
  const current = clamp(closeDeg, -180, 180);
  if (current <= 0) {
    const span = 0 - Math.min(openCommandDeg, 0);
    if (span < 1e-6) {
      return 0.5;
    }
    return clamp(((current - openCommandDeg) / span) * 0.5, 0, 0.5);
  }
  const span = Math.max(closeCommandDeg, 0) - 0;
  if (span < 1e-6) {
    return 0.5;
  }
  return clamp(0.5 + (current / span) * 0.5, 0.5, 1);
}

function colorForFinger(detected: boolean, state: FingerState): THREE.ColorRepresentation {
  if (!detected) {
    return 0x48586a;
  }
  if (state === 'close') {
    return 0xef4444;
  }
  if (state === 'open') {
    return 0x10b981;
  }
  return 0xf59e0b;
}

function getFingerIndexFromObject(obj: THREE.Object3D | null): number {
  let ptr: THREE.Object3D | null = obj;
  while (ptr) {
    const maybe = ptr.userData?.fingerIndex;
    if (typeof maybe === 'number') {
      return maybe;
    }
    ptr = ptr.parent;
  }
  return -1;
}

function getMotorSlotFromObject(obj: THREE.Object3D | null): number {
  let ptr: THREE.Object3D | null = obj;
  while (ptr) {
    const maybe = ptr.userData?.motorSlot;
    if (typeof maybe === 'number') {
      return maybe;
    }
    ptr = ptr.parent;
  }
  return -1;
}

/**
 * Hand-shaped palm outline.
 * Shape X → mesh X, shape Y → -mesh Z (after rotateX(-π/2)).
 * Finger roots at negative Y (= front/positive Z in 3D).
 */
function createHandPalmShape(): THREE.Shape {
  const s = new THREE.Shape();

  s.moveTo(0.85, 0.75);
  s.bezierCurveTo(1.12, 0.25, 1.12, -0.30, 0.98, -0.68);
  s.quadraticCurveTo(0.90, -0.86, 0.76, -0.90);

  s.quadraticCurveTo(0.30, -1.02, -0.22, -1.0);
  s.quadraticCurveTo(-0.72, -0.98, -1.18, -0.92);

  s.quadraticCurveTo(-1.50, -0.70, -1.78, -0.22);
  s.quadraticCurveTo(-2.12, 0.15, -2.06, 0.42);

  s.quadraticCurveTo(-1.90, 0.72, -1.32, 0.90);
  s.quadraticCurveTo(-0.30, 1.06, 0.85, 0.75);

  return s;
}

export default function HandThreeView({
  hand,
  handConfig,
  fingerStates,
  detectedIds,
  motorDegrees = {},
  openCommandDeg = -35,
  closeCommandDeg = 90,
  selectedMotorSlot = null,
  onFingerClick,
  onMotorClick,
  className = '',
  showLegend = true,
}: HandThreeViewProps): JSX.Element {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const fingerLabelRefs = useRef<Array<HTMLDivElement | null>>([]);
  const motorLabelRefs = useRef<Array<HTMLDivElement | null>>([]);
  const hoveredFingerRef = useRef<number>(-1);

  const stateRef = useRef<FingerState[]>(fingerStates);
  const configRef = useRef<HandConfig>(handConfig);
  const detectedRef = useRef<number[]>(detectedIds);
  const motorDegreesRef = useRef<Record<number, number>>(motorDegrees);
  const openCommandRef = useRef<number>(openCommandDeg);
  const closeCommandRef = useRef<number>(closeCommandDeg);
  const selectedMotorRef = useRef<number | null>(selectedMotorSlot);
  const clickRef = useRef(onFingerClick);
  const motorClickRef = useRef(onMotorClick);

  useEffect(() => { stateRef.current = fingerStates; }, [fingerStates]);
  useEffect(() => { configRef.current = handConfig; }, [handConfig]);
  useEffect(() => { detectedRef.current = detectedIds; }, [detectedIds]);
  useEffect(() => { motorDegreesRef.current = motorDegrees; }, [motorDegrees]);
  useEffect(() => {
    openCommandRef.current = openCommandDeg;
    closeCommandRef.current = closeCommandDeg;
  }, [openCommandDeg, closeCommandDeg]);
  useEffect(() => { selectedMotorRef.current = selectedMotorSlot; }, [selectedMotorSlot]);
  useEffect(() => { clickRef.current = onFingerClick; }, [onFingerClick]);
  useEffect(() => { motorClickRef.current = onMotorClick; }, [onMotorClick]);

  useEffect(() => {
    const mount = containerRef.current;
    if (!mount) return;
    const mountEl: HTMLDivElement = mount;

    /* ── Scene & Camera ──────────────────────────────────────────── */
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(44, 1, 0.1, 100);
    const orbitTarget = new THREE.Vector3(-0.42, 0.58, 0.18);
    const orbitState = { yaw: 0, pitch: 0.03, radius: 9.4 };

    const applyOrbitCamera = () => {
      const cosPitch = Math.cos(orbitState.pitch);
      camera.position.set(
        orbitState.radius * Math.sin(orbitState.yaw) * cosPitch,
        orbitTarget.y + orbitState.radius * Math.sin(orbitState.pitch),
        orbitState.radius * Math.cos(orbitState.yaw) * cosPitch
      );
      camera.lookAt(orbitTarget);
    };
    applyOrbitCamera();

    /* ── Renderer ────────────────────────────────────────────────── */
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    mountEl.appendChild(renderer.domElement);

    /* ── Environment Map ─────────────────────────────────────────── */
    const pmremGen = new THREE.PMREMGenerator(renderer);
    pmremGen.compileEquirectangularShader();
    const envScene = new THREE.Scene();
    envScene.background = new THREE.Color(0x202030);
    envScene.add(new THREE.HemisphereLight(0xffffff, 0x222244, 3));
    const envDirA = new THREE.DirectionalLight(0xffffff, 2);
    envDirA.position.set(1, 1, 1);
    envScene.add(envDirA);
    const envDirB = new THREE.DirectionalLight(0x6688cc, 1);
    envDirB.position.set(-1, 0.5, -1);
    envScene.add(envDirB);
    const envMap = pmremGen.fromScene(envScene, 0.04).texture;
    scene.environment = envMap;
    pmremGen.dispose();

    /* ── Lighting ────────────────────────────────────────────────── */
    const hemi = new THREE.HemisphereLight(0xc8d8e8, 0x1a1a2a, 0.6);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.2);
    keyLight.position.set(5, 8, 4);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 25;
    keyLight.shadow.camera.left = -6;
    keyLight.shadow.camera.right = 6;
    keyLight.shadow.camera.top = 6;
    keyLight.shadow.camera.bottom = -6;
    keyLight.shadow.bias = -0.001;
    keyLight.shadow.normalBias = 0.02;
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xffe4c4, 0.4);
    fillLight.position.set(-4, 3, 4);
    scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight(0x8080ff, 0.25);
    rimLight.position.set(0, 2, -5);
    scene.add(rimLight);

    const warmPoint = new THREE.PointLight(0xff9944, 0.2, 12);
    warmPoint.position.set(0, 3, 1);
    scene.add(warmPoint);

    /* ── Floor ───────────────────────────────────────────────────── */
    const floorMat = new THREE.MeshStandardMaterial({
      color: 0xd8d4c8,
      roughness: 0.85,
      metalness: 0.04,
    });
    const floor = new THREE.Mesh(new THREE.CircleGeometry(4.5, 64), floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = -0.13;
    floor.receiveShadow = true;
    scene.add(floor);

    const grid = new THREE.GridHelper(10, 24, 0xb8b0a0, 0xccc8be);
    grid.position.y = -0.12;
    (grid.material as THREE.Material).transparent = true;
    (grid.material as THREE.Material).opacity = 0.35;
    scene.add(grid);

    /* ── Root Group ──────────────────────────────────────────────── */
    const root = new THREE.Group();
    root.rotation.y = hand === 'right' ? 0.03 : -0.03;
    const baseScale = 0.82;
    root.scale.set(baseScale, baseScale, baseScale);
    if (hand === 'left') {
      root.scale.x = -baseScale;
    }
    scene.add(root);

    /* ── Palm (hand-shaped) ────────────────────────────────────── */
    const palmShape = createHandPalmShape();
    const palmGeom = new THREE.ExtrudeGeometry(palmShape, {
      depth: 0.85,
      bevelEnabled: true,
      bevelThickness: 0.07,
      bevelSize: 0.07,
      bevelSegments: 4,
    });
    palmGeom.rotateX(-Math.PI / 2);

    const palmMat = new THREE.MeshPhysicalMaterial({
      color: 0x1c2837,
      roughness: 0.32,
      metalness: 0.28,
      clearcoat: 0.4,
      clearcoatRoughness: 0.15,
    });
    const palm = new THREE.Mesh(palmGeom, palmMat);
    palm.position.set(0, -0.08, 0);
    palm.castShadow = true;
    palm.receiveShadow = true;
    root.add(palm);

    const backPlateMat = new THREE.MeshStandardMaterial({
      color: 0x141e2a,
      roughness: 0.55,
      metalness: 0.18,
    });
    const backPlate = new THREE.Mesh(
      new THREE.BoxGeometry(2.2, 0.04, 1.4),
      backPlateMat
    );
    backPlate.position.set(-0.2, 0.78, 0);
    root.add(backPlate);

    /* ── Shared Materials ────────────────────────────────────────── */
    const jointMatTemplate = {
      color: 0x8899aa,
      roughness: 0.18,
      metalness: 0.7,
    };

    const nailMatProps = {
      color: 0x94a3b8,
      roughness: 0.1,
      metalness: 0.82,
    };

    /* ── Fingers ─────────────────────────────────────────────────── */
    const fingerNodes: FingerSceneNode[] = [];
    const motorNodes: Array<{ mesh: THREE.Mesh; mat: THREE.MeshStandardMaterial; slot: number }> = [];
    const fingerLabelAnchors: THREE.Object3D[] = [];

    for (let i = 0; i < 4; i += 1) {
      const layout = FINGER_LAYOUT[i];
      const motorLayout = MOTOR_LAYOUT[i];
      const info = FINGER_LABELS[i];
      const isThumb = info.isThumb;

      const proxRadius = isThumb ? 0.18 : 0.16;
      const proxLength = isThumb ? 0.56 : 0.82;
      const proxTotal = proxLength + 2 * proxRadius;
      const distRadius = isThumb ? 0.15 : 0.14;
      const distLength = isThumb ? 0.38 : 0.52;
      const distTotal = distLength + 2 * distRadius;
      const knuckleR = isThumb ? 0.20 : 0.19;
      const midJointR = isThumb ? 0.17 : 0.16;
      const tipR = isThumb ? 0.14 : 0.13;

      const group = new THREE.Group();
      group.position.set(layout.x, layout.y, layout.z);
      group.rotation.set(layout.base.x, layout.base.y, layout.base.z);
      group.userData.fingerIndex = i;
      group.userData.fingerName = info.name;

      const mat1 = new THREE.MeshPhysicalMaterial({
        color: 0x48586a,
        roughness: 0.28,
        metalness: 0.22,
        clearcoat: 0.25,
        clearcoatRoughness: 0.2,
      });
      const mat2 = new THREE.MeshPhysicalMaterial({
        color: 0x48586a,
        roughness: 0.28,
        metalness: 0.22,
        clearcoat: 0.25,
        clearcoatRoughness: 0.2,
      });
      const mat3 = new THREE.MeshPhysicalMaterial({
        color: 0x48586a,
        roughness: 0.25,
        metalness: 0.25,
        clearcoat: 0.3,
        clearcoatRoughness: 0.15,
      });

      /* Knuckle joint */
      const knuckle = new THREE.Mesh(
        new THREE.SphereGeometry(knuckleR, 20, 20),
        new THREE.MeshStandardMaterial(jointMatTemplate)
      );
      knuckle.castShadow = true;
      knuckle.userData.fingerIndex = i;
      group.add(knuckle);

      /* Proximal phalange */
      const proxGeom = new THREE.CapsuleGeometry(proxRadius, proxLength, 8, 16);
      const proxMesh = new THREE.Mesh(proxGeom, mat1);
      proxMesh.position.set(0, proxTotal / 2, 0);
      proxMesh.castShadow = true;
      proxMesh.userData.fingerIndex = i;

      /* Mid-joint */
      const midJoint = new THREE.Mesh(
        new THREE.SphereGeometry(midJointR, 20, 20),
        new THREE.MeshStandardMaterial(jointMatTemplate)
      );
      midJoint.position.set(0, proxTotal, 0);
      midJoint.castShadow = true;
      midJoint.userData.fingerIndex = i;

      /* Distal pivot (articulation point at mid-joint) */
      const distalPivot = new THREE.Group();
      distalPivot.position.set(0, proxTotal, 0);
      distalPivot.userData.fingerIndex = i;

      const distGeom = new THREE.CapsuleGeometry(distRadius, distLength, 8, 16);
      const distMesh = new THREE.Mesh(distGeom, mat2);
      distMesh.position.set(0, distTotal / 2, 0);
      distMesh.castShadow = true;
      distMesh.userData.fingerIndex = i;

      const tip = new THREE.Mesh(
        new THREE.SphereGeometry(tipR, 20, 20),
        mat3
      );
      tip.position.set(0, distTotal + 0.02, 0);
      tip.castShadow = true;
      tip.userData.fingerIndex = i;

      /* Nail detail */
      const nail = new THREE.Mesh(
        new THREE.BoxGeometry(distRadius * 1.2, 0.08, distRadius * 0.7),
        new THREE.MeshStandardMaterial(nailMatProps)
      );
      nail.position.set(0, distTotal - 0.06, -(distRadius - 0.02));
      nail.userData.fingerIndex = i;
      distalPivot.add(nail);

      distalPivot.add(distMesh);
      distalPivot.add(tip);

      /* Assemble proximal group into the main group */
      group.add(proxMesh);
      group.add(midJoint);
      group.add(distalPivot);

      /* Label anchor (follows fingertip via distal pivot) */
      const labelAnchor = new THREE.Object3D();
      labelAnchor.position.set(0, distTotal + 0.3, 0);
      distalPivot.add(labelAnchor);
      fingerLabelAnchors.push(labelAnchor);

      /* Invisible hitbox for easier click detection */
      const hit = new THREE.Mesh(
        new THREE.BoxGeometry(
          isThumb ? 0.78 : 0.72,
          isThumb ? 2.2 : 2.45,
          isThumb ? 0.72 : 0.64
        ),
        new THREE.MeshBasicMaterial({ transparent: true, opacity: 0 })
      );
      hit.position.set(0, isThumb ? 0.95 : 1.16, 0);
      hit.userData.fingerIndex = i;
      group.add(hit);

      root.add(group);

      /* ── Motor pair ──────────────────────────────────────────── */
      const motorGroup = new THREE.Group();
      motorGroup.position.set(motorLayout.x, motorLayout.y, motorLayout.z);
      motorGroup.rotation.set(0.0, motorLayout.rotY, 0.0);
      motorGroup.userData.fingerIndex = i;

      const motorMatA = new THREE.MeshStandardMaterial({
        color: 0x4a5568,
        roughness: 0.28,
        metalness: 0.48,
      });
      const motorMatB = new THREE.MeshStandardMaterial({
        color: 0x4a5568,
        roughness: 0.28,
        metalness: 0.48,
      });

      const motorA = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.72, 0.46), motorMatA);
      const motorB = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.72, 0.46), motorMatB);
      const motorOffset = isThumb ? 0.22 : 0.2;
      motorA.position.set(-motorOffset, 0.0, 0.0);
      motorB.position.set(motorOffset, 0.0, 0.0);
      motorA.castShadow = true;
      motorB.castShadow = true;
      motorA.userData.fingerIndex = i;
      motorB.userData.fingerIndex = i;
      motorA.userData.motorSlot = i * 2;
      motorB.userData.motorSlot = i * 2 + 1;

      const axleMat = new THREE.MeshStandardMaterial({
        color: 0xc0c8d0,
        roughness: 0.12,
        metalness: 0.82,
      });
      const axleA = new THREE.Mesh(new THREE.CylinderGeometry(0.075, 0.075, 0.24, 16), axleMat.clone());
      const axleB = new THREE.Mesh(new THREE.CylinderGeometry(0.075, 0.075, 0.24, 16), axleMat.clone());
      axleA.rotation.x = Math.PI / 2;
      axleB.rotation.x = Math.PI / 2;
      axleA.position.set(-motorOffset, 0.16, 0.26);
      axleB.position.set(motorOffset, 0.16, 0.26);
      axleA.userData.motorSlot = i * 2;
      axleB.userData.motorSlot = i * 2 + 1;

      const motorCapA = new THREE.Mesh(
        new THREE.CylinderGeometry(0.06, 0.06, 0.32, 10),
        new THREE.MeshStandardMaterial({ color: 0x3a4555, roughness: 0.3, metalness: 0.5 })
      );
      motorCapA.position.set(-motorOffset, 0.38, 0);
      motorCapA.userData.motorSlot = i * 2;

      const motorCapB = new THREE.Mesh(
        new THREE.CylinderGeometry(0.06, 0.06, 0.32, 10),
        new THREE.MeshStandardMaterial({ color: 0x3a4555, roughness: 0.3, metalness: 0.5 })
      );
      motorCapB.position.set(motorOffset, 0.38, 0);
      motorCapB.userData.motorSlot = i * 2 + 1;

      const motorPlate = new THREE.Mesh(
        new THREE.BoxGeometry(isThumb ? 0.78 : 0.86, 0.08, 0.58),
        new THREE.MeshStandardMaterial({ color: 0x2b3545, roughness: 0.4, metalness: 0.28 })
      );
      motorPlate.position.set(0, -0.38, 0.02);
      motorPlate.castShadow = true;

      motorA.add(axleA);
      motorB.add(axleB);
      motorGroup.add(motorPlate);
      motorGroup.add(motorA);
      motorGroup.add(motorB);
      motorGroup.add(motorCapA);
      motorGroup.add(motorCapB);
      root.add(motorGroup);

      motorNodes.push({ mesh: motorA, mat: motorMatA, slot: i * 2 });
      motorNodes.push({ mesh: motorB, mat: motorMatB, slot: i * 2 + 1 });

      fingerNodes.push({
        group,
        distalPivot,
        mats: [mat1, mat2, mat3],
        baseRotX: layout.base.x,
        baseRotY: layout.base.y,
        baseRotZ: layout.base.z,
        motionScale: isThumb ? 0.78 : 1.0,
      });
    }

    /* ── Interaction state ───────────────────────────────────────── */
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let pointerDown = false;
    let dragging = false;
    let dragStartX = 0;
    let dragStartY = 0;
    let prevX = 0;
    let prevY = 0;
    const tmpPos = new THREE.Vector3();

    function resize() {
      const width = Math.max(260, mountEl.clientWidth);
      const height = Math.max(260, mountEl.clientHeight);
      renderer.setSize(width, height, false);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
    }

    function pickTarget(clientX: number, clientY: number): { fingerIndex: number; motorSlot: number } {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);

      const objects = [...fingerNodes.flatMap((n) => n.group.children), ...motorNodes.map((n) => n.mesh)];
      const hits = raycaster.intersectObjects(objects, true);
      if (hits.length === 0) {
        return { fingerIndex: -1, motorSlot: -1 };
      }
      for (const hit of hits) {
        const motorSlot = getMotorSlotFromObject(hit.object);
        if (motorSlot >= 0) {
          return { fingerIndex: -1, motorSlot };
        }
      }
      return { fingerIndex: getFingerIndexFromObject(hits[0].object), motorSlot: -1 };
    }

    function placeLabel(el: HTMLDivElement | null, anchor: THREE.Object3D, text?: string): void {
      if (!el) return;
      if (text !== undefined) el.textContent = text;
      anchor.getWorldPosition(tmpPos);
      tmpPos.project(camera);
      const visible = tmpPos.z > -1 && tmpPos.z < 1;
      if (!visible) {
        el.style.opacity = '0';
        return;
      }
      const width = renderer.domElement.clientWidth;
      const height = renderer.domElement.clientHeight;
      const x = (tmpPos.x * 0.5 + 0.5) * width;
      const y = (-tmpPos.y * 0.5 + 0.5) * height;
      el.style.opacity = '1';
      el.style.transform = `translate(-50%, -50%) translate(${x}px, ${y}px)`;
    }

    /* ── Pointer handlers ────────────────────────────────────────── */
    const onPointerDown = (ev: PointerEvent) => {
      pointerDown = true;
      dragging = false;
      dragStartX = ev.clientX;
      dragStartY = ev.clientY;
      prevX = ev.clientX;
      prevY = ev.clientY;
      renderer.domElement.setPointerCapture(ev.pointerId);
      renderer.domElement.style.cursor = 'grabbing';
    };

    const onPointerMove = (ev: PointerEvent) => {
      if (pointerDown) {
        const moved = Math.hypot(ev.clientX - dragStartX, ev.clientY - dragStartY);
        if (moved > 4) dragging = true;
        if (dragging) {
          const dx = ev.clientX - prevX;
          const dy = ev.clientY - prevY;
          orbitState.yaw -= dx * 0.01;
          orbitState.pitch -= dy * 0.008;
          orbitState.pitch = Math.max(-0.42, Math.min(0.72, orbitState.pitch));
          applyOrbitCamera();
          hoveredFingerRef.current = -1;
          renderer.domElement.style.cursor = 'grabbing';
        }
        prevX = ev.clientX;
        prevY = ev.clientY;
        return;
      }

      const picked = pickTarget(ev.clientX, ev.clientY);
      hoveredFingerRef.current = picked.fingerIndex;
      renderer.domElement.style.cursor = picked.motorSlot >= 0 || picked.fingerIndex >= 0 ? 'pointer' : 'grab';
    };

    const onPointerUp = (ev: PointerEvent) => {
      if (!pointerDown) return;
      pointerDown = false;
      if (renderer.domElement.hasPointerCapture(ev.pointerId)) {
        renderer.domElement.releasePointerCapture(ev.pointerId);
      }
      if (!dragging) {
        const picked = pickTarget(ev.clientX, ev.clientY);
        if (picked.motorSlot >= 0) {
          const ids = configRef.current.ids ?? [];
          const motorId = Number(ids[picked.motorSlot] ?? 0);
          if (motorClickRef.current && Number.isFinite(motorId) && motorId > 0) {
            motorClickRef.current(picked.motorSlot, motorId);
          }
        } else if (picked.fingerIndex >= 0) {
          clickRef.current(picked.fingerIndex);
        }
      }
      dragging = false;
      const picked = pickTarget(ev.clientX, ev.clientY);
      hoveredFingerRef.current = picked.fingerIndex;
      renderer.domElement.style.cursor = picked.motorSlot >= 0 || picked.fingerIndex >= 0 ? 'pointer' : 'grab';
    };

    const onPointerCancel = () => {
      pointerDown = false;
      dragging = false;
      hoveredFingerRef.current = -1;
      renderer.domElement.style.cursor = 'grab';
    };

    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointermove', onPointerMove);
    renderer.domElement.addEventListener('pointerup', onPointerUp);
    renderer.domElement.addEventListener('pointercancel', onPointerCancel);
    renderer.domElement.style.cursor = 'grab';

    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(mountEl);
    resize();

    /* ── Animation loop ──────────────────────────────────────────── */
    let raf = 0;

    const animate = () => {
      const cfg = configRef.current;
      const states = stateRef.current;
      const ids = cfg.ids ?? [];
      const detectedSet = new Set(detectedRef.current);
      const motorDegMap = motorDegreesRef.current;

      for (let i = 0; i < fingerNodes.length; i += 1) {
        const node = fingerNodes[i];
        const stateNorm = stateCloseNorm(states[i] ?? 'middle');
        let targetNorm = stateNorm;
        let sideNorm = 0;

        const idA = Number(ids[i * 2]);
        const idB = Number(ids[i * 2 + 1]);
        const degA = Number(motorDegMap[idA]);
        const degB = Number(motorDegMap[idB]);
        const hasPairTelemetry =
          Number.isFinite(idA)
          && idA > 0
          && Number.isFinite(idB)
          && idB > 0
          && Number.isFinite(degA)
          && Number.isFinite(degB);
        if (hasPairTelemetry) {
          const control = closeSideFromPairTargets(cfg, i, degA, degB);
          targetNorm = closeNormFromTelemetry(control.close, openCommandRef.current, closeCommandRef.current);
          sideNorm = clamp(control.side / 110, -1, 1);
        }

        /* Distribute curl between proximal (group) and distal (pivot) */
        const closeAngle = closeNormToPoseAngle(targetNorm) * node.motionScale;
        const proxTarget = node.baseRotX + closeAngle * 0.55;
        const distTarget = closeAngle * 0.5;

        node.group.rotation.x += (proxTarget - node.group.rotation.x) * 0.17;
        node.group.rotation.y += ((node.baseRotY + sideNorm * 0.18) - node.group.rotation.y) * 0.15;
        node.group.rotation.z += (node.baseRotZ - node.group.rotation.z) * 0.15;
        node.distalPivot.rotation.x += (distTarget - node.distalPivot.rotation.x) * 0.15;

        const isDetected =
          (Number.isFinite(idA) && idA > 0 && detectedSet.has(idA))
          || (Number.isFinite(idB) && idB > 0 && detectedSet.has(idB));
        const color = new THREE.Color(colorForFinger(isDetected, states[i] ?? 'middle'));

        node.mats.forEach((mat) => {
          mat.color.lerp(color, 0.24);
          mat.emissive.setHex(i === hoveredFingerRef.current ? 0x362323 : 0x000000);
        });
      }

      for (let i = 0; i < motorNodes.length; i += 1) {
        const node = motorNodes[i];
        const motorId = ids[node.slot];
        const hasId = typeof motorId === 'number';
        const isDetected = hasId && detectedSet.has(motorId);
        const deg = hasId ? Number(motorDegMap[motorId]) : Number.NaN;
        const hasDeg = Number.isFinite(deg);
        const isSelected = node.slot === selectedMotorRef.current;

        let target = new THREE.Color(0x4a5568);
        if (isSelected) {
          target = new THREE.Color(0xf97316);
        } else if (hasDeg) {
          target = new THREE.Color(0xef4444);
        } else if (isDetected) {
          target = new THREE.Color(0x38bdf8);
        }
        node.mat.color.lerp(target, 0.28);
        node.mat.emissive.setHex(isSelected ? 0x4a1d07 : hasDeg ? 0x220909 : 0x000000);

        const pulse = hasDeg ? 1.0 + Math.min(0.28, Math.abs(deg) / 190) : 1.0;
        node.mesh.scale.set(pulse, pulse, pulse);
      }

      for (let i = 0; i < fingerLabelAnchors.length; i += 1) {
        const finger = FINGER_LABELS[i];
        const fingerEl = fingerLabelRefs.current[i];
        placeLabel(fingerEl ?? null, fingerLabelAnchors[i], `F${finger.id} ${finger.name}`);
      }

      for (let i = 0; i < motorNodes.length; i += 1) {
        const node = motorNodes[i];
        const motorEl = motorLabelRefs.current[i];
        const motorId = ids[node.slot];
        const hasId = typeof motorId === 'number';
        const deg = hasId ? Number(motorDegMap[motorId]) : Number.NaN;
        const measure = Number.isFinite(deg) ? `${deg.toFixed(1)}°` : '--';
        const text = `M${node.slot + 1} ${hasId ? `ID${motorId}` : 'ID?'} ${measure}`;
        placeLabel(motorEl ?? null, node.mesh, text);
      }

      renderer.render(scene, camera);
      raf = requestAnimationFrame(animate);
    };

    raf = requestAnimationFrame(animate);

    /* ── Cleanup ─────────────────────────────────────────────────── */
    return () => {
      cancelAnimationFrame(raf);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('pointercancel', onPointerCancel);
      renderer.dispose();
      envMap.dispose();
      if (renderer.domElement.parentElement === mountEl) {
        mountEl.removeChild(renderer.domElement);
      }

      scene.traverse((obj: THREE.Object3D) => {
        const mesh = obj as THREE.Mesh;
        if (mesh.geometry && typeof mesh.geometry.dispose === 'function') {
          mesh.geometry.dispose();
        }
        if (mesh.material) {
          const mat = mesh.material;
          if (Array.isArray(mat)) {
            mat.forEach((m) => m.dispose());
          } else if (typeof mat.dispose === 'function') {
            mat.dispose();
          }
        }
      });
    };
  }, [hand]);

  const legendRows = useMemo(() => {
    const ids = handConfig.ids ?? [];
    return FINGER_LABELS.map((finger, idx) => {
      const pair = [ids[idx * 2], ids[idx * 2 + 1]].filter((x) => typeof x === 'number') as number[];
      const detected = pair.some((id) => detectedIds.includes(id));
      return {
        idx,
        label: `Finger ${finger.id}`,
        name: finger.name,
        pair,
        detected,
        state: fingerStates[idx] ?? 'middle',
      };
    });
  }, [handConfig.ids, detectedIds, fingerStates]);

  const rootClass = `three-widget ${className}`.trim();

  return (
    <div className={rootClass}>
      <div className="three-canvas-wrap" ref={containerRef}>
        <div className="three-overlay">
          {FINGER_LABELS.map((finger, idx) => (
            <div
              key={`finger-overlay-${finger.id}`}
              className="three-label finger"
              ref={(el) => {
                fingerLabelRefs.current[idx] = el;
              }}
            >
              {`F${finger.id} ${finger.name}`}
            </div>
          ))}
          {Array.from({ length: 8 }).map((_, idx) => (
            <div
              key={`motor-overlay-${idx}`}
              className={`three-label motor ${selectedMotorSlot === idx ? 'selected' : ''}`}
              ref={(el) => {
                motorLabelRefs.current[idx] = el;
              }}
            >
              {`M${idx + 1}`}
            </div>
          ))}
        </div>
      </div>
      {showLegend && (
        <div className="three-legend">
          {legendRows.map((row) => (
            <button
              type="button"
              key={row.idx}
              className={`finger-chip ${row.detected ? 'detected' : 'missing'} ${row.state}`}
              onClick={() => onFingerClick(row.idx)}
            >
              <strong>
                {row.label} ({row.name})
              </strong>
              <span>IDs: {row.pair.join(', ') || 'n/a'}</span>
              <span>{row.detected ? 'detected' : 'not detected'} | state: {row.state}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
