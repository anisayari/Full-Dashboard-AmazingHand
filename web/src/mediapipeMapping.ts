export interface MappingLandmark {
  x: number;
  y: number;
  z?: number;
}

interface Vec3 {
  x: number;
  y: number;
  z: number;
}

interface PalmFrame {
  x: Vec3;
  y: Vec3;
  z: Vec3;
  center: Vec3;
  scale: number;
}

export interface FingerMetrics {
  close: number;
  side: number;
}

const SIDE_ANGLE_LIMIT_RAD = 0.72;
const THUMB_SIDE_ANGLE_LIMIT_RAD = 1.05;

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function clamp01(value: number): number {
  return clamp(value, 0, 1);
}

function dot(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

function norm(v: Vec3): number {
  return Math.sqrt(dot(v, v));
}

function normalize(v: Vec3): Vec3 {
  const n = norm(v);
  if (!Number.isFinite(n) || n < 1e-8) {
    return { x: 0, y: 0, z: 0 };
  }
  return { x: v.x / n, y: v.y / n, z: v.z / n };
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

function scale(v: Vec3, k: number): Vec3 {
  return { x: v.x * k, y: v.y * k, z: v.z * k };
}

function add(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z };
}

function projectOnPlane(v: Vec3, normal: Vec3): Vec3 {
  return sub(v, scale(normal, dot(v, normal)));
}

function average(points: Vec3[]): Vec3 {
  if (points.length === 0) {
    return { x: 0, y: 0, z: 0 };
  }
  const sum = points.reduce((acc, point) => add(acc, point), { x: 0, y: 0, z: 0 });
  return scale(sum, 1 / points.length);
}

function angle01(a: Vec3, b: Vec3): number {
  return Math.acos(clamp(dot(a, b), -1, 1)) / Math.PI;
}

function distance(a: Vec3, b: Vec3): number {
  return norm(sub(a, b));
}

function inverseDistanceScore(value: number): number {
  return 1 / (1 + Math.max(0, value));
}

function toVec3(landmarks: MappingLandmark[], index: number): Vec3 | null {
  const point = landmarks[index];
  if (!point) {
    return null;
  }
  const x = Number(point.x);
  const y = Number(point.y);
  const z = Number(point.z ?? 0);
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
    return null;
  }
  return { x, y, z };
}

function direction(landmarks: MappingLandmark[], aIdx: number, bIdx: number): Vec3 | null {
  const a = toVec3(landmarks, aIdx);
  const b = toVec3(landmarks, bIdx);
  if (!a || !b) {
    return null;
  }
  const d = normalize(sub(b, a));
  if (norm(d) < 1e-8) {
    return null;
  }
  return d;
}

function sideAngleFromDirection(directionVec: Vec3, frame: PalmFrame): number {
  const planar = projectOnPlane(directionVec, frame.z);
  const planarNorm = norm(planar);
  if (!Number.isFinite(planarNorm) || planarNorm < 1e-8) {
    return 0;
  }
  const dir = normalize(planar);
  const localX = dot(dir, frame.x);
  const localY = dot(dir, frame.y);
  return Math.atan2(localX, localY);
}

function thumbSideAngleFromDirection(directionVec: Vec3, frame: PalmFrame): number {
  const planar = projectOnPlane(directionVec, frame.z);
  const planarNorm = norm(planar);
  if (!Number.isFinite(planarNorm) || planarNorm < 1e-8) {
    return 0;
  }
  const dir = normalize(planar);
  const localX = dot(dir, frame.x);
  const localY = dot(dir, frame.y);
  return Math.atan2(localY, localX);
}

export function computePalmFrame(landmarks: MappingLandmark[]): PalmFrame | null {
  if (!Array.isArray(landmarks) || landmarks.length < 21) {
    return null;
  }
  const wrist = toVec3(landmarks, 0);
  const indexMcp = toVec3(landmarks, 5);
  const middleMcp = toVec3(landmarks, 9);
  const ringMcp = toVec3(landmarks, 13);
  const pinkyMcp = toVec3(landmarks, 17);
  if (!wrist || !indexMcp || !middleMcp || !ringMcp || !pinkyMcp) {
    return null;
  }

  const xAxis = normalize(sub(indexMcp, pinkyMcp));
  const ySeed = normalize(sub(middleMcp, wrist));
  let zAxis = normalize(cross(xAxis, ySeed));
  if (norm(xAxis) < 1e-6 || norm(ySeed) < 1e-6 || norm(zAxis) < 1e-6) {
    return null;
  }

  const yAxis = normalize(cross(zAxis, xAxis));
  if (norm(yAxis) < 1e-6) {
    return null;
  }
  zAxis = normalize(cross(xAxis, yAxis));
  if (norm(zAxis) < 1e-6) {
    return null;
  }

  const center = average([wrist, indexMcp, middleMcp, ringMcp, pinkyMcp]);
  const palmWidth = distance(indexMcp, pinkyMcp);
  const palmLength = (distance(wrist, indexMcp) + distance(wrist, middleMcp) + distance(wrist, pinkyMcp)) / 3;
  const palmScale = Math.max(1e-4, (palmWidth + palmLength) * 0.5);

  return { x: xAxis, y: yAxis, z: zAxis, center, scale: palmScale };
}

function computeStandardFingerMetrics(
  landmarks: MappingLandmark[],
  finger: { mcp: number; pip: number; dip: number; tip: number },
  frame: PalmFrame
): FingerMetrics | null {
  const mcpPoint = toVec3(landmarks, finger.mcp);
  const tipPoint = toVec3(landmarks, finger.tip);
  const proximal = direction(landmarks, finger.mcp, finger.pip);
  const middle = direction(landmarks, finger.pip, finger.dip);
  const distal = direction(landmarks, finger.dip, finger.tip);
  const ray = direction(landmarks, finger.mcp, finger.tip);
  if (!mcpPoint || !tipPoint || !proximal || !middle || !distal || !ray) {
    return null;
  }

  const pipCurl = angle01(proximal, middle);
  const dipCurl = angle01(middle, distal);
  const jointCurl = clamp01(pipCurl * 0.58 + dipCurl * 0.42);
  const palmFold = clamp01((1 - dot(ray, frame.y)) * 0.5);
  const tipPalmDistance = distance(tipPoint, frame.center) / frame.scale;
  const mcpTipDistance = distance(mcpPoint, tipPoint) / frame.scale;
  const palmProximity = inverseDistanceScore(tipPalmDistance);
  const fingerShortening = inverseDistanceScore(mcpTipDistance);
  const close = clamp01(
    jointCurl * 0.55
    + palmFold * 0.2
    + palmProximity * 0.15
    + fingerShortening * 0.1
  );

  const sideAngle = sideAngleFromDirection(ray, frame);
  const side = clamp(sideAngle / SIDE_ANGLE_LIMIT_RAD, -1, 1);

  return { close, side };
}

function computeThumbMetrics(landmarks: MappingLandmark[], frame: PalmFrame): FingerMetrics | null {
  const tipPoint = toVec3(landmarks, 4);
  const indexMcp = toVec3(landmarks, 5);
  const middleMcp = toVec3(landmarks, 9);
  const base = direction(landmarks, 1, 2);
  const middle = direction(landmarks, 2, 3);
  const distal = direction(landmarks, 3, 4);
  const ray = direction(landmarks, 1, 4);
  const sideDir = direction(landmarks, 2, 4);
  if (!tipPoint || !indexMcp || !middleMcp || !base || !middle || !distal || !ray || !sideDir) {
    return null;
  }

  const mcpCurl = angle01(base, middle);
  const ipCurl = angle01(middle, distal);
  const jointCurl = clamp01(mcpCurl * 0.52 + ipCurl * 0.48);
  const tipToIndex = distance(tipPoint, indexMcp) / frame.scale;
  const tipToMiddle = distance(tipPoint, middleMcp) / frame.scale;
  const tipToPalm = distance(tipPoint, frame.center) / frame.scale;
  const opposition = clamp01(
    inverseDistanceScore(Math.min(tipToIndex, tipToMiddle)) * 0.65
    + inverseDistanceScore(tipToPalm) * 0.35
  );
  const acrossPalm = clamp01((dot(ray, frame.y) + 1) * 0.5);
  const awayFromThumbAxis = clamp01((1 - dot(ray, frame.x)) * 0.5);
  const close = clamp01(
    jointCurl * 0.35
    + opposition * 0.35
    + acrossPalm * 0.2
    + awayFromThumbAxis * 0.1
  );

  const sideAngle = thumbSideAngleFromDirection(sideDir, frame);
  const side = clamp(sideAngle / THUMB_SIDE_ANGLE_LIMIT_RAD, -1, 1);

  return { close, side };
}

export function computeFingerMetrics(
  landmarks: MappingLandmark[],
  fingerIndex: number,
  frame: PalmFrame
): FingerMetrics | null {
  if (fingerIndex === 0) {
    return computeStandardFingerMetrics(landmarks, { mcp: 5, pip: 6, dip: 7, tip: 8 }, frame);
  }
  if (fingerIndex === 1) {
    return computeStandardFingerMetrics(landmarks, { mcp: 9, pip: 10, dip: 11, tip: 12 }, frame);
  }
  if (fingerIndex === 2) {
    return computeStandardFingerMetrics(landmarks, { mcp: 13, pip: 14, dip: 15, tip: 16 }, frame);
  }
  if (fingerIndex === 3) {
    return computeThumbMetrics(landmarks, frame);
  }
  return null;
}
