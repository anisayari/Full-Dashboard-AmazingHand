import { computePalmFrame, type MappingLandmark } from './mediapipeMapping';

export interface NormalizedFingerCommand {
  close: number;
  side: number;
}

export interface PoseSample {
  features: number[];
  outputs: NormalizedFingerCommand[];
}

export interface GuidedPoseModel {
  samples: PoseSample[];
  featureCount: number;
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

export function extractPoseFeatures(landmarks: MappingLandmark[]): number[] | null {
  const frame = computePalmFrame(landmarks);
  if (!frame || !Array.isArray(landmarks) || landmarks.length < 21) {
    return null;
  }

  const features: number[] = [];
  for (const point of landmarks) {
    const px = Number(point.x);
    const py = Number(point.y);
    const pz = Number(point.z ?? 0);
    if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) {
      return null;
    }

    const dx = px - frame.center.x;
    const dy = py - frame.center.y;
    const dz = pz - frame.center.z;
    const sx = (dx * frame.x.x + dy * frame.x.y + dz * frame.x.z) / frame.scale;
    const sy = (dx * frame.y.x + dy * frame.y.y + dz * frame.y.z) / frame.scale;
    const sz = (dx * frame.z.x + dy * frame.z.y + dz * frame.z.z) / frame.scale;
    features.push(sx, sy, sz);
  }

  return features;
}

export function buildGuidedPoseModel(samples: PoseSample[]): GuidedPoseModel | null {
  if (!Array.isArray(samples) || samples.length < 12) {
    return null;
  }
  const featureCount = Array.isArray(samples[0]?.features) ? samples[0].features.length : 0;
  if (featureCount <= 0) {
    return null;
  }
  const valid = samples.filter(
    (sample) =>
      Array.isArray(sample.features)
      && sample.features.length === featureCount
      && Array.isArray(sample.outputs)
      && sample.outputs.length === 4
  );
  if (valid.length < 12) {
    return null;
  }
  return {
    samples: valid.map((sample) => ({
      features: [...sample.features],
      outputs: sample.outputs.map((out) => ({
        close: clamp(Number(out.close) || 0, 0, 1),
        side: clamp(Number(out.side) || 0, -1, 1),
      })),
    })),
    featureCount,
  };
}

function squaredDistance(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i += 1) {
    const diff = (a[i] ?? 0) - (b[i] ?? 0);
    sum += diff * diff;
  }
  return sum;
}

export function predictGuidedPoseModel(
  model: GuidedPoseModel | null,
  features: number[] | null
): NormalizedFingerCommand[] | null {
  if (!model || !features || features.length !== model.featureCount || model.samples.length === 0) {
    return null;
  }

  const ranked = model.samples
    .map((sample) => ({
      sample,
      distance: squaredDistance(sample.features, features),
    }))
    .sort((a, b) => a.distance - b.distance);

  const k = Math.max(1, Math.min(9, ranked.length));
  const neighbors = ranked.slice(0, k);
  const sigma = Math.max(0.015, Math.sqrt(neighbors[k - 1]?.distance ?? neighbors[0]?.distance ?? 0.015));

  const sums = [
    { close: 0, side: 0, weight: 0 },
    { close: 0, side: 0, weight: 0 },
    { close: 0, side: 0, weight: 0 },
    { close: 0, side: 0, weight: 0 },
  ];

  for (const item of neighbors) {
    const weight = Math.exp(-item.distance / (2 * sigma * sigma));
    for (let finger = 0; finger < 4; finger += 1) {
      const out = item.sample.outputs[finger] ?? { close: 0, side: 0 };
      sums[finger].close += out.close * weight;
      sums[finger].side += out.side * weight;
      sums[finger].weight += weight;
    }
  }

  return sums.map((acc) => {
    const denom = acc.weight > 1e-6 ? acc.weight : 1;
    return {
      close: clamp(acc.close / denom, 0, 1),
      side: clamp(acc.side / denom, -1, 1),
    };
  });
}
