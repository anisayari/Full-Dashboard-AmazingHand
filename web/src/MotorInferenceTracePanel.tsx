import { useMemo, type CSSProperties } from 'react';
import type { HandName } from './api';

interface TraceTopNeuron {
  index?: number;
  value?: number;
}

interface TraceLayer {
  key?: string;
  label?: string;
  kind?: string;
  equation?: string;
  size?: number;
  values?: number[];
  mean_abs?: number;
  max_abs?: number;
  top_neurons?: TraceTopNeuron[];
}

interface MotorInferenceTraceIO {
  raw?: number[];
  normalized?: number[];
  model_output_deg?: number[];
  target_deg?: number[];
}

export interface MotorInferenceTrace {
  model_name?: string;
  model_label?: string;
  model_kind?: string;
  source_hand?: HandName | '';
  target_hand?: HandName | '';
  feature_space_remap?: boolean;
  cross_hand_remap?: boolean;
  input?: MotorInferenceTraceIO;
  output?: MotorInferenceTraceIO;
  layers?: TraceLayer[];
}

interface MotorInferenceTracePanelProps {
  title: string;
  trace: MotorInferenceTrace | null;
  predictedTargets?: number[];
  emptyLabel?: string;
}

interface DisplayNode {
  key: string;
  value: number;
  label: string;
}

const MAX_COL_NODES = 8;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function compressNodes(values: number[], maxNodes = MAX_COL_NODES): DisplayNode[] {
  const numeric = values.map((v) => Number(v) || 0);
  if (numeric.length <= maxNodes) {
    return numeric.map((v, i) => ({ key: `n-${i}`, value: v, label: `${i + 1}` }));
  }
  const bucketSize = Math.ceil(numeric.length / maxNodes);
  const nodes: DisplayNode[] = [];
  for (let s = 0; s < numeric.length; s += bucketSize) {
    const slice = numeric.slice(s, s + bucketSize);
    const avg = slice.reduce((sum, v) => sum + v, 0) / Math.max(1, slice.length);
    nodes.push({ key: `n-${s}-${s + slice.length}`, value: avg, label: `${s + 1}` });
  }
  return nodes;
}

function kindColor(kind: string): string {
  switch (kind) {
    case 'linear': return '99,179,237';
    case 'activation': return '249,115,22';
    case 'norm': return '16,185,129';
    case 'residual': return '234,88,12';
    case 'dropout': return '100,116,139';
    case 'derived': return '139,92,246';
    case 'input': return '45,212,191';
    default: return '99,179,237';
  }
}

export default function MotorInferenceTracePanel({
  title,
  trace,
  predictedTargets = [],
  emptyLabel = 'Trace MLP indisponible pour le moment.',
}: MotorInferenceTracePanelProps): JSX.Element {
  const inputValues = useMemo(
    () =>
      Array.isArray(trace?.input?.raw) && trace.input.raw.length > 0
        ? trace.input.raw
        : trace?.input?.normalized ?? [],
    [trace]
  );

  const outputValues = useMemo(() => {
    if (predictedTargets.length === 8) return predictedTargets;
    if (Array.isArray(trace?.output?.target_deg) && trace.output.target_deg.length === 8)
      return trace.output.target_deg;
    if (Array.isArray(trace?.output?.model_output_deg) && trace.output.model_output_deg.length === 8)
      return trace.output.model_output_deg;
    return [];
  }, [predictedTargets, trace]);

  const layerCards = useMemo(
    () => (Array.isArray(trace?.layers) ? trace.layers.filter(Boolean) : []),
    [trace]
  );

  const inputScale = useMemo(
    () => Math.max(0.25, inputValues.reduce((mx, v) => Math.max(mx, Math.abs(Number(v) || 0)), 0)),
    [inputValues]
  );

  const inputNodes = useMemo(() => compressNodes(inputValues), [inputValues]);

  const badge = trace
    ? trace.cross_hand_remap
      ? `${trace.source_hand || '?'}→${trace.target_hand || '?'}`
      : `${trace.target_hand || '?'}`
    : '';

  const modelText = trace?.model_kind || trace?.model_name || 'mlp';

  return (
    <div className="trace-flow-panel">
      <div className="trace-flow-head">
        <strong>{title}</strong>
        <span className="trace-flow-model">{modelText}</span>
        {badge && <span className="trace-flow-badge">{badge}</span>}
        {trace?.feature_space_remap && <span className="trace-flow-badge warn">remap</span>}
      </div>

      {!trace && <div className="trace-flow-empty">{emptyLabel}</div>}

      {trace && (
        <div className="trace-flow-body">
          <div className="trace-flow-diagram" aria-label="Trace MLP compacte">
            <div className="trace-flow-col input" title={`Input · ${inputValues.length}`}>
              <div className="trace-col-neurons">
                {inputNodes.map((node, ni) => {
                  const intensity = clamp(Math.abs(node.value) / inputScale, 0, 1);
                  const rgb = kindColor('input');
                  return (
                    <div
                      key={`in-${node.key}`}
                      className="trace-neuron"
                      title={`F${node.label}: ${node.value.toFixed(3)}`}
                      style={{
                        '--t-rgb': rgb,
                        '--t-level': intensity.toFixed(4),
                      } as CSSProperties}
                    />
                  );
                })}
                {inputNodes.length === 0 && <div className="trace-flow-empty trace-flow-empty-mini">—</div>}
              </div>
            </div>

            {layerCards.map((layer, li) => {
              const values = Array.isArray(layer.values) ? layer.values : [];
              const nodes = compressNodes(values);
              const maxAbs = Math.max(0.2, Number(layer.max_abs) || 0.2);
              const rgb = kindColor(layer.kind || 'linear');

              return (
                <div
                  key={layer.key || `l-${li}`}
                  className="trace-flow-col"
                  title={`${layer.label || `L${li + 1}`} · ${layer.size || values.length}`}
                >
                  <div className="trace-col-neurons">
                    {nodes.map((node, ni) => {
                      const intensity = clamp(Math.abs(node.value) / maxAbs, 0, 1);
                      return (
                        <div
                          key={`${layer.key || li}-${node.key}`}
                          className="trace-neuron"
                          title={`${node.label}: ${node.value.toFixed(3)}`}
                          style={{
                            '--t-rgb': rgb,
                            '--t-level': intensity.toFixed(4),
                          } as CSSProperties}
                        />
                      );
                    })}
                    {nodes.length === 0 && <div className="trace-flow-empty trace-flow-empty-mini">—</div>}
                  </div>
                </div>
              );
            })}
          </div>

          <div className="trace-output-strip">
            {outputValues.map((val, i) => {
              const num = Number(val) || 0;
              const intensity = clamp(Math.abs(num) / 150, 0, 1);
              return (
                <div
                  key={`out-${i}`}
                  className="trace-output-neuron"
                  style={{
                    '--t-level': intensity.toFixed(4),
                  } as CSSProperties}
                >
                  <span className="trace-motor-id">M{i + 1}</span>
                  <span className="trace-motor-deg">{num.toFixed(1)}°</span>
                </div>
              );
            })}
            {outputValues.length === 0 && <div className="trace-flow-empty">—</div>}
          </div>
        </div>
      )}
    </div>
  );
}
