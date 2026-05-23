export interface ModelMetrics {
  MAE: number;
  MSE: number;
  RMSE: number;
  R2: number;
  model: string;
}

export interface Thresholds {
  model_name: string;
  score_type: string;
  method: string;
  quantile: number;
  threshold: number;
  warning_quantile?: number;
  visual_warning_threshold?: number | null;
  split_source?: string;
  train_samples?: number;
  test_samples?: number;
}

export interface ShapGlobalRow {
  feature: string;
  mean_abs_shap: number;
  mean_shap: number;
  model: string;
  sample_size: number;
  rank: number;
}

export interface ModelSelectionRow {
  model: string;
  RMSE_test: number;
  selection_rmse_cv?: number;
  selection_source?: string;
}

export interface OptunaBestParams {
  [model: string]: Record<string, number | string | boolean>;
}

export interface GlobalState {
  export_date: string;
  active_model: string;
  total_analyzed_laps: number;
  total_anomalous_samples: number;
  total_samples: number;
  thresholds: Thresholds;
  model_metrics: ModelMetrics[];
  model_selection?: ModelSelectionRow[];
  optuna_best_params?: OptunaBestParams;
  shap_global?: ShapGlobalRow[];
  selection_policy?: string | null;
  severities_available: string[];
  manifest: {
    laps_index: string;
    laps_dir: string;
  };
  conventions: Record<string, string>;
}

export interface LapIndex {
  LapUID: string;
  Year: number;
  GP: string;
  Driver: string;
  LapNumber: number;
  max_anomaly_score: number;
  mean_anomaly_score: number;
  anomaly_count: number;
  sample_count: number;
  max_severity: string;
  top_sample_in_lap: number;
  anomaly_rate: number;
}

export interface TelemetrySample {
  SampleInLap: number;
  Distance: number;
  X: number | null;
  Y: number | null;
  Speed: number | null;
  Throttle: number | null;
  Brake: number | null;
  RPM: number | null;
  nGear: number | null;
  DRS: number | null;
  y_delta_d_1s?: number;
  prediction_error?: number;
  absolute_error?: number;
  anomaly_score: number;
  severity: string;
  threshold?: number;
  visual_warning_threshold?: number | null;
  y_true: number;
  y_hat: number;
  is_anomaly?: boolean;
}

export interface ShapLocal {
  feature: string;
  shap_value: number;
  raw_feature_value: number;
  abs_shap_value?: number;
  rank?: number;
}

export interface SelectedAnomaly {
  SampleInLap: number | null;
  shap_local: ShapLocal[];
}

export interface ReferenceMetadata {
  LapUID: string;
  Year: number | null;
  GP: string | null;
  Driver: string | null;
  LapNumber: number | null;
}

export interface LapDetail {
  metadata: {
    LapUID: string;
    Year: number;
    GP: string;
    Driver: string;
    LapNumber: number;
    max_anomaly_score: number;
    max_severity: string;
    has_reference_lap: boolean;
  };
  telemetry: TelemetrySample[];
  reference_telemetry: TelemetrySample[];
  reference_metadata: ReferenceMetadata | null;
  selected_anomaly: SelectedAnomaly;
}
