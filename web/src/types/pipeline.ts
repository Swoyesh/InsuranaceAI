export type DamageClass =
  | 'scratch'
  | 'dent'
  | 'crack'
  | 'lamp broken'
  | 'glass shatter'
  | 'tire flat'

export interface Instance {
  yolo_class: DamageClass | string
  yolo_conf: number
  stage1_class: DamageClass | string
  stage1_prob: number
  severity: number | null | string
  severity_original?: number | null
  estimated_cost_usd?: number | null
  panel_group_id?: number | string
  counted_in_total?: boolean
  source_image?: string
}

export interface Stage4Dedup {
  dropped_count?: number
  dropped?: Array<{
    dropped_index?: number
    dropped_class?: string
    panel_group_id?: number | string
    kept_index?: number
    reason?: string
  }>
}

export interface PanelMerge {
  kept_index?: number
  kept_class?: string
  merged_index?: number
  merged_class?: string
  cosine_sim?: number
}

export interface CostMeta {
  region?: string
  region_factor?: number
  as_of_date?: string
  computed_on?: string
  years_elapsed?: number
  class_inflation?: Record<string, {
    inflation_factor?: number
    inflation_source?: string
    meta?: { series_id?: string }
  }>
}

export interface CostUncertainty {
  k_final?: number
  terms?: {
    baseline?: number
    image_area_fraction?: number
    avg_stage1_uncertainty?: number
    yolo_stage1_disagreement_rate?: number
    non_fred_live_inflation_rate?: number
  }
}

export interface CompoundDamage {
  multiplier?: number
  severe_panel_group_count?: number
  severe_panel_group_ids?: Array<number | string>
  rule?: string
}

export interface AggregateSeverityOverride {
  applied?: boolean
  aggregate_frac?: number
  unique_panels?: number
  avg_stage1_conf?: number
  area_threshold?: number
  panel_threshold?: number
  confidence_threshold?: number
  gates_passed?: { area?: boolean; panels?: boolean; confidence?: boolean }
  promoted_indices?: number[]
  rule?: string
}

export interface FraudSignals {
  exif?: { score?: number; flags?: string[] }
  phash?: {
    score?: number
    closest_match?: string
    hamming_distance?: number
    reference_size?: number
  }
  ela?: { score?: number; concentration?: number }
}

export interface AiFootprint {
  triggered?: boolean
  bump?: number
  rule?: string
  file_extension?: string
  conditions_met?: { no_exif?: boolean; phash_zero?: boolean; ela_zero_or_png?: boolean }
}

export interface FraudResult {
  fraud_score: number
  flag_threshold: number
  flagged?: boolean
  hard_gate?: string
  worst_image?: string
  weights?: { exif: number; phash: number; ela: number }
  signals?: FraudSignals
  ai_footprint?: AiFootprint
}

export interface VehicleConsistency {
  image_count?: number
  image_names?: string[]
  pairwise_similarity?: (number | null)[][]
  triggered?: boolean
  threshold?: number
  min_similarity?: number
  verdict?: string
  offending_pair?: {
    image_a_name?: string
    image_b_name?: string
    cosine_similarity?: number
  }
  car_detected?: boolean[]
  error?: string
}

export interface PipelineResult {
  combined?: boolean
  image_count?: number
  instance_count?: number
  unique_panel_count?: number
  instances?: Instance[]
  panel_merges?: PanelMerge[]
  stage4_dedup?: Stage4Dedup
  total_estimated_cost_usd?: number | null
  base_estimated_cost_usd?: number | null
  total_cost_low_usd?: number | null
  total_cost_high_usd?: number | null
  cost_meta?: CostMeta
  cost_uncertainty?: CostUncertainty
  compound_damage?: CompoundDamage
  aggregate_severity_override?: AggregateSeverityOverride
  vehicle_consistency?: VehicleConsistency
  fraud?: FraudResult
}

export interface AnalyzeResponse {
  data: PipelineResult
  overlays: string[]
}
