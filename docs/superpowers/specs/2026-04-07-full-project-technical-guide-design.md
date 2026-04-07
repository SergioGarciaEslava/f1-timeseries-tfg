# Full Project Technical Guide Design

## Context

The project already contains:

- a multi-phase pipeline for Formula 1 telemetry extraction and preprocessing,
- TSFEL feature selection,
- baseline training,
- offline evaluation,
- anomaly detection based on residuals,
- drift detection with ADWIN,
- visual inspection of anomalous laps.

The user now needs a separate study-oriented document that serves two purposes at once:

1. help them learn the full project in depth before a meeting with TFG supervisors,
2. provide technically sound, academically defensible material that can later be reused in the thesis memory.

The requested document is not an operational README. It is a deep technical guide with theory, project-specific decisions, practical explanations, and references.

## Goal

Produce a separate markdown document that explains the full project in detail, from theory to implementation decisions, with enough depth to study from it and enough rigor to support TFG discussion and writing.

## Non-Goals

- Do not replace the main `README.md` as the project quick-start document.
- Do not rewrite the thesis itself in this change.
- Do not add new experimental features or change code behavior.
- Do not create a literature review covering the whole anomaly detection field exhaustively.

## Audience

Mixed audience:

- the student, who needs didactic explanations of concepts and decisions,
- TFG supervisors, who need methodological justification and precise terminology,
- the future thesis document, which may reuse selected paragraphs.

## Deliverable

A new markdown document, likely `docs/guia_tecnica_tfg.md`, written in Spanish, with:

- concept explanations from first principles where needed,
- project-specific grounding in the current codebase,
- references to official documentation and academic sources,
- sections that can be reused in thesis drafting.

## Content Scope

The document will cover the full project, with more depth in the stages that matter most for defense and current work:

- problem definition,
- Formula 1 telemetry and FastF1 basics,
- time series concepts needed for the project,
- dataset construction pipeline,
- target definition,
- manual and rolling features,
- TSFEL concepts and selection process,
- training design and why the split is done by `LapUID`,
- baseline models and practical memory constraints,
- evaluation artifacts and their interpretation,
- anomaly detection by residual,
- thresholding by train quantile,
- drift detection and ADWIN,
- anomaly inspection by reference lap,
- current limitations,
- what can and cannot be claimed from the results.

## Proposed Structure

### 1. Project overview

- problem being solved,
- pipeline phases,
- main artifacts,
- why this is a regression-plus-anomaly-analysis project rather than a pure anomaly benchmark.

### 2. Theoretical foundations

- time series basics,
- telemetry as multivariate time series,
- supervised regression,
- residuals,
- anomaly vs outlier vs drift,
- leakage,
- grouped train/test split,
- why temporal ordering matters.

### 3. Data extraction and dataset construction

- FastF1 sessions, laps, telemetry and weather,
- clean lap filtering,
- resampling to 1 Hz,
- target creation,
- per-sample representation inside each lap,
- parquet persistence.

### 4. Feature engineering

- physical variables and derived variables,
- rolling features,
- TSFEL feature extraction,
- why TSFEL is used,
- why selection is necessary.

### 5. Feature selection with TSFEL

- constant/NaN cleaning,
- correlation filtering,
- mutual information,
- ranking persistence,
- why only part of TSFEL may be used at training time.

### 6. Training methodology

- split by `LapUID`,
- why this reduces leakage,
- model set,
- scaling,
- one-hot encoding,
- memory constraints,
- why the project filters years and samples full laps.

### 7. Evaluation

- regression metrics used,
- artifact interpretation,
- what baseline comparison does and does not prove.

### 8. Anomaly detection

- residual-based anomaly score,
- quantile thresholding on train,
- why train and test anomaly rates differ,
- aggregation by sample, lap, driver and GP.

### 9. Drift detection

- concept drift in this project,
- ordering of anomaly scores,
- ADWIN mechanics,
- role of `delta` and `clock`,
- optional detectors and why they are currently disabled.

### 10. Visual inspection of anomalies

- ranking anomalous laps,
- reference lap selection,
- alignment by distance,
- interpretation of speed/throttle/brake/RPM and track plots,
- what conclusions are legitimate and what conclusions are too strong.

### 11. Engineering constraints and memory decisions

- large parquet handling,
- why training, anomaly scoring and inspection have different memory profiles,
- why the pipeline now reads partial parquet subsets,
- what configuration parameters affect anomaly behavior indirectly.

### 12. Defense guide

- how to justify the current approach,
- how to talk about validity without overclaiming,
- how to present limits to supervisors,
- example phrasing for anomaly case studies.

### 13. Glossary

- concise definitions of the key terms used across the project.

### 14. References

- official library documentation,
- core academic references,
- selected didactic references where useful.

## Reference Strategy

The document should prioritize:

1. official documentation for library behavior,
2. academic papers or formal survey references for methodology,
3. limited didactic references for intuitive explanations where helpful.

Expected reference families:

- FastF1 documentation,
- TSFEL documentation and TSFEL software paper,
- scikit-learn documentation for model selection, scaling and model APIs,
- River documentation for ADWIN,
- Bifet and Gavaldà on ADWIN,
- Chandola, Banerjee and Kumar on anomaly detection surveys.

## Style Requirements

- Spanish prose.
- Mixed didactic-academic tone.
- Explanations should start from the concept, then connect it to the project.
- Avoid inflated or vague claims.
- Be explicit about assumptions, limitations and practical trade-offs.
- Include concrete file and artifact references from the repository where useful.

## Project Grounding Requirements

The guide must reflect the code as it exists now, including:

- training on filtered years,
- optional row limits,
- anomaly detection reusing the training split,
- phase 8 loading only the required laps for inspection,
- current config values where they matter for explanation.

## Risks to Control

- Writing generic theory that does not map back to the repository.
- Overclaiming anomaly detection validity.
- Confusing point anomalies with drift events.
- Explaining the code without explaining the methodological reason for each decision.
- Explaining concepts only at a high level and skipping the simple foundations the user asked for.

## Implementation Boundary

This work should create or modify only documentation files unless a small README link is needed later.
