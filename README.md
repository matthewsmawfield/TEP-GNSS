# Global Time Echoes: Distance-Structured Correlations in GNSS Clocks

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17127229.svg)](https://doi.org/10.5281/zenodo.17127229)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
![Global Time Echoes](site/public/og-image.jpg)

**Author:** Matthew Lukin Smawfield  
**Version:** v0.30 (Jaipur)  
**First published:** 17 September 2025 · **Last updated:** 27 December 2026
**Status:** Preprint  
**DOI:** [10.5281/zenodo.17127229](https://doi.org/10.5281/zenodo.17127229)  
**Website:** [https://mlsmawfield.com/tep/gnss-i/](https://mlsmawfield.com/tep/gnss-i/)  
**Paper Series:** TEP Series · Group B (II. Global Time Echoes: GNSS Atomic Clock Networks) · Paper 1 (`B1`)

## Abstract

<!-- Generated from site/components/abstract.html; update the manuscript source, then run tools/sync_current_corpus_readmes.py. -->

Phase-coherent spectral analysis of 62.7 million station-pair measurements from 364 GNSS stations (2023–2025; effective sample size N_eff ≈ 25–28 independent distance bins after accounting for spatial correlation; see §Methods) reveals systematic distance-structured correlations in clock networks.

These correlations follow an exponential decay with a Temporal Topology correlation length λ_T = 3,330–4,549 km (exponential best fit; bootstrap 95% CIs: CODE 1,198–5,918 km; IGS 3,197–4,871 km; ESA 2,532–3,984 km) and show strong goodness-of-fit when evaluated on distance-binned means across three distinct analysis center solutions on largely shared raw inputs (CODE, IGS Combined, ESA Final; R² = 0.920–0.970; fits are to bin means, not raw pairs).

Cross-solution validation across software-diverse processing chains (Bernese, NAPEOS, and the IGS combination filter), consistent across 12 frequency bands and confirmed through multiple binning schemes and null hypothesis testing, demonstrates these patterns represent persistent empirical correlations not explained by the tested artifacts. The patterns also show dependencies on station elevation and geomagnetic latitude, consistent with screened scalar fields via continuous Temporal Topology: coherence strengthens and correlation lengths extend in quieter mid-latitude and higher-elevation regimes, while high ionospheric activity suppresses rather than generates the signal, and the forward-simulated satellite-visibility kernel is both broader and differently shaped (§4.6).

The primary inference rests on cross-centre distance-structured covariance and λ_T; the following planetary, Chandler, diurnal, and geomagnetic signatures provide complementary physical consistency tests. The correlations show associations with Earth's orbital motion (r = -0.571 to -0.793 across centers), planetary gravitational influences (8 nominally significant event fits, mostly non-event-locked on audit), Chandler wobble modulation (R² = 0.377–0.471), and systematic diurnal temporal variations with synchronized early morning coherence peaks (Local Solar Time). Comprehensive validation demonstrates 23–63× signal-to-null R² enhancement over randomized controls (mean 32.4×, z = 14.4–31.9 across 1,260 null test iterations), with 40.0–52.3% of 388 tests across 19 validation families surviving Bonferroni, empirical-Bayes, and false-discovery-rate corrections. TID exclusion analysis shows 21–23 % signal improvement when excluding high-ionosphere periods—confirming that ionospheric activity acts as a decohering screen on an underlying ground-clock correlation rather than its source (~78% ionosphere-independent baseline), consistent with shorter correlation lengths in the disturbed auroral band and local-night persistence bounding any residual static ionospheric contribution at ≲3% of the coherent signal.

The investigation was structured to test predictions from the foundational Temporal Equivalence Principle (TEP) paper, which suggested a Temporal Topology correlation length (λ_T) of 1,000–10,000 km. The discriminating content is structural rather than the decade-wide prior interval itself: the pooled-band estimate λ_T = 3,330–4,549 km spans the geometric saturation radius R_T(M_⊕) ≈ 4,146 km, which is calibrated on this scale; the correlation is band-localized (control-band R² ≈ 0.6 vs ≈0.95 in the coherent bands), and the per-band decomposition is ordered (tidal-band λ ≈ 3,600–5,900 km declining through post-tidal ≈2,100–2,500 km to ≈1,050–1,450 km at intermediate frequencies, with the exponential fit degrading where coherence collapses). Forward simulation of the satellite-visibility and network-datum channel on the real station geometry bounds its effective decay scale at λ ≳ 6.7×10³ km; conditioned on the real product — true CODE ephemerides and the estimated satellite-clock content itself — the channel remains broader than every measured λ_T (no realisation below λ = 5,075 km across 40 conditioned realisations) and produces a profile shape (near-unity correlation within 1 Mm, sign-definite anticorrelation beyond ~5 Mm) that the measured correlation does not contain (§4.6). The measured terrestrial covariance scale defines the corpus's empirical saturation anchor ρ_T ≈ 20 g/cm³ (R_T(M_⊕) ≈ 4,146 km), which is then propagated without retuning across galactic and stellar regimes in Papers 6 and 11. Across products the fitted scale is conditioned by clock-product construction and estimator band floor: the multi-GNSS MGEX family returns λ = 1,925 ± 123 km, with controlled decomposition on identical station-days bounding spectral-resolution and common-mode contributions at ≲±25% while reproducing the same band-ordered profile and accounting for cross-product phase-index conditioning (Paper 14). The R_T comparison is therefore stated at the cross-product family level (~1.0–4.8×10³ km). Cross-pipeline consistency across software-diverse solutions, raw-RINEX pseudorange/SPP recovery (Paper 3), combined multi-GNSS product validation on a largely held-out 2025–2026 epoch (Paper 14), and the 25-year longitudinal recovery (Paper 2) establish the correlation structure across independent data reductions, observation epochs, and estimator architectures. Raw carrier-phase processing and non-GNSS optical-fiber and two-way satellite time-transfer (TWSTFT) links provide direct tests of the unsuppressed amplitude and baseline scaling across independent timing technologies. A companion 25-year longitudinal CODE analysis is presented at TEP-GNSS-II.

The empirically derived correlation length $\lambda_T$ is a GNSS-sector covariance scale obtained after environmental projection and processing transfer. It is not the screening operator $\mathcal{S}_\Sigma(\mathcal{E})$ itself, and it is not the non-exact (disformal) covariance term, which this measurement does not access.

Current manuscript source: [abstract.html](site/components/abstract.html).

## Related Papers

## The TEP Research Program

| Paper | Repository | Title | DOI |
|-------|-----------|-------|-----|
| **Paper 0** | [TEP](https://github.com/matthewsmawfield/TEP) | Temporal Equivalence Principle: Dynamic Time & Emergent Light Speed | [10.5281/zenodo.16921911](https://doi.org/10.5281/zenodo.16921911) |
| **Paper 1** | **TEP-GNSS** (This repo) | Global Time Echoes: Distance-Structured Correlations in GNSS Clocks | [10.5281/zenodo.17127229](https://doi.org/10.5281/zenodo.17127229) |
| **Paper 2** | [TEP-GNSS-II](https://github.com/matthewsmawfield/TEP-GNSS-II) | Global Time Echoes: 25-Year Temporal Evolution of Distance-Structured Correlations in GNSS Clocks | [10.5281/zenodo.17517141](https://doi.org/10.5281/zenodo.17517141) |
| **Paper 3** | [TEP-GNSS-RINEX](https://github.com/matthewsmawfield/TEP-GNSS-RINEX) | Global Time Echoes: Raw RINEX Validation of Distance-Structured Correlations in GNSS Clocks | [10.5281/zenodo.17860166](https://doi.org/10.5281/zenodo.17860166) |
| **Paper 4** | [TEP-GL](https://github.com/matthewsmawfield/TEP-GL) | Temporal-Spatial Coupling in Gravitational Lensing: A Reinterpretation of Dark Matter Observations | [10.5281/zenodo.17982540](https://doi.org/10.5281/zenodo.17982540) |
| **Paper 5** | [TEP-GTE](https://github.com/matthewsmawfield/TEP-GTE) | Global Time Echoes: Empirical Validation of the Temporal Equivalence Principle | [10.5281/zenodo.18004832](https://doi.org/10.5281/zenodo.18004832) |
| **Paper 6** | [TEP-UCD](https://github.com/matthewsmawfield/TEP-UCD) | Universal Critical Density: Unifying Atomic, Galactic, and Compact Object Scales | [10.5281/zenodo.18064365](https://doi.org/10.5281/zenodo.18064365) |
| **Paper 7** | [TEP-RBH](https://github.com/matthewsmawfield/TEP-RBH) | The Soliton Wake: A Runaway Black Hole as a Gravitational Soliton | [10.5281/zenodo.18059250](https://doi.org/10.5281/zenodo.18059250) |
| **Paper 8** | [TEP-SLR](https://github.com/matthewsmawfield/TEP-SLR) | Global Time Echoes: Optical-Domain Consistency Test via Satellite Laser Ranging | [10.5281/zenodo.18064581](https://doi.org/10.5281/zenodo.18064581) |
| **Paper 9** | [TEP-EXP](https://github.com/matthewsmawfield/TEP-EXP) | What Do Precision Tests of General Relativity Actually Measure? | [10.5281/zenodo.18109760](https://doi.org/10.5281/zenodo.18109760) |
| **Paper 10** | [TEP-COS](https://github.com/matthewsmawfield/TEP-COS) | The Temporal Equivalence Principle: Suppressed Density Scaling in Globular Cluster Pulsars | [10.5281/zenodo.18165798](https://doi.org/10.5281/zenodo.18165798) |
| **Paper 11** | [TEP-H0](https://github.com/matthewsmawfield/TEP-H0) | The Cepheid Bias: Resolving the Hubble Tension | [10.5281/zenodo.18209702](https://doi.org/10.5281/zenodo.18209702) |
| **Paper 12** | [TEP-JWST](https://github.com/matthewsmawfield/TEP-JWST) | The Temporal Equivalence Principle: A Unified Resolution to the JWST High-Redshift Anomalies | [10.5281/zenodo.19000827](https://doi.org/10.5281/zenodo.19000827) |
| **Paper 13** | [TEP-WB](https://github.com/matthewsmawfield/TEP-WB) | The Temporal Equivalence Principle: Temporal Shear Recovery in Gaia DR3 Wide Binaries | [10.5281/zenodo.19102061](https://doi.org/10.5281/zenodo.19102061) |
| **Paper 15** | [TEP-EFA](https://github.com/matthewsmawfield/TEP-EFA) | Temporal Equivalence Principle: Temporal Shear in the Earth Flyby Anomaly | [10.5281/zenodo.19454862](https://doi.org/10.5281/zenodo.19454862) |
| **Paper 16** | [TEP-J0437](https://github.com/matthewsmawfield/TEP-J0437) | Synchronization Holonomy in Pulsar Scintillation | [10.5281/zenodo.19454619](https://doi.org/10.5281/zenodo.19454619) |
| **Paper 17** | [TEP-LLR](https://github.com/matthewsmawfield/TEP-LLR) | Lunar Laser Ranging and the Nordtvedt Effect | [10.5281/zenodo.19446028](https://doi.org/10.5281/zenodo.19446028) |

## Theoretical Foundation

The Temporal Equivalence Principle (TEP) represents an extension of General Relativity, where proper time is treated as a dynamical scalar field. The theoretical framework employs a two-metric geometric structure where matter fields couple to an effective causal metric:

$$\tilde{g}_{\mu\nu} = A(\phi) g_{\mu\nu} + B(\phi) \nabla_\mu\phi \nabla_\nu\phi$$

with a universal conformal coupling $A(\phi) = \exp(2\beta\phi/M_{Pl})$.

**Core Prediction:** Precision timing networks exhibit distance-structured correlations following exponential decay:
$$C(r) = A\cdot\exp(-r/\lambda_T) + C_0$$
with characteristic Temporal Topology correlation lengths ($\lambda_T$) of 1,000–10,000 km for screened scalar field configurations.

**Key Consequence:** Clock synchronization procedures exhibit non-integrable properties, yielding measurable synchronization holonomy in closed-loop time transfer protocols.

## Key Findings

The current findings, numerical results and comparison assumptions are reported in [3. Results](site/components/section_3_results.html), [5. Conclusions](site/components/section_5_conclusions.html). The abstract above is synchronized from the current manuscript.

## Cloud-Based Analysis Execution (Recommended)

**For optimal computational performance and scientific output quality:**

### Cloud Deployment Options

#### GCP High-CPU Analysis (Recommended for Large-Scale)

Professional cloud deployment optimized for Google Cloud Platform high-CPU instances:

**Quick Start:**
```bash
# 1. Set your GCP instance details
export GCP_PROJECT_ID=your-project-id
export GCP_ZONE=us-central1-c  
export GCP_INSTANCE_NAME=your-instance-name

# 2. Deploy and run the complete pipeline
./run_tep_gcp_high_cpu.sh

# 3. Monitor progress (in another terminal)
gcloud compute ssh $GCP_INSTANCE_NAME --zone=$GCP_ZONE --command='cd /mnt/data && tail -f full_pipeline.log'

# 4. Download results when complete
./download_gcp_results.sh
```

**Recommended Instance Type:**
- `n2-highcpu-96`: 96 vCPUs, 96 GB RAM (Maximum performance - recommended)

**What the Pipeline Does:**
- **Automated Setup**: Installs all dependencies (Python packages, system libraries)
- **Complete Analysis**: Runs Steps 1-4 (Data acquisition → Core analysis → Validation → Advanced analysis)
- **Full Date Range**: Analyzes 912 days (2023-01-01 to 2025-06-30)
- **High Performance**: Optimized for 96 vCPUs with parallel processing
- **Comprehensive Output**: Generates 57+ JSON results + 20+ figures + 25+ logs
- **Background Execution**: Runs continuously with detailed logging
- **Easy Download**: Simple script to get all results locally

**Prerequisites:**
- [Google Cloud Platform](https://cloud.google.com/) account with billing enabled
- `gcloud` CLI installed and authenticated
- High-CPU instance created and running

#### Local Pipeline Execution

For development and targeted analysis:

**Complete Pipeline Scripts:**
```bash
# Full pipeline execution (Steps 1.0-4.8)
python scripts/clean_run_full_pipeline.py

# Data acquisition and validation (Steps 1.0-1.2)
python scripts/clean_run_step1_2.py

# Data acquisition only (Step 1.0-1.1)
python scripts/clean_run_step1.py

# Validation suite (Steps 3.0-3.7)
python scripts/clean_run_step3.py

# Validation and advanced analysis (Steps 3.0-4.8)
python scripts/clean_run_step3_4.py

# Advanced analysis only (Steps 4.0-4.8)
python scripts/clean_run_step4.py

# Core analysis only (Step 2.0-2.2)
python scripts/run_step2_only.py
```

**Individual Step Execution:**
```bash
# Core geospatial analysis
python scripts/steps/step_2_core_analysis/step_2_2_tep_geospatial_temporal_analysis.py

# Advanced gravitational-temporal field analysis
python scripts/steps/step_4_advanced_analysis_and_visualization/step_4_4_gravitational_temporal_field_analysis.py
```

**Analysis Components:**
- **Step 2.2:** Comprehensive geospatial temporal analysis including orbital tracking, Chandler wobble detection, and lunar standstill correlations
- **Step 4.4:** Gravitational-temporal field correlation analysis with Earth motion energy hierarchy validation

**Computational Parameters:**
- **Temporal coverage:** Full 2.5-year dataset (2023-2025) with 62.73M station pair measurements across 364 ground stations
- **Expected duration:** 20-60 minutes per major step (total pipeline: ~8-12 hours for complete Steps 1.0-4.8)
- **Requirements:** Local Python environment with scientific computing libraries

**Analytical Advantages:**
- Eliminates local computational infrastructure requirements
- Ensures consistent scientific output formatting across execution environments
- Implements robust error handling with automatic retry mechanisms
- Provides persistent results storage through Google Drive integration
- Optimized for high-performance cloud computing resources

## Analysis Pipeline Execution

### Complete Experimental Protocol

#### Primary Analysis Sequence (Steps 1.0-4.1)
```bash
# Step 1.0: Data provenance and integrity verification
python scripts/steps/step_1_data_acquisition/step_1_0_provenance_snapshot.py

# Step 1.1: GNSS precision clock data acquisition
python scripts/steps/step_1_data_acquisition/step_1_1_tep_data_acquisition.py

# Step 1.2: Coordinate validation and comprehensive audit framework
python scripts/steps/step_1_data_acquisition/step_1_2_tep_coordinate_validation.py

Establishes coordinate system integrity through comprehensive audit procedures. Validates ECEF coordinate data quality, performs integrated station identification audit with spatial analysis, determines authoritative station catalog for correlation analysis, and generates comprehensive validation summary with data-driven metadata. Ensures coordinate data integrity and establishes definitive station catalog for subsequent correlation analysis.

# Step 2.0: Temporal Equivalence Principle correlation analysis (Primary signal detection) ~3-4 hours*
python scripts/steps/step_2_core_analysis/step_2_0_tep_correlation_analysis.py

Implements core TEP signal detection methodology using phase-coherent cross-spectral density analysis. Computes complex cross-spectral density between all station pairs within the 10-500 µHz frequency band, extracts phase-coherent correlations using cos(phase(CSD)), and fits exponential decay models to correlation-distance relationships. Employs band-limited analytical approach preserving essential phase information for TEP signal detection.

# Step 2.1: Data quality validation and transparency framework
python scripts/steps/step_2_core_analysis/step_2_1_data_quality_validation.py

Comprehensive data quality assessment and transparency analysis. Processes quality-filtered correlation data from Step 2.0 with geospatial enrichments (azimuth, local time differences), performs extensive validation including station coverage analysis, temporal discontinuity detection, duplicate identification, outlier validation, boundary phase clustering analysis, and inter-analysis center comparison. Generates comprehensive transparency reports with identified anomalies and analytical recommendations to ensure scientific rigor.

# Step 2.2: Geospatial-temporal correlation analysis
python scripts/steps/step_2_core_analysis/step_2_2_tep_geospatial_temporal_analysis.py

Comprehensive geospatial and temporal analysis framework including astronomical event correlations, orbital mechanics, anisotropy analysis, spherical harmonics, and advanced temporal field studies. Examines correlations with planetary positions, lunar standstill periods, solar eclipse events, and Earth's orbital motion to validate TEP predictions across multiple temporal and spatial scales.

# Step 3.0: Cross-validation framework
python scripts/steps/step_3_validation_suite/step_3_0_tep_cross_validation_suite.py

Comprehensive validation framework implementing block-wise (monthly/spatial), Leave-One-Station-Out (LOSO), Leave-One-Day-Out (LODO), and block bootstrap analyses. Provides rigorous validation of TEP correlation parameters through multiple complementary statistical approaches to ensure analytical robustness.

# Step 3.2: Null hypothesis validation framework
python scripts/steps/step_3_validation_suite/step_3_2_tep_null_tests.py

# Step 4.0: Advanced analytical procedures
python scripts/steps/step_4_advanced_analysis_and_visualization/step_4_0_tep_advanced_analysis.py

# Step 4.1: Scientific visualization generation
python scripts/steps/step_4_advanced_analysis_and_visualization/step_4_1_tep_visualization.py
```

#### Extended Analysis Protocol (Steps 4.2-4.8)
```bash
# Step 4.2: Synthesis visualization generation
python scripts/steps/step_4_advanced_analysis_and_visualization/step_4_2_tep_synthesis_figure.py

# Step 4.3: High-resolution astronomical event analysis
python scripts/steps/step_4_advanced_analysis_and_visualization/step_4_3_high_resolution_astronomical_events.py

# Step 3.3: Methodology validation framework
python scripts/steps/step_3_validation_suite/step_3_3_methodology_validation.py

# Step 3.4: Geographic bias characterization and validation
python scripts/steps/step_3_validation_suite/step_3_4_geographic_bias_validation.py

# Step 3.5: Realistic ionospheric validation procedures
python scripts/steps/step_3_validation_suite/step_3_5_realistic_ionospheric_validation.py

# Step 3.6: Control band analysis (Frequency specificity validation)
python scripts/steps/step_3_validation_suite/step_3_6_control_band_analysis.py

Validates frequency specificity of TEP correlations through analysis of theoretically unmotivated control band (1000-2000 µHz) where no signal is predicted. Implements identical phase-coherent analysis methodology as Step 2.0 but within higher frequency range dominated by white noise processes. Expected outcome: $R^2 \approx 0.05$ in control band versus $R^2 \approx 0.85$ in TEP band (10-500 µHz), demonstrating that observed correlations are not broadband statistical artifacts. Addresses multiple testing concerns and "look-elsewhere effect" criticisms.

# Step 3.7: Bootstrap convergence validation
python scripts/steps/step_3_validation_suite/step_3_7_bootstrap_convergence_validation.py

Validates bootstrap convergence and stability through systematic analysis of bootstrap iteration requirements. Assesses convergence behavior of correlation parameter estimates (λ, A, C₀) across varying bootstrap sample sizes, determines minimum iteration requirements for stable confidence intervals, and validates bootstrap assumption adherence. Ensures robust statistical inference and optimal computational efficiency in bootstrap procedures.

# Step 4.4: Gravitational-temporal field coupling analysis
python scripts/steps/step_4_advanced_analysis_and_visualization/step_4_4_gravitational_temporal_field_analysis.py

# Step 4.5: Comprehensive diurnal and seasonal analysis
python scripts/steps/step_4_advanced_analysis_and_visualization/step_4_5_comprehensive_diurnal_analysis.py

# Step 4.6: Traveling Ionospheric Disturbance exclusion analysis
python scripts/steps/step_4_advanced_analysis_and_visualization/step_4_6_tid_exclusion_analysis.py

# Step 4.7: Multiple comparison correction framework (Final validation)
python scripts/steps/step_4_advanced_analysis_and_visualization/step_4_7_multiple_comparison_corrections.py

Systematic application of multiple comparison correction procedures including Bonferroni, False Discovery Rate (FDR), and Family-wise Error Rate corrections to all statistical tests performed across Steps 2.0-4.8. Ensures robust control of Type I error inflation across the complete analysis pipeline. Must be executed AFTER Step 4.0 completion (requires model comparison results for comprehensive correction).

# Step 4.8: Multiband visualization and analysis
python scripts/steps/step_4_advanced_analysis_and_visualization/step_4_8_multiband_visualization.py

Comprehensive multiband frequency analysis and visualization framework. Analyzes correlation patterns across multiple frequency bands to validate frequency-specific TEP predictions, generates comparative visualizations of amplitude decay and correlation lengths across frequency ranges, and provides spectral analysis overview with post-tidal emphasis. Demonstrates frequency-dependent behavior consistent with TEP theoretical framework.
```

### Analytical Configuration

#### v0.24 Configuration Framework (Jaipur Release - Established Methodology)

**Core Analysis Parameters:**
| Parameter | Default Value | Description |
|-----------|---------------|-------------|
| `TEP_USE_PHASE_BAND` | 1 | Band-limited phase analysis methodology (v0.6 implementation) |
| `TEP_COHERENCY_F1` | $1 \times 10^{-5}$ | Lower frequency boundary (10 µHz) |
| `TEP_COHERENCY_F2` | $5 \times 10^{-4}$ | Upper frequency boundary (500 µHz) |
| `TEP_BINS` | 40 | Distance binning structure for correlation analysis |

**Computational Processing Parameters:**
| Parameter | Default Value | Description |
|-----------|---------------|-------------|
| `TEP_PROCESS_ALL_CENTERS` | 1 | Process all analysis centers (CODE, IGS, ESA) |
| `TEP_WORKERS` | 14 | Number of parallel processing workers |
| `TEP_MEMORY_LIMIT_GB` | 8.0 | Memory allocation limit in GB |
| `TEP_BOOTSTRAP_ITER` | 5000 | Bootstrap iteration count for statistical validation |
| `TEP_NULL_ITERATIONS` | 500 | Null test scrambling iterations |

**Temporal Analysis Parameters:**
| Parameter | Default Value | Description |
|-----------|---------------|-------------|
| `TEP_DATE_START` | 2023-01-01 | Analysis temporal window start date |
| `TEP_DATE_END` | 2025-06-30 | Analysis temporal window end date |
| `TEP_MIN_EPOCHS` | 20 | Minimum observation epochs per station |

**Statistical Validation Parameters:**
| Parameter | Default Value | Description |
|-----------|---------------|-------------|
| `TEP_MIN_BIN_COUNT` | 50 | Minimum station pairs per distance bin |
| `TEP_MIN_BINS_FOR_FIT` | 5 | Minimum bins required for exponential fit |
| `TEP_CORRELATION_LENGTH_INITIAL_GUESS` | 3000 | Initial guess for correlation length (km) |

### Configuration Override

All parameters can be overridden via environment variables. For detailed configuration management, see `scripts/utils/config.py`.

## Scientific Validation Framework

### Comprehensive Validation Suite

The TEP-GNSS framework implements a rigorous multi-tier validation approach:

**Statistical Validation:**
- **Bootstrap Analysis:** 5,000+ iterations with confidence interval estimation
- **Cross-Validation:** Leave-One-Station-Out (LOSO) and Leave-One-Day-Out (LODO) procedures
- **Null Hypothesis Testing:** 1,260 scrambling iterations (20 CODE / 200 IGS / 200 ESA per mode) demonstrating 23–63× (mean 32.4×)  signal enhancement

**Methodological Validation:**
- **Multi-Center Consistency:** Independent validation across CODE, IGS, and ESA analysis centers
- **Frequency Specificity:** Control band analysis demonstrating signal specificity to 10-500 µHz range
- **Geographic Bias Assessment:** Systematic evaluation of spatial sampling effects

**Physical Validation:**
- **Astronomical Correlations:** Coherent coupling to Earth's orbital dynamics and planetary events
- **Temporal Consistency:** Seasonal correlation patterns and diurnal variations
- **Ionospheric Exclusion:** TID analysis demonstrating signal independence from ionospheric effects

## Data Sources and Attribution

### Primary Data Sources

This analysis uses publicly available GNSS clock products from the International GNSS Service (IGS) and its analysis centers. All data sources are freely available for scientific research under IGS Terms of Use.

#### GNSS Clock Products

**Paper 1 (Multi-Center Analysis):**
- **CODE (Center for Orbit Determination in Europe)**
  - Provider: Astronomical Institute, University of Bern (AIUB)
  - Source: http://ftp.aiub.unibe.ch/CODE/
  - Coverage: January 1, 2023 – June 30, 2025 (912 days)
  - Station Pairs: 39.0 million measurements
  - Citation: Steigenberger et al. (2021), Johnston et al. (2017)

- **IGS Combined Products**
  - Provider: International GNSS Service (multi-center weighted combination)
  - Source: https://igs.bkg.bund.de/root_ftp/IGS/products/
  - Coverage: January 1, 2023 – June 30, 2025 (912 days)
  - Station Pairs: 12.9 million measurements
  - Citation: Johnston et al. (2017)

- **ESA (European Space Agency)**
  - Provider: ESA Navigation Support Office
  - Source: http://navigation-office.esa.int/products/gnss-products/
  - Coverage: January 1, 2023 – June 30, 2025 (912 days)
  - Station Pairs: 10.8 million measurements
  - Citation: Fernández (2016), Johnston et al. (2017)

#### Station Coordinates

- **Source:** IGS Network Metadata (ITRF2014/ITRF2020)
- **Access:** https://files.igs.org/pub/station/general/IGSNetworkWithFormer.json
- **Format:** JSON with Cartesian coordinates (X, Y, Z)
- **License:** Freely available under IGS Terms of Use
- **Citation:** Johnston et al. (2017)

### Data Format and Access

- **Clock Products:** RINEX 3 CLK format (compressed: .gz or .Z)
- **Temporal Resolution:** 30-second epochs
- **Quality Control:** Comprehensive filtering and validation (see Step 2.1)
- **Terms of Use:** [IGS Data and Product Disclaimer](https://igs.org/wp-content/uploads/2020/09/IGS-Data-and-Product-Disclaimer-and-Terms-of-Use-200805.pdf)

### Required Citations

When using this analysis framework or data, please cite:

1. **This Work:**
   - Paper 1: Smawfield (2025), DOI: 10.5281/zenodo.17127229
   - Paper 2: Smawfield (2025), DOI: 10.5281/zenodo.17517141

2. **Data Providers:**
   - IGS: Johnston et al. (2017), DOI: 10.1007/978-3-319-42928-1_33
   - CODE: Steigenberger et al. (2021), DOI: 10.1007/s00190-021-01487-8
   - ESA: Fernández (2016), ION GNSS+ 2016
   - JPL Ephemeris: Folkner et al. (2014), IPN Progress Report 42-196
   - Astropy: Astropy Collaboration (2013, 2022)

3. **Software Dependencies:**
   - NumPy, SciPy, Pandas, Matplotlib

### Key References

- **Johnston, G., Riddell, A., & Hausler, G. (2017).** The International GNSS Service. In *Springer Handbook of Global Navigation Satellite Systems* (pp. 967-982). DOI: 10.1007/978-3-319-42928-1_33

- **Steigenberger, P., Montenbruck, O., Dach, R., et al. (2021).** CODE reprocessing 1995-2020: improved GPS orbits and clocks. *Journal of Geodesy*, 95, 65. DOI: 10.1007/s00190-021-01487-8

- **Folkner, W. M., Williams, J. G., Boggs, D. H., Park, R. S., & Kuchynka, P. (2014).** The Planetary and Lunar Ephemerides DE430 and DE431. *IPN Progress Report 42-196*, JPL.

- **Astropy Collaboration (2022).** The Astropy Project: Sustaining and Growing a Community-oriented Open-source Project and the Latest Major Release (v5.0) of the Core Package. *The Astrophysical Journal*, 935(2), 167. DOI: 10.3847/1538-4357/ac7c74

- **Astropy Collaboration (2013).** Astropy: A community Python package for astronomy. *Astronomy & Astrophysics*, 558, A33. DOI: 10.1051/0004-6361/201322068

### Data Availability Statement

All GNSS clock products and station coordinates used in this analysis are publicly available from the International GNSS Service and its contributing analysis centers. The complete analysis pipeline, including data acquisition scripts, is available in this repository under the MIT License. Processed results and supplementary materials are archived on Zenodo with persistent DOIs.

**Cross-Center Validation:** Three independent analysis centers (CODE, IGS Combined, ESA) demonstrate processing-independence with R² = 0.920-0.970 consistency across centers.

## Data Products and Outputs

### Primary Results Structure

```
results/
├── outputs/           # 57+ JSON result files
│   ├── step_2_0_correlation_*.json           # Core correlation analysis
│   ├── step_3_*_validation.json              # Validation suite results
│   ├── step_4_*_advanced_analysis.json       # Advanced analysis outputs
│   └── meta_analysis_comprehensive.json      # Comprehensive meta-analysis
├── figures/          # 20+ publication-quality figures
│   ├── figure_1_TEP_site_themed.png         # Primary correlation figure
│   ├── step_4_2_tep_synthesis_figure.png    # Synthesis visualization
│   └── step_4_4_comprehensive_*.png         # Gravitational analysis
└── tmp/              # Intermediate processing files
    └── streaming/    # TID/Hilbert analysis outputs
```

### Key Scientific Outputs

**Correlation Analysis:**
- Distance-structured correlation coefficients with exponential decay fits
- Characteristic Temporal Topology correlation lengths (λ<sub>T</sub>) across analysis centers
- Statistical significance assessment with bootstrap confidence intervals

**Validation Results:**
- Multi-center consistency metrics (CV = 12.9% inter-center variation)
- Null test enhancement factors (23–63× signal-to-null R² over randomized controls)
- Cross-validation stability assessments ($R^2 = 0.920$-$0.970$)

**Advanced Analysis:**
- Gravitational-temporal field correlations ($r = -0.458$, $p < 10^{-48}$)
- Astronomical event coherence modulations (11 planetary events identified)
- Multiband frequency analysis validating TEP predictions

## Citation and Attribution

### Paper 1: Multi-Center Analysis

```bibtex
@article{smawfield2025globaltimeechoes,
  title={Global Time Echoes: Distance-Structured Correlations in GNSS Clocks (Jaipur v0.30)},
  author={Smawfield, Matthew Lukin},
  journal={Zenodo},
  year={2025},
  doi={10.5281/zenodo.17127229},
  url={https://doi.org/10.5281/zenodo.17127229},
  note={Preprint}
}
```

### Theoretical Framework Citation

```bibtex
@article{smawfield2025tep,
  title={Temporal Equivalence Principle: Theoretical Framework},
  author={Smawfield, Matthew Lukin},
  year={2025},
  doi={10.5281/zenodo.16921911},
  url={https://doi.org/10.5281/zenodo.16921911}
}
```

## License and Distribution

This repository is distributed under the **Creative Commons Attribution 4.0 International License (CC-BY-4.0)**. 

**You are free to:**
- **Share:** Copy and redistribute the material in any medium or format
- **Adapt:** Remix, transform, and build upon the material for any purpose, including commercially

**Under the following terms:**
- **Attribution:** You must give appropriate credit, provide a link to the license, and indicate if changes were made

For complete license terms, see [LICENSE](LICENSE).

## Contact and Collaboration

**Author:** Matthew Lukin Smawfield  
**Email:** matthew@mlsmawfield.com  
**ORCID:** [0009-0003-8219-3159](https://orcid.org/0009-0003-8219-3159)

### Collaboration Invitation

This research presents findings that warrant independent investigation and collaborative validation. I welcome collaboration from researchers in:

- **GNSS/Geodesy:** Independent analysis of precision timing networks
- **Theoretical Physics:** Extensions and refinements of TEP framework  
- **Statistical Methods:** Advanced validation techniques and bias assessment
- **Astronomy/Geophysics:** Correlations with astronomical events and Earth dynamics
- **Metrology:** Atomic clock network analysis and time transfer protocols

For collaboration inquiries, technical discussions, or independent validation efforts, please contact:  
📧 **matthew@mlsmawfield.com**

### Replication and Validation Encouraged

**Independent replication is essential for scientific progress.** These findings challenge conventional understanding and require rigorous independent validation. I strongly encourage researchers to:

- Replicate the analysis using independent methodologies and software implementations
- Challenge the methodology through alternative statistical approaches and bias assessments  
- Extend the dataset to different time periods, analysis centers, or GNSS constellations
- Test alternative explanations for the observed distance-structured correlations
- Propose novel validation approaches that could strengthen or refute the findings

This work is designed for reproducibility. All code, data processing steps, and analysis parameters are fully documented and publicly available. Scientific skepticism is welcomed and necessary—these findings have significant implications that require independent verification.

### Resources

**Repository:** [https://github.com/matthewsmawfield/TEP-GNSS](https://github.com/matthewsmawfield/TEP-GNSS)  
**Website:** [https://mlsmawfield.com/tep/gnss-i/](https://mlsmawfield.com/tep/gnss-i/)  
**DOI:** [10.5281/zenodo.17127229](https://doi.org/10.5281/zenodo.17127229)  

---

---

## Open Science Statement

These are working preprints shared in the spirit of open science—all manuscripts, analysis code, and data products are openly available under Creative Commons and MIT licenses to encourage and facilitate replication. Feedback and collaboration are warmly invited and welcome.

---

**Contact:** matthew@mlsmawfield.com  
**ORCID:** [0009-0003-8219-3159](https://orcid.org/0009-0003-8219-3159)
