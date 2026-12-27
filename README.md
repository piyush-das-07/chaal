# CHAAL
### Understand every move.

A local football video analytics application combining computer vision research
with synchronized match review, player/team analysis and source-linked reports.

**Status: local preview.** Analytics describe experimental visible-player estimates.
This repository does not claim production-grade tracking, calibration or tactical accuracy.

## What you can explore

- **Matches:** import short local clips, inspect them and reopen cached analyses.
- **Review:** synchronized footage and pitch, frame stepping, annotations, clips and moments.
- **Analyze:** player overlays, team shape, spatial proximity and tactical visualization presets.
- **Players and Teams:** observation heatmaps, trajectories, average positions, width/depth and centroids.
- **Corrections:** source-bound team/role edits with history and undo; independent landmark review.
- **Reports:** print-ready HTML with browser Save as PDF, plus JSON, CSV and PNG exports.

The match workspace shares one dark theme and retains source frame context across modes.
Video panels use the native footage aspect ratio to preserve the complete image.

## Run locally

The primary development environment is Windows with Python 3.14. A GPU is not
required for source browsing or the synthetic tests. Model inference depends on
separately available local weights and compute.

```powershell
git clone https://github.com/piyush-das-07/chaal.git
cd chaal
py -3.14 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements/runtime.txt -r requirements/development.txt
.venv/Scripts/python.exe -m src.launch
```

Then open **http://127.0.0.1:8766/app/** and create a local account. The application
starts with an empty match library. All local accounts share that computer's library.
Import is separate from processing; model analysis starts only when explicitly requested.
`Launch CHAAL.cmd` opens the same application after the environment is prepared.

The public repository includes **source, tests, configurations and documentation**.
It excludes match videos, datasets, model checkpoints, private annotations, local
account databases, environment files and generated caches. Existing weights and
reviewed external calibration components must be supplied separately for relevant
inference paths. No private development matches are bundled or automatically downloaded.
Some research scripts intentionally reference local artifacts that are not distributed.

## Validation

Last full local automated run: **338 passed, two skipped**; Ruff passed.
Isolated Chrome checks cover navigation, source-frame preservation, correction/undo,
report/PDF rendering and responsive layouts. Native footage/overlay fit was checked
at desktop and laptop sizes. These are functional checks, not independent model accuracy.

```powershell
.venv/Scripts/python.exe -m experiments.run_automated_tests -q
.venv/Scripts/ruff.exe check src tests experiments
```

Use the automated runner above. Historical manual inference scripts are preserved
under `tests/` and excluded by that runner.

## Architecture

```mermaid
flowchart LR
    A[Local video] --> B[Detection and tracking]
    B --> C[Team and role estimates]
    B --> D[Pitch calibration]
    C --> E[Saved observations]
    D --> E
    E --> F[Review and Analyze]
    E --> G[Visible-player metrics]
    H[Human review and independent checks] --> F
    G --> I[Reports and exports]
```

| Directory | Purpose |
|---|---|
| `src/detection`, `src/tracking` | Existing detection, player and ball tracking research |
| `src/teams` | Team/role handling and source-bound review |
| `src/pitch`, `src/calibration` | Pitch geometry, camera mapping and validation gates |
| `src/studio`, `src/tactical` | Local application, metrics, visualization and reports |
| `src/evaluation`, `tests` | Evaluation tools and functional/synthetic tests |
| `experiments` | Focused research, diagnostics, benchmarks and browser checks |
| `docs` | Architecture, methodology, research history and limitations |

## Documentation

- [User guide](docs/CHAAL_USER_GUIDE.md)
- [Architecture](docs/CHAAL_ARCHITECTURE.md)
- [Feature matrix](docs/FEATURE_MATRIX.md)
- [Known limitations](docs/KNOWN_LIMITATIONS.md)
- [Validation report](docs/FINAL_VALIDATION_REPORT.md)
- [Educational project overview](EDUCATIONAL_PROJECT_OVERVIEW.md)

## Current limits

Independent real-footage calibration review remains pending, and unvalidated video
projection is withheld. IDs represent tracklets; visible players are not complete
teams. Futsal model outputs remain experimental pending indoor validation. Physical
speed/distance, possession, passing and verified coaching conclusions are unavailable.
Ustad is a specified future analyst, not an open-ended conversational model here.

Selected research tools can refer to local artifacts excluded from this public
source snapshot. Internal coordination documents are not distributed. Third-party software,
weights, data and footage retain their own terms. No third-party weights or datasets
are redistributed through this repository.
