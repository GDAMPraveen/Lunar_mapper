# ISRO Chandrayaan-2 — 3D Lunar Surface GIS (`Lunar_mapper`)

An interactive web-based 3D lunar GIS platform for inspecting **ISRO Chandrayaan-2** orbital imagery (**TMC-2**, **OHRC**, and **IIRS** in PDS4 format). It combines photometric correction, 2.5D/3D terrain reconstruction, Vikram-inspired safe landing-site hazard classification, and print-ready PDF mission reporting inside a lightweight Flask + Docker application.

> **Live Demo:** `https://<your-render-service>.onrender.com` *(update after Render deployment)*  
> **Source Data:** ISRO PRADAN (ISSDC) — Chandrayaan-2 PDS4 Level-2 products

---

## Key Features

- **Pure-Python PDS4 Ingestion:** Parses PDS4 XML labels and raw binary rasters (`.img` / `.qub`) directly with NumPy and ElementTree—no heavy GDAL or `pds4_tools` runtime dependencies. Supports custom uploads (`.xml` + `.img`/`.qub` or `.zip`, up to 100 MB).
- **Photometric Correction & QC:** Applies Lunar-Lambert (with configurable weighting `L`), solar incidence override (or automatic XML extraction), Enhanced (1–99%) vs. Physical display stretch, optional CLAHE, destriping, and a synthetic SIFT/RANSAC geometric consistency check.
- **Interactive 3D Lunar Globe (CesiumJS):** Projects georeferenced footprints onto the lunar ellipsoid with automatic resolution stacking (finest on top), Corrected/Raw toggle, opacity control, lighting, tie pins, context map, and an **IIRS hyperspectral band slider** for 3D cubes.
- **3D Terrain Reconstruction (Three.js):**
  - **Mode A (Relative SfS):** Single-image Shape-from-Shading elevation reconstruction with configurable mesh grid size, sun azimuth, SfS weight, and cutoff.
  - **Mode B / A+B (Calibrated DTM Fusion):** Attach an optional DTM to anchor elevations to metric scale or fuse high-frequency SfS detail with DTM topography.
  - **Interactive Slab Viewer:** Orbit/zoom controls, live cursor elevation readout, vertical exaggeration slider, and four draped texture modes (**Image**, **Hillshade**, **Elevation**, **Hazard**).
- **Safe Landing Site Analyzer:** Scores every valid pixel (`0–100`) using local slope (`55%`), 5×5 elevation roughness plus high-pass optical micro-texture (`25%`), and deep-shadow proximity (`20%`). Default slope limits follow **Chandrayaan-3 Vikram** touchdown thresholds (`Safe <= 8°`, `Max <= 12°`, configurable). Ranks the top-5 spatially separated candidate zones using a border-padded distance transform (`score × sqrt(clearance)`) so safe radii stay strictly inside the surveyed footprint. Clicking any zone flies the globe or 3D camera straight to it.
- **Automated PDF Mission Reports:** Generates downloadable A4 mission reports via ReportLab containing a calibration notice, KPI summary strip, three side-by-side maps (corrected, hillshade, hazard + numbered zones), telemetry and topographic tables, ranked candidate coordinates, an IIRS spectral profile chart (for 3D cubes), and pipeline warnings.

---

## Included Sample Datasets

Five cropped Chandrayaan-2 PDS4 presets (~15 MB total) are bundled in `samples/` so the app works immediately out of the box:

| Preset | Instrument | Focus | Native Resolution | Type |
| :--- | :--- | :--- | :--- | :--- |
| **TMC-2** | TMC-2 | Mare | 5.41 m/px | Panchromatic (2D) |
| **OHRC** | OHRC | Mare | 0.26 m/px | Panchromatic (2D) |
| **IIRS** | IIRS | Mare | 86.5 m/px | Hyperspectral (16-band 3D cube) |
| **TMC-2 Crater** | TMC-2 | Crater | 5.41 m/px | Panchromatic (2D) |
| **OHRC Crater** | OHRC | Crater | 0.26 m/px | Panchromatic (2D) |

Full-scale raw PDS4 products are intentionally excluded from version control and Docker builds via `.gitignore` and `.dockerignore`.

---

## Project Structure

```text
Lunar_mapper/
├── src/
│   ├── app.py              # Flask server, REST API routes, and output caching
│   ├── ingestion.py        # PDS4 XML + binary (.img/.qub) loader and metadata extraction
│   ├── physics.py          # Lunar-Lambert photometric correction, CLAHE, destriping
│   ├── manifold.py         # Lunar spherical projection and corner pixel-to-lat/lon mapping
│   ├── matcher.py          # SIFT/RANSAC synthetic geometric consistency check
│   ├── terrain.py          # SfS (Mode A) and optional DTM fusion (Mode B / A+B)
│   ├── landing.py          # Slope/roughness/shadow scoring, hazard overlay, zone ranking
│   └── report.py           # ReportLab A4 PDF mission report generator
├── templates/
│   └── index.html          # Main UI (CesiumJS globe, controls, landing & report panel)
├── static/
│   ├── terrain_viewer.js   # Three.js interactive 3D terrain slab & pin marker viewer
│   └── outputs/            # Ephemeral cached PNGs, float32 heightmaps, JSON, and PDFs
├── samples/                # Bundled cropped PDS4 presets + manifest.json
├── scripts/                # Offline helpers for extracting sample crops and scanning craters
├── uploads/                # Temporary workspace for custom PDS4 uploads
├── Dockerfile              # Python 3.11-slim + Gunicorn container (Render-ready)
├── requirements.txt        # Python dependencies
├── .gitignore
└── .dockerignore
```

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend & API** | Python 3.11, Flask, Gunicorn |
| **Scientific & CV** | NumPy, SciPy, OpenCV (`opencv-python-headless`), Pillow |
| **Reporting** | ReportLab |
| **Frontend & 3D** | CesiumJS, Three.js, Tailwind CSS (Play CDN), Vanilla JS |
| **Deployment** | Docker, Render |

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the 3D Lunar Surface GIS web interface. |
| `GET` | `/api/health` | Health check endpoint returning service status. |
| `GET` | `/api/presets` | Returns metadata for bundled presets in `samples/`. |
| `POST` | `/api/process` | Ingests a preset or uploaded PDS4 file, runs photometric correction, and returns overlay URLs, bounds, and telemetry. |
| `POST` | `/api/terrain` | Reconstructs the 2.5D elevation grid (`.f32`), texture, hillshade, and cached state (`run_id`). |
| `POST` | `/api/landing` | Runs landing-site hazard classification and top-K zone ranking (reuses a cached `terrain_run_id` or builds terrain automatically). |
| `POST` | `/api/report` | Builds and streams a downloadable A4 PDF mission report from a `landing_run_id` (and optional `process_run_id`). |

---

## Local Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/GDAMPraveen/Lunar_mapper.git](https://github.com/GDAMPraveen/Lunar_mapper.git)
   cd Lunar_mapper
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows (Git Bash)
   source venv/Scripts/activate
   # Linux / macOS
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   > **Note:** `reportlab>=4.2,<5` is pinned for compatibility with Python 3.9–3.12. If you plan to upload GeoTIFF DTMs, install `tifffile` or `rasterio` optionally.

4. **Run the server:**
   ```bash
   FLASK_DEBUG=0 python src/app.py
   ```
   Open **`http://127.0.0.1:5000`** in your browser.

---

## Docker & Render Deployment

### Run locally with Docker
```bash
docker build -t lunar-mapper .
docker run -p 10000:10000 lunar-mapper
```

### Deploy on Render
The included `Dockerfile` uses `python:3.11-slim` with Gunicorn configured for `--workers 1 --threads 2 --timeout 180` to stay comfortably within Render's **512 MB Free tier**.

1. In Render, select **New + → Web Service** and connect this repository.
2. Choose **Docker** as the runtime, branch `main`, and **Health Check Path** `/api/health`.
3. No extra environment variables are required (`PORT` is injected automatically by Render).

---

## Scientific Calibration Note

- **Mode A (Shape-from-Shading only):** Elevations and slopes are **estimated relative relief** derived from single-image shading and should be used for preliminary screening only—not certified metric touchdown clearances.
- **Mode B / A+B (with DTM):** Attaching a matching calibrated DTM (e.g., a Chandrayaan-2 TMC-2 derived DTM) anchors elevations and slopes to metric scale.

---

## Author & Attribution

Built by **Praveen S** ([@GDAMPraveen](https://github.com/GDAMPraveen)).  
Lunar orbital datasets originate from the **Indian Space Research Organisation (ISRO) — PRADAN / ISSDC** Chandrayaan-2 archive.
