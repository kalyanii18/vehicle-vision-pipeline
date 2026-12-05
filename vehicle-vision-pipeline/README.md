# Real-time Vehicle Detection & Analytics with NVIDIA DeepStream

An end-to-end computer-vision pipeline that ingests live video (RTSP stream or file), detects, tracks and
classifies vehicles in real time on the GPU, and shows the analytics on a live web dashboard.

## What it does

| Stage | Component | Output |
|---|---|---|
| Ingest | `uridecodebin` (NVDEC hardware decode) + `nvstreammux` | batched frames, RTSP reconnect |
| Detect | `nvinfer` PGIE, TrafficCamNet-class ResNet detector | Car, Bicycle, Person, Roadsign boxes |
| Track | `nvtracker` (NvDCF) | persistent ID per object |
| Classify | `nvinfer` SGIE, VehicleTypeNet | coupe / sedan / suv / truck / van / large vehicle |
| Analyse | pad probe + `pipeline/analytics.py` | unique counts, per-class / per-type counts, line crossing (in/out), FPS |
| Visualise | `nvdsosd`, FastAPI, WebSocket, Chart.js | annotated live video + KPI cards + charts |

## Architecture

```
 RTSP / file
     |
 uridecodebin -> nvstreammux -> nvinfer (PGIE) -> nvtracker -> nvinfer (SGIE)
                                                                    |
                                          nvvideoconvert -> nvdsosd (pad probe: metadata -> analytics)
                                                                    |
                                      nvvideoconvert -> videorate -> jpegenc -> appsink
                                                                    |
                    +------------------ background threads ---------+
                    |  POST /api/metrics (JSON, 2 Hz)   POST /api/frame (JPEG, 10 Hz)
                    v
              FastAPI dashboard  --WebSocket-->  browser (KPIs, charts)
                                 --MJPEG------>  browser (annotated video)
```

Design choices worth knowing:

* **The probe never blocks.** It only copies metadata into plain Python objects and updates in-memory counters.
  Network I/O happens on separate publisher threads, which keep only the latest frame, so a slow dashboard can't stall inference.
* **`analytics.py` has no DeepStream imports**, so the counting logic is unit-tested without a GPU.
* **Configs for the models are generated** from the ones shipped with your DeepStream version
  (`scripts/setup_models.sh`), so model/engine settings always match the installed release.
* **Line crossing** uses the bottom-centre of each box and a 3 px dead-band, so box jitter doesn't double count.

## Repository layout

```
configs/app_config.yml      all pipeline settings (documented inline)
pipeline/main.py            GStreamer pipeline construction, bus handling, reconnect, shutdown
pipeline/probes.py          DeepStream metadata probe + on-screen overlay
pipeline/analytics.py       counting, line crossing, FPS (pure Python)
pipeline/publisher.py       non-blocking push of metrics/frames to the dashboard
dashboard/server.py         FastAPI backend (REST + WebSocket + MJPEG)
dashboard/static/index.html dashboard UI
scripts/setup_models.sh     generates nvinfer configs from the DeepStream samples
scripts/mock_feed.py        fake metrics for developing the UI without a GPU
tests/test_analytics.py     unit tests
```

## Requirements

* Linux with an NVIDIA GPU (or a Jetson), recent NVIDIA driver
* Docker + NVIDIA Container Toolkit (recommended), or a native DeepStream 7.x install
* Network access to pull `nvcr.io/nvidia/deepstream` (free NGC account may be required)

## Quick start (Docker Compose)

```bash
git clone <your-repo-url> && cd vehicle-vision-pipeline
docker compose up --build
```

Open **http://localhost:8000**. The first start builds TensorRT engines, which takes a few minutes; later starts reuse them.
By default it processes DeepStream's bundled `sample_720p.mp4` in a loop.

## Repository handoff

This repository is ready to push to a new GitHub remote. Generated runtime output is ignored; the demo-safe dashboard can be reviewed without an NVIDIA GPU, while the `pipeline/` package is the production DeepStream path.

### Installation

```bash
git clone <your-repo-url>
cd vehicle-vision-pipeline
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/dashboard.txt
python -m pip install -r requirements/pipeline.txt
```

For the complete GPU path, use Docker with NVIDIA Container Toolkit. The Dockerfile pins the DeepStream base image and installs the matching `pyds` wheel.

### Execution commands

```bash
# Full stack, recommended for a GPU host
docker compose up --build

# Dashboard only (no GPU required)
uvicorn dashboard.server:app --host 0.0.0.0 --port 8000

# Synthetic feed for UI development without a GPU
python3 scripts/mock_feed.py http://127.0.0.1:8000

# Production DeepStream pipeline
./scripts/setup_models.sh
python3 -m pipeline.main --config configs/app_config.yml
```

### Pipeline configuration

All runtime settings live in `configs/app_config.yml`. CLI flags take precedence over environment variables, which take precedence over YAML values.

| Setting | Purpose |
|---|---|
| `source.uri` / `SOURCE_URI` | Local file, `file://` URI, or RTSP stream |
| `streammux.width`, `streammux.height` | Inference coordinate space |
| `pgie.config` | Primary detector config generated by `setup_models.sh` |
| `tracker.*` | NvDCF tracker library, config, and working resolution |
| `sgie.enabled` | Enable vehicle-type classification |
| `analytics.count_labels` | Classes treated as vehicles |
| `analytics.counting_line` | Normalised line coordinates for in/out counts |
| `output.mode` | `dashboard`, `display`, `file`, or `fake` |
| `dashboard.url` / `DASHBOARD_URL` | Metrics and JPEG publisher destination |

Example overrides:

```bash
SOURCE_URI=rtsp://user:pass@camera-ip:554/stream \
DASHBOARD_URL=http://127.0.0.1:8000 \
python3 -m pipeline.main --config configs/app_config.yml --output dashboard
```

### GitHub publishing

Create an empty repository in GitHub, then run:

```bash
git init
git add .
git commit -m "Initial vehicle vision pipeline"
git branch -M main
git remote add origin https://github.com/<your-user>/<your-repo>.git
git push -u origin main
```

Do not commit camera credentials, private upload URLs, TensorRT engine caches, or generated files under `output/`.

The preview handoff also includes a silent full-screen WebM walkthrough generated from the dashboard's walkthrough mode.

Use your own source:

```bash
# a video file: put it in ./data and set  source.uri: /app/data/traffic.mp4  in configs/app_config.yml
# or a live RTSP camera:
SOURCE_URI=rtsp://user:pass@192.168.1.20:554/stream docker compose up
```

> If your DeepStream image is not 7.1 / Python 3.10, change `DS_IMAGE` and `PYDS_WHEEL` in the `Dockerfile`
> to a matching pair (wheels: https://github.com/NVIDIA-AI-IOT/deepstream_python_apps/releases).

## Manual run (without Compose)

Inside a DeepStream container (or a native install with `pyds` installed):

```bash
pip3 install -r requirements/pipeline.txt
./scripts/setup_models.sh                                   # generates configs/pgie_config.txt, sgie_vehicletype_config.txt

# terminal 1 - dashboard (any machine; no GPU needed)
pip3 install -r requirements/dashboard.txt
uvicorn dashboard.server:app --host 0.0.0.0 --port 8000

# terminal 2 - pipeline
python3 -m pipeline.main --config configs/app_config.yml
```

CLI flags: `--source <uri|path>`, `--output dashboard|display|file|fake`, `--dashboard-url <url>`, `-v`.

| Mode | Use |
|---|---|
| `dashboard` | default, streams annotated video + metrics to the web UI |
| `display` | local window (`nveglglessink`), needs a desktop / X11 |
| `file` | writes `output/annotated.mp4` (finalised on Ctrl+C) |
| `fake` | no output, runs as fast as possible, good for FPS benchmarks |

## Configuration reference (`configs/app_config.yml`)

| Key | Meaning |
|---|---|
| `source.uri` | file path, `file://` or `rtsp://` URL (env `SOURCE_URI`) |
| `source.loop` | loop files at EOF |
| `source.reconnect.*` | RTSP retry policy (`enabled`, `max_retries`, `delay_sec`) |
| `streammux.width/height` | processing resolution; all coordinates (boxes, counting line) are in this space |
| `streammux.batch_size` | number of sources |
| `pgie.config` / `sgie.config` | nvinfer configs (generated by `setup_models.sh`); set `sgie.enabled: false` to skip classification |
| `tracker.*` | tracker library, YAML config (NvDCF) and working resolution |
| `analytics.count_labels` | detector classes treated as vehicles |
| `analytics.counting_line` | `start`/`end` as normalised (0-1) coordinates |
| `output.mode` | see table above |
| `dashboard.url` | where the pipeline posts metrics (env `DASHBOARD_URL`) |

Precedence: CLI flag, then environment variable, then YAML.

### Metric definitions

* **Vehicles counted**: distinct tracker IDs of `count_labels` seen since start (each vehicle counted once).
* **In view now**: vehicles in the current frame.
* **Crossed in / out**: line crossings. "in" is from the negative to the positive side of the line vector
  (for the default left-to-right line: top to bottom of the image). Swap `start`/`end` to flip.
* **FPS**: rolling average over the last 60 processed frames.
* If the tracker loses and re-acquires a vehicle it may get a new ID, so "counted" can slightly overcount in heavy occlusion.

## Dashboard API

| Endpoint | Description |
|---|---|
| `GET /` | dashboard page |
| `WS /ws` | live metrics push |
| `GET /video_feed` | MJPEG annotated video |
| `GET /api/metrics` | latest metrics JSON |
| `GET /healthz` | health check |

## Develop without a GPU

```bash
python3 -m unittest discover -s tests -v          # analytics tests
uvicorn dashboard.server:app --port 8000 &
python3 scripts/mock_feed.py                      # fake data, UI comes alive
```

## Troubleshooting

* **`Could not create GStreamer element 'nvinfer'`**: you are not inside the DeepStream container/environment.
* **"Decoder output is not in NVMM memory"**: run `/opt/nvidia/deepstream/deepstream/user_additional_install.sh` (done in the Dockerfile).
* **`No module named pyds`**: install the wheel matching your DeepStream version (see the Dockerfile).
* **Dashboard says "Waiting for pipeline"**: check `DASHBOARD_URL`; the pipeline logs a warning if it can't reach it.
* **Slow first start**: TensorRT engine build; it's cached afterwards.
* **Chart.js**: the page loads it from cdnjs; for an offline demo, download it into `dashboard/static/` and change the `<script src>`.

## Extending

* Replace the detector with YOLO via a custom `nvinfer` parser (`custom-lib-path`, `parse-bbox-func-name`).
* Swap the HTTP bridge for Kafka (`nvmsgconv` + `nvmsgbroker`) or Redis pub/sub.
* Use `nvdsanalytics` for ROI occupancy and multi-line configs in addition to the Python line counter.
* Multi-camera: raise `streammux.batch_size` and add sources.
