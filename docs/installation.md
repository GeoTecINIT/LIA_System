# Installation

## Requirements

| Requirement | Version | Notes |
|---|---|---|
| Python | ≥ 3.11 | Declared in `pyproject.toml`. The container images use 3.11. Verified working on 3.12. |
| Docker Engine | ≥ 20.10 | Only for the Compose demo and the platform adapter. |
| Docker Compose | v2 (`docker compose`) | Only for the demo. |
| MQTT broker | Mosquitto 2.x or any MQTT 3.1.1 broker | Provided by the demo; supply your own otherwise. |
| Disk | ~2 GB | Dominated by TensorFlow. |

No GPU is required. The model is small (92,353 parameters) and trains acceptably
on CPU.

## Dependencies

| Package | Constraint | Used for |
|---|---|---|
| `paho-mqtt` | ≥ 1.6 | MQTT client, both roles |
| `tensorflow` | ≥ 2.15 | Backend for Keras |
| `keras` | ≥ 3.0 | Model definition and training |
| `numpy` | **< 2.0** | Arrays and weight serialization |
| `pandas` | ≥ 2.0 | Reading and cleaning sensor frames |
| `scikit-learn` | ≥ 1.0 | `MinMaxScaler` |
| `mlflow` | ≥ 2.0 | Optional experiment tracking |
| `requests` | ≥ 2.0 | Optional HTTP history provider |
| `docker` | ≥ 7.0 | Only the platform adapter |

> **The `numpy < 2.0` pin is load-bearing.** It is required by the TensorFlow /
> Keras versions this project targets. Relaxing it will surface as ABI errors on
> import, not as a clean failure.

`python-dotenv` is *not* a dependency. It is optional: install it if you want
`.env` file support, and the loader silently does nothing if it is absent.

### `requirements.txt` vs `pyproject.toml`

`requirements.txt` holds **runtime dependencies only** — it is what the Docker
images install, so test tooling does not belong in it. `pyproject.toml` is the
authoritative package metadata and additionally declares the `[test]` extra.

For development, prefer the editable install with the extra.

## Install for development

```bash
git clone https://github.com/GeoTecINIT/LIA_System.git
cd LIA_System

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -e ".[test]"
```

Verify:

```bash
python -c "import lia_system; print(lia_system.__version__)"   # 0.1.0
python -m pytest                                                # 27 passed
```

## Install as a dependency

```bash
pip install .
```

Or without installing at all, by pointing `PYTHONPATH` at the source tree:

```bash
PYTHONPATH=src python -m lia_system.examples.generate_synthetic_data --help
```

## Build the container images

The Compose demo builds them for you. To build them by hand — for the platform
adapter, whose defaults expect these tags:

```bash
docker build -f docker/server.Dockerfile -t lia-system-server:latest .
docker build -f docker/client.Dockerfile -t lia-system-client:latest .
```

Both images are `python:3.11-slim`, install `requirements.txt` plus the package
in editable mode, and enter through their `docker_entrypoint` module — which
supervises the runtime, restarts it after a crash, and maintains the PID file
that the image's `HEALTHCHECK` reads.

## Platform notes

**Windows.** Use WSL 2. TensorFlow's native Windows support has been limited since
2.11.

**macOS (Apple Silicon).** `tensorflow` may need to be `tensorflow-macos` plus
`tensorflow-metal` depending on your TensorFlow version. Everything else is
unchanged.

**Linux.** No special steps. CUDA is optional and not required.

## Known issues

- **`Could not find cuda drivers` on startup.** Informational. TensorFlow logs it
  on any machine without a GPU and falls back to CPU. Not an error.
- **First run is slow.** TensorFlow import takes several seconds, and the first
  `model.fit` pays one-off graph-compilation cost.
- **`numpy` 2.x conflicts.** If another package in your environment pulls in
  numpy ≥ 2.0, install this project in a dedicated virtual environment.
- **TFLite export failures.** Expected; the feature is experimental and disabled
  by default. See [data-and-model.md](data-and-model.md#tflite-export).

## Next steps

- [User guide](user-guide.md) — run the demo, then your own data.
- [Configuration reference](configuration.md) — every environment variable.
- [Architecture](architecture.md) — how the pieces fit together.
