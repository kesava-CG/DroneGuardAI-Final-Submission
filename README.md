# DroneGuard AI — Final Submission

The default view is a local-bundle KIOS recorded-drone monitor. It plays the original 1,026-frame video and overlays the saved YOLO person/car detections, ByteTrack predicted IDs, confidence values, and movement trails from the included database. No detector or tracker runs at application startup. Playback uses an assumed 24 FPS because the original capture rate is unknown.

The 14 security events, zones, authorizations, and telemetry are simulated. They are labeled separately from the real recorded footage and model-prediction overlays; they are not verified real security incidents. The Apartment Security Demo and Synthetic Drone Demo remain separate views. VisDrone remains disabled.

## KIOS attribution and modifications

Footage and annotations: “Aerial Dataset for Car and Person Detection” by Alexandros Vasileiadis, Antonis Savva, and Christos Kyrkou, KIOS Research and Innovation Center of Excellence. Dataset record: [Zenodo DOI 10.5281/zenodo.21216709](https://doi.org/10.5281/zenodo.21216709). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dataset creators do not endorse DroneGuard AI.

**Modifications:** source JPEG frames were reconstructed and re-encoded as H.264 MP4. The dashboard overlays the saved YOLO person and car detections, ByteTrack predicted IDs, confidence values, and movement trails. Playback assumes 24 FPS; the original capture frame rate is unknown. Fictional zones and simulated events and telemetry are displayed with explicit simulated-data labels.

The project owner confirmed privacy approval on 2026-12-31 for the original KIOS video and the derived detections, predicted tracking IDs, confidence values, and trails included here. No reviewer name or additional approval details are recorded. See [KIOS release and privacy record](docs/kios_release.md).

## Run locally

Python 3.14 is the target runtime.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app works without a Gemini key and uses deterministic answers. To enable Gemini, set `DRONEGUARD_LLM_API_KEY` in the process environment or Streamlit Secrets. Optional settings are `DRONEGUARD_LLM_BASE_URL` and `DRONEGUARD_LLM_MODEL`. Do not commit a key. Request limits and deterministic fallback are preserved.

## Streamlit Community Cloud

Select `app.py` as the entry point and Python 3.14 as the runtime. No secret is required for fallback mode. Add `DRONEGUARD_LLM_API_KEY` in Streamlit Secrets only if Gemini wording is wanted. KIOS assets are bundled and SHA-256 checked; the KIOS player does not download assets. VisDrone remains gated.

## Included KIOS data

- `outputs/kios_sim/v1-public/kios_playback.mp4` — original unblurred H.264 KIOS recording.
- `outputs/kios_sim/v1-public/kios_sim.sqlite` — saved predictions, simulated rules/events, evidence links, and simulated telemetry.

`kios_eval.sqlite`, ground-truth identity matches, raw frame datasets, annotation archives, private clip mappings, privacy-review working files, VisDrone assets, and API secrets are excluded.
