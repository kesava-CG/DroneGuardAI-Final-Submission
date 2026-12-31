# KIOS release and privacy record

## Approval record

The project owner confirmed privacy approval on **2026-12-31**. The confirmed scope covers the original KIOS video and the derived person/car detections, predicted tracking IDs, confidence values, and movement trails included in this submission. No individual reviewer name or additional sign-off details were provided, so none are recorded here. The approval record does not imply endorsement by the dataset creators.

## Dataset attribution

Alexandros Vasileiadis, Antonis Savva, and Christos Kyrkou, KIOS Research and Innovation Center of Excellence, “Aerial Dataset for Car and Person Detection,” Zenodo, [https://doi.org/10.5281/zenodo.21216709](https://doi.org/10.5281/zenodo.21216709). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The creators do not endorse DroneGuard AI.

## Modifications

The source JPEG frames were reconstructed and re-encoded as an H.264 MP4. The dashboard overlays saved YOLO person and car detections, ByteTrack predicted IDs, confidence values, and movement trails from the included prediction database. Playback uses an assumed 24 FPS; the original capture FPS is unknown. The dashboard adds fictional zones and simulated security events and telemetry, each labeled SIMULATED.

## Package boundary

This submission includes only the recorded video and `kios_sim.sqlite` prediction database needed by the monitoring view. It excludes `kios_eval.sqlite`, ground-truth identity matches, raw frames, annotation archives, private clip mappings, privacy-review work files, and VisDrone data. The bundled prediction database is checked against its recorded size and SHA-256 before use.
