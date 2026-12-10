# photo-pose-wintest

Windows CI (GitHub Actions, windows-latest) for the Blender add-on "照片摆姿" (photo → pose). Current add-on version: 0.3.0.

* `src/photo_pose/` – add-on source (v0.3: `plaus.py` front/back plausibility, `contact.py` mesh-based no-clip)
* `ci/photo_pose_v02.zip` – the previous release, used as the baseline in the front/back + clipping regression
* `tests/` – Blender test scripts
  * `bl_test2.py` – full background suite (install, AI setup, rig mapping, apply on all four figures, no-clip check)
  * `fb_eval.py` – front/back + clipping regression (v0.2 vs v0.3, same measurement, renders photo | front | side)
  * `gui_shot2.py` – real GUI run with panel screenshots
  * `upgrade_test.py` – upgrade from a broken v0.1 install
  * `labels.json` – hand-made front/back labels for the regression photos
* `photos/`, `photos_fb/` – test photos from Pexels (Pexels License, free to use: https://www.pexels.com/license/)

Workflow `win` (manual dispatch) inputs: `versions`, `gui`, `photo`, `upgrade`, `fb`, `fb02` (also run the v0.2 baseline in fb jobs).

The test character rig is not in this repository. It is downloaded at run time as an AES-256 encrypted
release asset and decrypted with a key stored as an Actions secret; test outputs are uploaded encrypted.
