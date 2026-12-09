# photo-pose-wintest

Windows CI (GitHub Actions, windows-latest) for the Blender add-on "照片摆姿" (photo → pose).

* `src/photo_pose/` – add-on source
* `tests/` – Blender test scripts (background + GUI screenshot)
* `photos/` – test photos from Pexels (Pexels License, free to use: https://www.pexels.com/license/)

The test character rig is not in this repository. It is downloaded at run time as an AES-256 encrypted
release asset and decrypted with a key stored as an Actions secret; test outputs are uploaded encrypted.
