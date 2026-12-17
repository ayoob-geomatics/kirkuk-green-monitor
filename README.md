# Kirkuk Green Monitor

Weekly Sentinel-2 (NDVI, NDRE) monitor. Academic, noncommercial research project.

- `update.py` runs every Wednesday on GitHub Actions and writes `site/data.enc` (encrypted).
- `site/` is the installable app. The data opens only with the app password.
- Secrets needed: `EE_KEY`, `PARKS_DATA`, `APP_PASSWORD`. Never upload them as files.
