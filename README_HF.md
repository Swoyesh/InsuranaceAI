---
title: Insurance Damage AI
emoji: 🚗
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
short_description: 6-stage CV pipeline for damaged-car claim analysis
---

# Insurance Damage AI

Upload a photo of a damaged car and get a full claim in under a minute — segmentation, damage type, severity, deduplicated panels, repair cost with an uncertainty band, and a fraud audit.

React frontend served at `/`, Gradio fallback at `/gradio`, JSON API at `/api/analyze`.
