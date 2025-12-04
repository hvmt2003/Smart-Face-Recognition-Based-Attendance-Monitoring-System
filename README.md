# Face Recognition Backend Microservice

## Overview
This microservice:
- Accepts HTTP triggers from ESP32 (`/trigger_entry`).
- Performs single-shot face recognition with your webcam.
- Logs attendance to SQLite (default).
- Sends Telegram notifications (optional).

## Prereqs
- Python 3.10+
- `libgl1-mesa-glx` on Linux for OpenCV GUI support.

## Setup (local)
1. Create and activate virtualenv:
   ```bash
   python -m venv venv
   source venv/bin/activate      # (Windows: venv\Scripts\activate)
