# ThaiALPR

Real-time **Thai Automatic License Plate Recognition (ALPR)** system built with **C++17 / OpenCV / Tesseract OCR / CMake**.

## Features (Planned)
- License plate detection using a trained Haar Cascade (`20x10` aspect ratio)
- Multi-object plate tracking with persistent IDs, velocity prediction, and trajectory history
- Plate image preprocessing (upscaling, grayscale, histogram equalization, adaptive threshold)
- Thai & English OCR powered by Tesseract 5.3 (`tha` / `eng`)
- Multi-frame voting to stabilize OCR readings per tracked vehicle
- CSV log & HTML summary report export (UTF-8 Thai text support)

## Tech Stack
- C++17 (Visual Studio 2022 / MSVC)
- OpenCV 4.14.0 (`core`, `imgproc`, `objdetect`, `videoio`, `highgui`, `imgcodecs`)
- Tesseract OCR 5.3 (`tha.traineddata`, `eng.traineddata`)
- CMake 3.16+
