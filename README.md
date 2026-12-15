# ThaiALPR

![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.14.0-5C3EE8?logo=opencv&logoColor=white)
![Tesseract](https://img.shields.io/badge/Tesseract%20OCR-5.3.0-4285F4)
![CMake](https://img.shields.io/badge/CMake-3.16%2B-064F8C?logo=cmake&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0078D6?logo=windows&logoColor=white)

ระบบ **ตรวจจับ ติดตาม และอ่านป้ายทะเบียนรถไทยอัตโนมัติ (Thai Automatic License Plate Recognition)** แบบเรียลไทม์ เขียนด้วย **C++17 / OpenCV 4.14 / Tesseract OCR 5.3 / CMake** พร้อมส่งออกรายงาน **CSV (UTF-8 BOM)** และ **HTML Report** ที่แสดงภาษาไทยและภาพป้ายทะเบียนได้ครบถ้วน

---

## ตัวอย่างผลลัพธ์จริง

### การตรวจจับและติดตามป้ายทะเบียนจากวิดีโอ (`lpr1.mp4`)
![Video Plate Tracking](docs/screenshots/video_tracking.jpg)

### ตัวอย่างภาพป้ายที่ระบบครอปเก็บไว้อัตโนมัติ (ภาพที่คมชัดที่สุดของแต่ละ Track)

| ป้ายจริง `6กธ 5021` — OCR: `"6 ก ธิ 5021"` (`92.0%`) | ป้ายจริง `ขค 1797` — OCR: `"ข ค 1797"` (`92.0%`) |
| :---: | :---: |
| ![Plate 6กธ 5021](docs/screenshots/plate_6gth5021.jpg) | ![Plate ขค 1797](docs/screenshots/plate_khokh1797.jpg) |

---

## ภาพรวมการทำงาน (Pipeline)

```mermaid
flowchart LR
    A["Image / Video / Webcam"] --> B["Downscale + Grayscale + EqualizeHist"]
    B --> C["Haar Cascade 20x10 + Aspect Filter + NMS"]
    C --> D["Multi-Object Tracker (ID + Velocity + HSV Hist)"]
    D --> E["Sharpest Plate Crop (Laplacian Variance)"]
    E --> F["Preprocess (Upscale + CLAHE + Otsu + Border)"]
    F --> G["Tesseract 5.3 (tha+eng) + Grayscale Fallback"]
    G --> H["Thai UTF-8 Filter + Multi-Frame Weighted Voting"]
    H --> I["UTF-8 CSV & HTML Report"]
```

---

## โครงสร้างโปรเจค

```text
ThaiALPR/
├── CMakeLists.txt
├── docs/
│   └── screenshots/
│       ├── video_tracking.jpg
│       ├── plate_6gth5021.jpg
│       └── plate_khokh1797.jpg
├── include/
│   ├── plate_detector.hpp   # Haar Cascade detection, aspect-ratio filter, IoU NMS, safe crop
│   ├── plate_tracker.hpp    # Persistent ID, velocity prediction, sharpness selector, OCR voting
│   ├── plate_ocr.hpp        # Plate preprocessing, Tesseract 5.3 wrapper, Thai UTF-8 cleanup
│   └── reporter.hpp         # UTF-8 BOM CSV & standalone HTML dashboard report
├── models/
│   └── plate_cascade.xml    # Haar Cascade 20x10 (13 stages)
└── src/
    ├── main.cpp             # CLI: --image, --batch, --video
    ├── plate_detector.cpp
    ├── plate_tracker.cpp
    ├── plate_ocr.cpp
    └── reporter.cpp
```

---

## จุดเด่นทางวิศวกรรม

- **Haar Cascade + Aspect-Ratio Filter + IoU NMS:** กรองกรอบป้ายด้วยสัดส่วนความกว้าง/สูง (`1.3–3.8`) และลดกรอบซ้อนทับอัตโนมัติ
- **Persistent Multi-Object Tracking:** รวมการทำนายตำแหน่งด้วยความเร็ว (velocity prediction) เข้ากับความคล้ายสี HSV Histogram และคัดทิ้งวัตถุรบกวนที่โผล่เฟรมเดียวด้วย `--min-hits`
- **Sharpest Crop Selection:** วัดความคมชัดด้วย Laplacian variance เพื่อเลือกเฟรมที่ป้ายชัดที่สุดของรถแต่ละคันเก็บเป็นภาพตัวอย่าง
- **Tesseract 5.3 + Smart Fallback:** ขยายภาพเป็นความกว้าง `320px` (`INTER_CUBIC`), ปรับคอนทราสต์ด้วย `CLAHE`, ทำ Otsu threshold และเติมขอบขาว `12px` พร้อม fallback แบบ grayscale เมื่อค่า confidence ต่ำกว่า `45%`
- **Strict Thai + ASCII UTF-8 Filtering:** คัดเก็บเฉพาะอักษรไทย (`U+0E00–U+0E7F`), `A–Z`, `0–9` ลดอักขระขยะ (`—`, `«`, `”`) จาก OCR
- **Multi-Frame Weighted Voting:** รวมผล OCR หลายเฟรมโดยถ่วงน้ำหนักด้วยค่า confidence เพื่อให้อ่านป้ายรถที่เคลื่อนที่ได้แม่นยำขึ้น
- **Unicode-Safe I/O & Thai Reports:** รองรับชื่อไฟล์ภาษาไทยบน Windows (`std::ifstream` + `cv::imdecode`), แสดงข้อความไทย UTF-8 บน Console, เขียน CSV แบบมี BOM เพื่อให้ Excel เปิดภาษาไทยไม่เพี้ยน และสร้าง HTML Report พร้อมภาพป้าย

---

## ความต้องการของระบบ (Prerequisites)

- **Windows x64**
- **Visual Studio 2022 Community** (workload *Desktop development with C++*)
- **OpenCV 4.x** (ทดสอบด้วย `4.14.0`, `x64/vc16`) พร้อม `OpenCV_DIR=C:\opencv\build` และ `bin` ใน `PATH`
- **Tesseract OCR 5.3 + Leptonica 1.83.1 SDK** (`include/`, `lib/`, `bin/`) — กำหนดผ่าน `-DTESSERACT_ROOT=<path>`
- **ไฟล์โมเดลภาษา Tesseract:** `tha.traineddata` และ `eng.traineddata` (กำหนดผ่าน `--tessdata <dir>`)
- **CMake 3.16+** (ทดสอบด้วย `4.4.4`)

---

## วิธี Build

```powershell
git clone https://github.com/kittipongz2005/ThaiALPR.git
cd ThaiALPR
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DTESSERACT_ROOT="C:\path\to\tesseract\x64-windows"
cmake --build build --config Release
```

ตรวจสอบเวอร์ชันหลัง build (ต้องมี DLL ของ OpenCV และ Tesseract อยู่ใน `PATH`):

```powershell
.\build\Release\thai_alpr.exe --version
```

---

## วิธีใช้งาน (CLI Modes)

### 1. ตรวจจับและอ่านป้ายจากวิดีโอหรือเว็บแคม (`--video`)
```powershell
# จากไฟล์วิดีโอ (แสดงหน้าต่างสด กด ESC เพื่อออก)
.\build\Release\thai_alpr.exe --video `
  --input "path\to\traffic.mp4" `
  --tessdata "path\to\tessdata" `
  --out-dir reports\video

# จากกล้องเว็บแคม (index 0)
.\build\Release\thai_alpr.exe --video --input 0 --tessdata "path\to\tessdata"

# แบบไม่เปิด GUI (จำกัดจำนวนเฟรม และเซฟภาพตัวอย่าง)
.\build\Release\thai_alpr.exe --video `
  --input "path\to\traffic.mp4" `
  --tessdata "path\to\tessdata" `
  --max-frames 300 --frame-step 2 `
  --save-vis reports\video\preview.jpg --no-gui
```

### 2. ตรวจจับและอ่านป้ายจากภาพนิ่ง (`--image`)
```powershell
.\build\Release\thai_alpr.exe --image `
  --input "path\to\car.jpg" `
  --tessdata "path\to\tessdata" `
  --out-dir reports\image --save-vis reports\image\result.jpg
```

### 3. ประมวลผลทั้งโฟลเดอร์ (`--batch`)
```powershell
.\build\Release\thai_alpr.exe --batch `
  --input "path\to\lprtest" `
  --tessdata "path\to\tessdata" `
  --out-dir reports\batch
```

### ตัวเลือกที่สำคัญ

| Flag | ค่าเริ่มต้น | คำอธิบาย |
|---|---|---|
| `--cascade <xml>` | `models/plate_cascade.xml` | ไฟล์โมเดล Haar Cascade |
| `--tessdata <dir>` | `../tessdata/tessdata` | โฟลเดอร์เก็บ `tha.traineddata` / `eng.traineddata` |
| `--lang <codes>` | `tha+eng` | ภาษาที่ใช้ใน Tesseract OCR |
| `--psm <N>` | `6` | Page Segmentation Mode (`6` รองรับป้ายไทย 2 บรรทัด) |
| `--neighbors <N>` | `6` | ค่า `minNeighbors` ของ Haar Cascade |
| `--scale <F>` | `1.1` | ค่า `scaleFactor` ของ Haar Cascade |
| `--min-w/h`, `--max-w/h` | `40x20`–`400x200` | ช่วงขนาดกรอบป้ายที่ยอมรับ |
| `--resize-w <N>` | `1280` | ย่อความกว้างเฟรม (`0` = ไม่ย่อ) |
| `--frame-step <N>` | `1` | ประมวลผลทุก N เฟรม (โหมด `--video`) |
| `--ocr-every <N>` | `5` | เรียก OCR ทุก N hits ต่อ track |
| `--min-hits <N>` | `3` | จำนวนเฟรมขั้นต่ำเพื่อยืนยัน track |
| `--no-ocr` / `--no-gui` | ปิด | ปิด OCR หรือปิดหน้าต่างแสดงผล |

ผลลัพธ์แต่ละรอบจะถูกสร้างใน `--out-dir`:
- `plates/` — ภาพป้ายที่ครอปไว้ (ในโหมดวิดีโอคือเฟรมที่คมชัดที่สุดต่อ `ID`)
- `report.csv` — ตารางผลลัพธ์แบบ UTF-8 BOM (เปิดภาษาไทยใน Excel ได้ทันที)
- `report.html` — รายงานสรุปพร้อมภาพป้าย ข้อความไทย และแถบ Confidence

---

## ผลการทดสอบจริง

ทดสอบด้วยวิดีโอจราจรจริง 300 เฟรมที่ประมวลผล (`--frame-step 2`, `--neighbors 6`, `--min-hits 3`):

| ไฟล์ทดสอบ | ความเร็วเฉลี่ย | Confirmed Tracks | ตัวอย่างผล OCR ที่อ่านได้ |
|---|---:|---:|---|
| `lpr1.mp4` (`cropPaddingPx=4`) | `48.9 FPS` | `3` | `"ง ต 5158"` (77%), **`"ขอ 6621"`** (54%), `"ห ม 9065"` (66%) |
| `lpr3.avi` (`cropPaddingPx=10`) | `32.3 FPS` | `6` | **`"6 ก ธิ 5021"`** (92%), **`"ข ค 1797"`** (92%) |
| `lpr2.avi` (`cropPaddingPx=4`) | `33.9 FPS` | `3` | ตรวจจับรถได้ต่อเนื่อง 19–20 hits *(มุมเอียง/ไกลทำให้ OCR อ่านได้บางส่วน)* |
| `lprtest/` (39 ภาพนิ่ง) | — | — | ลดกล่องซ้ำ/false-positive จาก `82` เหลือ `44` กล่อง (`20/39` ภาพมีกรอบป้าย) |

---

## ข้อจำกัดและแนวทางต่อยอด

- **Haar Cascade** ไวต่อมุมเอียงและการย้อนแสง — สามารถอัปเกรดตัวตรวจจับเป็น **YOLO (ONNX + OpenCV DNN)** และใช้ Tesseract หรือโมเดล OCR เฉพาะป้ายทะเบียนไทยเพื่ออ่านตัวอักษร/จังหวัดให้แม่นขึ้น
- **Trade-off ของ `cropPaddingPx`:** ป้ายขนาดใหญ่/ใกล้ได้ผลดีที่ `10px` (ลดการตัดตัวอักษรริมขวา) ส่วนป้ายขนาดเล็ก/ไกลอาจดึงขอบกันชนสีดำเข้ามา — สามารถพัฒนาแยก padding ระหว่างภาพที่เซฟโชว์กับภาพที่ส่งเข้า OCR หรือเปิดเป็น flag `--pad`
- Repository นี้ไม่รวมไฟล์วิดีโอขนาดใหญ่, ชุดรูปทดสอบ, Tesseract SDK และไฟล์ `.traineddata`
