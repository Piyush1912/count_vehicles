# Vehicle Counting Using Background Subtraction and Kalman Filtering

This project implements a **vehicle counting system from video footage** using classical computer vision techniques. It relies on background subtraction for motion detection, contour-based object localization, Kalman Filters for multi-object tracking, and a virtual counting line derived automatically from scene motion.

The solution is designed to work on a single static camera video (e.g., traffic surveillance footage) and outputs the total number of vehicles crossing a learned direction line.

---

## 📦 Dependencies

Make sure you have the following installed:

* Python **3.7+**
* OpenCV (`cv2`)
* NumPy

You can install the required packages using:

```bash
pip install opencv-python numpy
```

---

## ▶️ Setup & Execution
1. **Clone or copy the project** into your local machine.

**Set up a virtual environment and install dependencies.**
Open your terminal or command prompt inside the project directory and run the following commands:

* **Create the virtual environment:**
    ```bash
    python -m venv venv
    ```

* **Activate the virtual environment:**
    * *Windows:*
        ```bash
        venv\Scripts\activate
        ```
    * *Mac/Linux:*
        ```bash
        source venv/bin/activate
        ```

* **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```


2. Place the video file you want to analyze somewhere on your system.
3. Create a new file named test.py, from main import Solution class.
4. Create a object named solver.
5. Use the forward method of solver by specifying the path to file


```python
path = "/absolute/path/to/your/video.mp4"
```

6. Run the script:

```bash
python your_script_name.py
```

7. After processing the video, the final vehicle count will be printed in the console:

```text
 <number>
```
For example the test.py will have the following structure:
from main import Solution
solver=Solution()
print(solver.forward("/absolute/path/to/your/video.mp4"))

---

## 🧠 Processing Pipeline (How It Works)

The system works in **two major phases**: **calibration** and **counting**.

---

### 1️⃣ Calibration Phase (First 25% of the Video)

The first quarter of the video is used to understand the scene automatically.

**Steps involved:**

* **Background Subtraction**
  A MOG2 background subtractor detects moving regions (vehicles).

* **Noise Removal**
  Gaussian blur, dilation, and morphological closing are applied to clean the foreground mask.

* **Contour Detection**
  Large contours are extracted, filtered by area, and converted into centroids.

* **Motion Direction Estimation**
  Centroids from consecutive frames are matched based on proximity.
  The displacement vectors (`dx`, `dy`) are collected and averaged to estimate the **dominant traffic flow direction**.

* **Dynamic Thresholding**
  The median contour area is used to determine a minimum contour size for vehicle detection later.

* **Virtual Counting Line Initialization**
  A line perpendicular to the average motion direction is placed at the mean centroid location.
  This line acts as the vehicle counting boundary.

---

### 2️⃣ Vehicle Detection & Tracking Phase

The full video is processed again for accurate tracking and counting.

**Steps involved:**

#### 🔍 Vehicle Detection

* Foreground extraction using background subtraction.
* Morphological operations to merge fragmented blobs.
* Contours smaller than the calibrated threshold are ignored.
* Each valid contour produces a detection centroid.

#### 📍 Multi-Object Tracking (Kalman Filter)

* Each detected vehicle is tracked using a **Kalman Filter** with state:

  `(x, y, vx, vy)`

* The tracker predicts the next position even if detections are temporarily missing.

* Detections are associated with trackers using nearest-neighbor distance matching.

#### ➕ Tracker Management

* New trackers are created for unmatched detections.
* Trackers are removed if they remain unmatched for several frames.

---

### 3️⃣ Vehicle Counting Logic

* Each tracker stores its **previous and current positions**.
* A projection score is computed based on the learned traffic direction.
* If the sign of this score changes, the object has crossed the counting line.
* To avoid false counts:

  * Only trackers older than a few frames are counted.
  * Each tracker is counted only once.

---

## ✅ Output

* The final output is a **single integer** representing the total number of vehicles crossing the virtual line.
* The method is fully automatic and does not require manual line drawing.

---

## ⚠️ Notes & Limitations

* Assumes a **static camera**.
* Performance may degrade under heavy occlusion or extremely dense traffic.
* Sudden lighting changes may affect background subtraction quality.
* because of the limitation of not using deep learning, it is very difficult to distinguish humans from vehicles, so sometimes they algorithm might count humans also
* execution time will depend on the length of video and the frame rate of video
---

## 📌 Summary

This project demonstrates how classical computer vision techniques—when combined carefully—can solve real-world problems like vehicle counting **without deep learning**. The approach is efficient, explainable, and suitable for constrained environments.

---

Feel free to modify parameters such as contour area thresholds, Kalman noise covariance, or tracker lifespan to better suit your dataset.