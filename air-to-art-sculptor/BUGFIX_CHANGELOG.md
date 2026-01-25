# Air-to-Art Sculptor: Bug Fixes & Corrections

## January 2026 - Shape Detection Hardening

This document details the critical bug fixes applied to the shape detection pipeline.

---

## 🔴 Critical Issues Fixed

### 1. Line Detection Dominating All Shapes

**Problem:** Line detection ran FIRST and matched everything, causing:
- Square → "line"
- Circle → "line" 
- Triangle → "line"

**Root Cause:** Detection order in `shape_detector.py`:
```python
# OLD (BROKEN)
if not is_closed or closure_error > 0.5:
    line_candidate = self._fit_line(positions, planarity)  # ← Ran first!
    candidates.append(line_candidate)
# Then circle, then polygon...
```

**Fix Applied:**
```python
# NEW (FIXED) - Closed shapes FIRST, line LAST
if is_attempting_closed:
    # 1. Circle/ellipse
    # 2. Triangle  
    # 3. Square/rectangle

# Line ONLY if closed shapes failed AND not suppressed
if should_attempt_line and (not is_closed or closure_error > 0.5):
    line_candidate = self._fit_line(positions, planarity)
```

---

### 2. Closure Threshold Too Strict

**Problem:** IMU drift causes ~15-30% endpoint gap even for intended closed shapes. Old threshold (0.15 = 15%) rejected most valid shapes.

**Fix Applied:**
| Parameter | Old | New |
|-----------|-----|-----|
| `CLOSURE_THRESHOLD` (trajectory.py) | 0.15 | 0.35 |
| `CLOSURE_THRESHOLD_RELAXED` (shape_detector.py) | - | 0.40 |
| `MAX_CLOSURE_ERROR` (shape_detector.py) | 0.20 | 0.35 |

**Endpoint Snapping:** Added `_apply_endpoint_snap()` function that:
1. Detects if endpoints are within 40% of path length
2. Gradually adjusts last 5 points to close the gap
3. Recomputes closure error post-snap

---

### 3. Line Suppression Rule Added

**Problem:** A square drawn in the air has 4 direction changes but still got classified as "line" because line confidence was high.

**Fix Applied:** New suppression logic in `_detect_2d_shapes()`:
```python
# Line suppression: do NOT attempt line if:
# 1. Closure ratio is good (> 0.6 means it's clearly trying to close)
# 2. AND there are multiple direction changes (polygon-like)
LINE_SUPPRESSION_CLOSURE = 0.60
LINE_SUPPRESSION_DIR_CHANGES = 3

if raw_closure_ratio < LINE_SUPPRESSION_CLOSURE:
    if direction_changes >= LINE_SUPPRESSION_DIR_CHANGES:
        should_attempt_line = False  # This is a polygon attempt, not a line
```

---

### 4. Improved Corner Detection

**Problem:** Old corner detection used raw positions, causing noise to obscure real corners.

**Fix Applied:**
1. **Arc-length resampling:** `_resample_by_arc_length()` - uniform point spacing
2. **5-point stencil:** Smoother curvature estimation
3. **Peak detection:** Uses `scipy.signal.find_peaks()` with minimum distance
4. **Relaxed angle threshold:** 36° instead of 45° for more sensitive detection

---

### 5. Arbitration Line-Specific Threshold

**Problem:** Line at 0.65 confidence was treated same as square at 0.65 confidence.

**Fix Applied:**
```python
# arbitration.py
HIGH_CONFIDENCE_THRESHOLD = 0.65      # For all shapes
LINE_CONFIDENCE_THRESHOLD = 0.75      # Higher bar for line

# In arbitrate():
required_threshold = self.HIGH_CONFIDENCE_THRESHOLD
if shape_type == "line":
    required_threshold = self.LINE_CONFIDENCE_THRESHOLD
```

---

### 6. Frontend Arbitration Handling

**Problem:** Frontend rendered paths regardless of arbitration mode.

**Old Code (BROKEN):**
```javascript
function displayResult(result) {
    displayImage(result.generated_image);  // Always renders
    // No check for arbitration mode!
}
```

**Fix Applied:**
```javascript
function displayResult(result) {
    const mode = result.arbitration?.mode || 'abstract_art';
    const renderPath = result.arbitration?.render_path === true;
    
    switch (mode) {
        case 'no_motion':
            displayNoMotion(result);  // Shows nothing
            break;
        case 'shape_detected':
            displayShapeDetected(result, renderPath);
            break;
        case 'partial_shape':
            displayPartialShape(result, renderPath);
            break;
        case 'abstract_art':
        default:
            displayAbstractArt(result, renderPath);
            break;
    }
}
```

---

### 7. Phantom Path Rendering Removed

**Problem:** Backend always sent `reconstructed_path` data, even for NO_MOTION.

**Fix Applied in `app.py`:**
```python
reconstructed_path_data = {
    "is_planar": trajectory.is_planar,
    "path_2d": [],  # Empty by default
    "path_3d": [],
    "render_path": arbitration.render_path
}

# Only populate paths if we should actually render
if arbitration.render_path and arbitration.mode.value != 'no_motion':
    reconstructed_path_data["path_2d"] = trajectory.positions_2d.tolist()
    reconstructed_path_data["path_3d"] = trajectory.positions_3d.tolist()
```

---

## 📊 Threshold Reference Table

| File | Parameter | Value | Purpose |
|------|-----------|-------|---------|
| `trajectory.py` | `CLOSURE_THRESHOLD` | 0.35 | Path considered "closed" |
| `trajectory.py` | `PLANARITY_THRESHOLD` | 0.90 | Path considered "planar" |
| `shape_detector.py` | `MIN_CONFIDENCE_THRESHOLD` | 0.65 | Accept shape detection |
| `shape_detector.py` | `LINE_CONFIDENCE_THRESHOLD` | 0.75 | Higher bar for line |
| `shape_detector.py` | `CLOSURE_THRESHOLD_RELAXED` | 0.40 | Trigger endpoint snapping |
| `shape_detector.py` | `MAX_CLOSURE_ERROR` | 0.35 | Max gap for closed shape |
| `shape_detector.py` | `CORNER_ANGLE_THRESHOLD` | π/5 (36°) | Detect corners |
| `shape_detector.py` | `LINE_SUPPRESSION_CLOSURE` | 0.60 | Suppress line if closing |
| `shape_detector.py` | `LINE_SUPPRESSION_DIR_CHANGES` | 3 | Min direction changes |
| `arbitration.py` | `HIGH_CONFIDENCE_THRESHOLD` | 0.65 | Clear shape mode |
| `arbitration.py` | `PARTIAL_CONFIDENCE_THRESHOLD` | 0.40 | Partial match mode |
| `arbitration.py` | `NO_MOTION_THRESHOLD` | 0.15 | No motion mode |

---

## ✅ Expected Behavior After Fixes

| Test Case | Expected Mode | Expected Shape |
|-----------|---------------|----------------|
| Draw clear square | `shape_detected` | `square` |
| Draw clear circle | `shape_detected` | `circle` or `ellipse` |
| Draw clear triangle | `shape_detected` | `triangle` |
| Draw clean line | `shape_detected` | `line` (if conf ≥ 0.75) |
| Draw noisy square | `partial_shape` | Attempted: `square` |
| Draw abstract motion | `abstract_art` | None |
| No motion / minimal | `no_motion` | None, no path rendered |

---

## 🧪 Testing

Run demo endpoints to verify:
```bash
# Should detect square, NOT line
curl -X POST "http://localhost:5000/demo_motion?type=square"

# Should detect triangle  
curl -X POST "http://localhost:5000/demo_motion?type=triangle"

# Should be abstract or partial, NOT a shape
curl -X POST "http://localhost:5000/demo_motion?type=noisy_square"
```

Check the `arbitration.mode` field in response - it should match expected behavior.

---

*Last updated: January 25, 2026*
