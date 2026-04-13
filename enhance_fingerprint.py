"""
Fingerprint Enhancement System
================================
Simple Python program to enhance old/degraded fingerprint images.

Usage:
    python enhance_fingerprint.py <input_image>
    python enhance_fingerprint.py <input_image> <output_image>

Example:
    python enhance_fingerprint.py old_fingerprint.jpg
    python enhance_fingerprint.py old_fingerprint.jpg enhanced.png
"""

import sys
import os
import cv2
import numpy as np


def enhance_fingerprint(input_path, output_path=None):
    """
    Enhance a fingerprint image using multiple image processing steps.

    Steps:
      1. Load image and convert to grayscale
      2. Denoise using median blur
      3. CLAHE  – adaptive contrast enhancement
      4. Gabor filter bank – ridge / orientation enhancement
      5. Unsharp masking  – sharpening
      6. Adaptive binarization (optional overlay)
      7. Save result
    """

    # ── 1. Load ──────────────────────────────────────────────────────────────
    if not os.path.exists(input_path):
        print(f"[ERROR] File not found: {input_path}")
        sys.exit(1)

    img = cv2.imread(input_path)
    if img is None:
        print(f"[ERROR] Could not read image: {input_path}")
        sys.exit(1)

    print(f"[INFO] Loaded image: {input_path}  ({img.shape[1]}x{img.shape[0]} px)")

    # ── 2. Grayscale ─────────────────────────────────────────────────────────
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ── 3. Denoise (Median blur removes salt-and-pepper noise) ───────────────
    denoised = cv2.medianBlur(gray, 3)
    print("[INFO] Step 1/5 – Denoising complete")

    # ── 4. CLAHE (Contrast Limited Adaptive Histogram Equalization) ──────────
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(denoised)
    print("[INFO] Step 2/5 – CLAHE complete")

    # ── 5. Gabor Filter Bank (multi-orientation ridge enhancement) ───────────
    gabor_responses = []
    for theta in np.arange(0, np.pi, np.pi / 8):          # 8 orientations
        kernel = cv2.getGaborKernel(
            ksize=(15, 15),
            sigma=4.0,
            theta=theta,
            lambd=10.0,        # wavelength of ridges
            gamma=0.5,
            psi=0,
            ktype=cv2.CV_32F,
        )
        response = cv2.filter2D(clahe_img, cv2.CV_32F, kernel)
        gabor_responses.append(np.abs(response))

    # Combine: take the maximum response across all orientations
    gabor_combined = np.max(gabor_responses, axis=0)
    gabor_norm = cv2.normalize(gabor_combined, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    print("[INFO] Step 3/5 – Gabor filter bank complete")

    # ── 6. Blend Gabor result with CLAHE image ───────────────────────────────
    blended = cv2.addWeighted(clahe_img, 0.5, gabor_norm, 0.5, 0)

    # ── 7. Unsharp Masking (sharpening) ─────────────────────────────────────
    gaussian = cv2.GaussianBlur(blended, (0, 0), sigmaX=2)
    sharpened = cv2.addWeighted(blended, 1.7, gaussian, -0.7, 0)
    print("[INFO] Step 4/5 – Sharpening complete")

    # ── 8. Final contrast boost ───────────────────────────────────────────────
    final_clahe = clahe.apply(sharpened)
    print("[INFO] Step 5/5 – Final contrast boost complete")

    # ── 9. Determine output path ─────────────────────────────────────────────
    if output_path is None:
        name, ext = os.path.splitext(input_path)
        output_path = f"{name}_enhanced.png"

    cv2.imwrite(output_path, final_clahe)
    print(f"\n[SUCCESS] Enhanced image saved to: {output_path}")

    # ── 10. Show side-by-side comparison ─────────────────────────────────────
    show_comparison(gray, final_clahe, input_path, output_path)

    return output_path


def show_comparison(original, enhanced, input_path, output_path):
    """Display original vs enhanced side by side."""
    # Resize both to same height for display
    h = 500
    scale = h / original.shape[0]
    w = int(original.shape[1] * scale)

    orig_resized = cv2.resize(original, (w, h))
    enh_resized  = cv2.resize(enhanced,  (w, h))

    # Add labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    label_bar = 30
    orig_labeled = cv2.copyMakeBorder(orig_resized, label_bar, 0, 0, 0, cv2.BORDER_CONSTANT, value=30)
    enh_labeled  = cv2.copyMakeBorder(enh_resized,  label_bar, 0, 0, 0, cv2.BORDER_CONSTANT, value=30)

    cv2.putText(orig_labeled, "ORIGINAL",  (10, 22), font, 0.65, 200, 2)
    cv2.putText(enh_labeled,  "ENHANCED",  (10, 22), font, 0.65, 200, 2)

    # Divider line between panels
    divider = np.full((h + label_bar, 3), 80, dtype=np.uint8)
    combined = np.hstack([orig_labeled, divider, enh_labeled])

    print("\n[INFO] Showing comparison window – press any key to close.")
    cv2.imshow("Fingerprint Enhancement – Original vs Enhanced", combined)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    print("=" * 55)
    print("  Fingerprint Enhancement System")
    print("=" * 55)
    print("\nSupported formats: JPG, PNG, BMP, TIFF, WebP")
    print()

    # Prompt for input path
    input_path = input("Enter input image path: ").strip().strip('"').strip("'")
    if not input_path:
        print("[ERROR] No input path provided. Exiting.")
        sys.exit(1)

    # Prompt for output path (optional)
    output_path = input("Enter output image path (press Enter to auto-name): ").strip().strip('"').strip("'")
    if not output_path:
        output_path = None

    print()
    enhance_fingerprint(input_path, output_path)


if __name__ == "__main__":
    main()
