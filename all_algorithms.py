import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import tkinter as tk
from tkinter import filedialog
import sys

# ====================== Load & Basic ======================
def load_image(uploaded_file):
    image = Image.open(uploaded_file)
    return np.array(image)

def convert2Grayscal(uploaded_file):
    image = Image.open(uploaded_file).convert('L')
    return np.array(image)

def calculate_threshold(img):
    return np.mean(img)

# ====================== Histogram ======================
def calculate_hist(image):
    rows, cols = image.shape
    hist = np.zeros(256, dtype=int)
    for i in range(rows):
        for j in range(cols):
            hist[image[i][j]] += 1
    return hist 

def calculate_cumulative_histogram(hist):
    sum_of_hist = np.zeros_like(hist, dtype=int)
    sum_val = 0
    for i in range(len(hist)):
        sum_val += hist[i]
        sum_of_hist[i] = sum_val
    return sum_of_hist

def histogram_equalization(image, sum_of_hist, num_gray_levels=256):
    rows, cols = image.shape
    area = rows * cols
    out_image = np.zeros_like(image, dtype=int)
    for i in range(rows):
        for j in range(cols):
            k = image[i][j]
            out_image[i][j] = (num_gray_levels - 1) * sum_of_hist[k] // area
    return out_image

# ====================== Edge Detection ======================
def detect_edges(img, method='sobel', threshold=None):
    if threshold is None:
        threshold = calculate_threshold(img)

    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

    if method == 'sobel':
        gx = cv2.filter2D(img, cv2.CV_64F, sobel_x)
        gy = cv2.filter2D(img, cv2.CV_64F, sobel_y)
    elif method == 'prewitt':
        prewitt_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
        prewitt_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
        gx = cv2.filter2D(img, cv2.CV_64F, prewitt_x)
        gy = cv2.filter2D(img, cv2.CV_64F, prewitt_y)
    elif method == 'kirsch':
        kirsch_masks = [np.array(m) for m in [
            [[-3,-3,5],[-3,0,5],[-3,-3,5]],
            [[-3,5,5],[-3,0,5],[-3,-3,-3]],
            [[5,5,5],[-3,0,-3],[-3,-3,-3]],
            [[5,5,-3],[5,0,-3],[-3,-3,-3]],
            [[5,-3,-3],[5,0,-3],[5,-3,-3]],
            [[-3,-3,-3],[5,0,-3],[5,5,-3]],
            [[-3,-3,-3],[-3,0,-3],[5,5,5]],
            [[-3,-3,-3],[-3,0,5],[-3,5,5]]
        ]]
        kirsch_results = [cv2.filter2D(img, cv2.CV_64F, mask) for mask in kirsch_masks]
        gx = np.max(kirsch_results, axis=0)
        gy = gx

    magnitude = np.sqrt(gx**2 + gy**2)
    magnitude = (magnitude / np.max(magnitude) * 255).astype(np.uint8)
    edges = np.where(magnitude > threshold, 255, 0).astype(np.uint8)
    return edges

def Homogeneity(img):
    height, width = img.shape
    homogenity_image = np.zeros_like(img)
    threshold = calculate_threshold(img)
    for i in range(1, height - 1):
        for j in range(1, width - 1):
            center = img[i, j]
            diffs = [abs(center - img[i+di, j+dj]) for di in [-1,0,1] for dj in [-1,0,1] if not (di==0 and dj==0)]
            val = max(diffs)
            homogenity_image[i, j] = val if val >= threshold else 0
    return homogenity_image

def Difference(img):
    height, width = img.shape
    diffrence_image = np.zeros_like(img)
    threshold = calculate_threshold(img)
    for i in range(1, height - 1):
        for j in range(1, width - 1):
            d1 = abs(img[i-1,j-1] - img[i+1,j+1])
            d2 = abs(img[i-1,j+1] - img[i+1,j-1])
            d3 = abs(img[i,j-1] - img[i,j+1])
            d4 = abs(img[i-1,j] - img[i+1,j])
            max_diff = max(d1, d2, d3, d4)
            diffrence_image[i, j] = max_diff if max_diff >= threshold else 0
    return diffrence_image

# Masks
mask_7x7 = np.array([[0,0,-1,-1,-1,0,0],[0,-2,-3,-3,-3,-2,0],[-1,-3,5,5,5,-3,-1],[-1,-3,5,16,5,-3,-1],[-1,-3,5,5,5,-3,-1],[0,-2,-3,-3,-3,-2,0],[0,0,-1,-1,-1,0,0]], dtype=np.float32)
mask_9x9 = np.array([[0,0,0,-1,-1,-1,0,0,0],[0,-2,-3,-3,-3,-3,-3,-2,0],[0,-3,-2,-1,-1,-1,-2,-3,0],[-1,-3,-1,9,9,9,-1,-3,-1],[-1,-3,-1,9,19,9,-1,-3,-1],[-1,-3,-1,9,9,9,-1,-3,-1],[0,-3,-2,-1,-1,-1,-2,-3,0],[0,-2,-3,-3,-3,-3,-3,-2,0],[0,0,0,-1,-1,-1,0,0,0]], dtype=np.float32)

def Gaussians(img, mask1=mask_7x7, mask2=mask_9x9):
    blurred1 = cv2.filter2D(img, -1, mask1)
    blurred2 = cv2.filter2D(img, -1, mask2)
    return blurred1 - blurred2

def Contrast(img):
    edge_mask = np.array([[-1,0,-1],[0,4,0],[-1,0,-1]])
    smooth_mask = np.ones((3,3))/9
    edge = cv2.filter2D(img, -1, edge_mask)
    avg = cv2.filter2D(img, -1, smooth_mask).astype(float) + 1e-10
    return edge / avg

def Range(img):
    h, w = img.shape
    out = np.zeros_like(img)
    for i in range(1, h-1):
        for j in range(1, w-1):
            nb = img[i-1:i+2, j-1:j+2]
            out[i,j] = nb.max() - nb.min()
    return out

def Variance(img):
    h, w = img.shape
    out = np.zeros_like(img)
    for i in range(1, h-1):
        for j in range(1, w-1):
            nb = img[i-1:i+2, j-1:j+2]
            m = np.mean(nb)
            out[i,j] = np.sum((nb - m)**2) / 9
    return out

# ====================== Filters ======================
low_pass_kernels = np.array([[0,1,0],[1,2,1],[0,1,0]]) / 6
high_pass_kernels = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])

def median_filter(img, kernel_size=3):
    pad = kernel_size // 2
    padded = np.pad(img, pad, mode='edge')
    result = np.zeros_like(img)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            roi = padded[i:i+kernel_size, j:j+kernel_size].flatten()
            result[i,j] = np.median(roi)
    return result

def conv(img, mask):
    return cv2.filter2D(img, -1, mask)

# ====================== Operations ======================
def Add(image1, image2):
    return np.clip(image1.astype(int) + image2.astype(int), 0, 255).astype(np.uint8)

def Subtract(image1, image2):
    return np.clip(image1.astype(int) - image2.astype(int), 0, 255).astype(np.uint8)

def Invert(image1):
    return 255 - image1

# ====================== Segmentation ======================
def manual_segmentation(img, low_threshold, high_threshold, value=255):
    seg = np.zeros_like(img)
    seg[(img >= low_threshold) & (img <= high_threshold)] = value
    return seg

def find_histogram_peaks(hist):
    peaks, _ = find_peaks(hist, height=0)
    sorted_peaks = sorted(peaks, key=lambda x: hist[x], reverse=True)
    return sorted_peaks[:2]

def histogram_peak_threshold_segmentation(img):
    hist = calculate_hist(img)
    peaks = find_histogram_peaks(hist)
    low = (peaks[0] + peaks[1]) // 2
    high = peaks[1]
    return manual_segmentation(img, low, high)

# ====================== Halftone ======================
def halftone(img, threshold=128):
    return np.where(img > threshold, 255, 0).astype(np.uint8)

def halftone_error_diffusion(img, threshold=128):
    img_f = np.array(img, dtype=np.float32)
    out = img_f.copy()
    kernel = [(1,0,7/16), (-1,1,3/16), (0,1,5/16), (1,1,1/16)]
    for y in range(img_f.shape[0]-1):
        for x in range(1, img_f.shape[1]-1):
            old = out[y, x]
            new = 255 if old > threshold else 0
            out[y, x] = new
            error = old - new
            for dx, dy, frac in kernel:
                nx, ny = x + dx, y + dy
                if 0 <= nx < img_f.shape[1] and 0 <= ny < img_f.shape[0]:
                    out[ny, nx] += error * frac
    return np.clip(out, 0, 255).astype(np.uint8)

# ====================== MAIN ======================
if __name__ == "__main__":
    print("🚀 Image Processing Program Started\n")

    # File selection window
    root = tk.Tk()
    root.withdraw()  # Hide the main window
    file_path = filedialog.askopenfilename(
        title="Select an Image",
        filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.tiff *.gif")]
    )

    if not file_path:
        print("❌ No image was selected!")
        sys.exit()

    print(f"✅ Image selected: {file_path}")

    # Load the image
    img = convert2Grayscal(file_path)
    print(f"   Dimensions: {img.shape} | Type: {img.dtype}")

    # Apply algorithms
    hist = calculate_hist(img)
    cum_hist = calculate_cumulative_histogram(hist)
    equalized = histogram_equalization(img, cum_hist).astype(np.uint8)

    edges = detect_edges(img, method='sobel')
    halftoned = halftone(img)

    # Save results
    Image.fromarray(equalized).save("output_equalized.png")
    Image.fromarray(edges).save("output_edges.png")
    Image.fromarray(halftoned).save("output_halftoned.png")

    print("\n🎉 Results saved successfully:")
    print("   • output_equalized.png")
    print("   • output_edges.png")
    print("   • output_halftoned.png")

    # Show results in matplotlib
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    axs[0,0].imshow(img, cmap='gray')
    axs[0,0].set_title('Original Grayscale')
    axs[0,1].imshow(equalized, cmap='gray')
    axs[0,1].set_title('Histogram Equalization')
    axs[1,0].imshow(edges, cmap='gray')
    axs[1,0].set_title('Edge Detection (Sobel)')
    axs[1,1].imshow(halftoned, cmap='gray')
    axs[1,1].set_title('Halftone')

    for ax in axs.flat:
        ax.axis('off')

    plt.tight_layout()
    plt.show()

    print("\n✅ Operation completed successfully!")
    print("   The program will close when you close the plot window.")