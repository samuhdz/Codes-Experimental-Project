# -*- coding: utf-8 -*-
"""
Created on Tue Oct 21 08:51:15 2025

@author: jr.mejia1228
"""
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Load the image
image_path = 'grating_image.png'  # Replace with your image path
img = Image.open(image_path)

# Convert to grayscale if it's not already
img_gray = img.convert('L')

# Convert to numpy array
img_array = np.array(img_gray)

# Average over horizontal lines (average along vertical axis)
horizontal_profile = np.mean(img_array, axis=1)

# Pixel size in micrometers
pixel_size = 4.65  # μm

# Create position axis in micrometers
num_pixels = len(horizontal_profile)
position = np.arange(num_pixels) * pixel_size

# Center the position axis
position = position - position[len(position)//2]

# Find peak positions (local maxima) before plotting
from scipy.signal import find_peaks

# ADJUST THESE PARAMETERS TO CONTROL PEAK DETECTION:
# height: minimum height of peaks (fraction of maximum intensity, 0-1)
# distance: minimum distance between peaks in pixels
# prominence: how much a peak stands out from surrounding baseline
# width: minimum width of peaks in pixels

peak_height_threshold = 0.2  # Only detect peaks above 50% of max intensity
peak_min_distance = 50       # Minimum 50 pixels between peaks
peak_prominence = 3         # Peak must stand out by at least this much
peak_min_width = 5           # Minimum width of peak in pixels

peaks, properties = find_peaks(horizontal_profile, 
                               height=np.max(horizontal_profile) * peak_height_threshold,
                               distance=peak_min_distance,
                               prominence=peak_prominence,
                               width=peak_min_width)
peak_positions = position[peaks]
peak_intensities = horizontal_profile[peaks]

# Create the plot
plt.figure(figsize=(12, 6))

# Plot intensity vs position
plt.plot(position, horizontal_profile, linewidth=1.5, color='navy', label='Intensity Profile')

# Mark the peaks
plt.plot(peak_positions, peak_intensities, 'ro', markersize=8, label='Detected Peaks', zorder=5)

# Add vertical lines at peak positions
for i, (pos, intensity) in enumerate(zip(peak_positions, peak_intensities)):
    plt.axvline(x=pos, color='red', linestyle='--', alpha=0.5, linewidth=1)
    # Add text labels for peak positions
    plt.text(pos, intensity + np.max(horizontal_profile)*0.05, 
             f'{pos:.1f} μm', 
             ha='center', va='bottom', fontsize=9, color='red')

plt.xlabel('Position (μm)', fontsize=12)
plt.ylabel('Average Intensity (a.u.)', fontsize=12)
plt.title('Horizontal Intensity Profile of Diffraction Pattern', fontsize=14, fontweight='bold')
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save the plot
plt.savefig('diffraction_profile.png', dpi=300, bbox_inches='tight')
plt.show()

# Print some statistics
print(f"Image dimensions: {img_array.shape}")
print(f"Number of pixels: {num_pixels}")
print(f"Total width: {num_pixels * pixel_size:.2f} μm")
print(f"Peak intensity: {np.max(horizontal_profile):.2f}")
print(f"Minimum intensity: {np.min(horizontal_profile):.2f}")

print(f"\nNumber of peaks detected: {len(peaks)}")
print("Peak positions (μm):")
for i, pos in enumerate(peak_positions):
    print(f"  Peak {i+1}: {pos:.2f} μm")

# If there are multiple peaks, calculate spacing
if len(peaks) > 1:
    spacing = np.diff(peak_positions)
    print(f"\nPeak spacings (μm): {spacing}")
    print(f"Average peak spacing: {np.mean(spacing):.2f} μm")