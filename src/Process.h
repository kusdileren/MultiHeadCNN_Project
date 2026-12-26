#pragma once
#include <vector>
#include <algorithm>
#include <cmath>

#using <System.Drawing.dll>
using namespace System::Drawing;

// Core utility functions for image preprocessing & MNIST alignment
namespace Utils {

    // Converts a Bitmap (drawn on canvas) to 28x28 float array with MNIST center-of-mass centering
    void ProcessCanvasTo28x28(Bitmap^ canvas, float* out28x28);

    // Creates a System::Drawing::Bitmap from a 28x28 or 14x14 grayscale byte array for PictureBox display
    Bitmap^ CreateBitmapFromGrayscale(const unsigned char* data, int width, int height, int scale = 1);

    // Backward compatibility helpers
    float* init_array_random(int len);
    int sgn(float net);
}
