#include "pch.h"
#include "Process.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace Utils {

    void ProcessCanvasTo28x28(Bitmap^ canvas, float* out28x28) {
        const int w = canvas->Width, h = canvas->Height;
        const int targetSize = 24;        // EMNIST için 24; saf MNIST kullanıyorsan 20
        const bool centerByMass = false;  // EMNIST: false, saf MNIST: true

        std::vector<float> gray(w * h);
        int minX = w, maxX = -1, minY = h, maxY = -1;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                Color c = canvas->GetPixel(x, y);
                float v = (255.0f - (0.299f * c.R + 0.587f * c.G + 0.114f * c.B)) / 255.0f;
                gray[y * w + x] = v;
                if (v > 0.16f) {
                    if (x < minX) minX = x;
                    if (x > maxX) maxX = x;
                    if (y < minY) minY = y;
                    if (y > maxY) maxY = y;
                }
            }
        }

        for (int i = 0; i < 784; i++) out28x28[i] = 0.0f;
        if (maxX < 0) return;

        int boxW = maxX - minX + 1;           // margin yok
        int boxH = maxY - minY + 1;
        float scale = (float)targetSize / (float)std::max(boxW, boxH);
        int sw = std::clamp((int)std::round(boxW * scale), 1, targetSize);
        int sh = std::clamp((int)std::round(boxH * scale), 1, targetSize);

        // Alan ortalamasıyla küçültme
        std::vector<float> small(sw * sh, 0.0f);
        for (int sy = 0; sy < sh; sy++) {
            for (int sx = 0; sx < sw; sx++) {
                int x0 = std::clamp(minX + (int)(sx / scale), minX, maxX);
                int x1 = minX + (int)std::ceil((sx + 1) / scale);
                int y0 = std::clamp(minY + (int)(sy / scale), minY, maxY);
                int y1 = minY + (int)std::ceil((sy + 1) / scale);
                x1 = std::min(std::max(x1, x0 + 1), maxX + 1);
                y1 = std::min(std::max(y1, y0 + 1), maxY + 1);
                float sum = 0.0f; int n = 0;
                for (int y = y0; y < y1; y++)
                    for (int x = x0; x < x1; x++) { sum += gray[y * w + x]; n++; }
                small[sy * sw + sx] = n ? std::clamp(sum / n, 0.0f, 1.0f) : 0.0f;
            }
        }

        int pasteX = (28 - sw) / 2;
        int pasteY = (28 - sh) / 2;
        if (centerByMass) {
            float m = 0, cx = 0, cy = 0;
            for (int y = 0; y < sh; y++)
                for (int x = 0; x < sw; x++) {
                    float v = small[y * sw + x];
                    m += v; cx += x * v; cy += y * v;
                }
            if (m > 0.001f) {
                pasteX = (int)std::round(13.5f - cx / m);
                pasteY = (int)std::round(13.5f - cy / m);
            }
        }

        for (int y = 0; y < sh; y++)
            for (int x = 0; x < sw; x++) {
                int dx = pasteX + x, dy = pasteY + y;
                if (dx >= 0 && dx < 28 && dy >= 0 && dy < 28)
                    out28x28[dy * 28 + dx] = small[y * sw + x];
            }
    }

    Bitmap^ CreateBitmapFromGrayscale(const unsigned char* data, int width, int height, int scale) {
        Bitmap^ bmp = gcnew Bitmap(width * scale, height * scale);
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                unsigned char val = data[y * width + x];
                Color c = Color::FromArgb(val, val, val);

                for (int sy = 0; sy < scale; sy++) {
                    for (int sx = 0; sx < scale; sx++) {
                        bmp->SetPixel(x * scale + sx, y * scale + sy, c);
                    }
                }
            }
        }
        return bmp;
    }

    float* init_array_random(int len) {
        float* arr = new float[len];
        for (int i = 0; i < len; i++) {
            arr[i] = ((float)rand() / (float)RAND_MAX) - 0.5f;
        }
        return arr;
    }

    int sgn(float net) {
        return (net > 0.0f) ? 1 : -1;
    }
}
