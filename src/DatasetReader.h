#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <cmath>
#include <cstdlib>
#include <algorithm>

namespace Dataset {

    struct DatasetContainer {
        int numSamples = 0;
        int imageWidth = 28;
        int imageHeight = 28;
        int inputDim = 784; // 28 * 28
        std::vector<float> images; // flattened: numSamples * 784
        std::vector<int> labels;   // numSamples
    };

    // Helper: read 32-bit big-endian integer from stream
    inline uint32_t ReadBigEndianUInt32(std::ifstream& f) {
        uint32_t val = 0;
        unsigned char bytes[4];
        f.read(reinterpret_cast<char*>(bytes), 4);
        val = (static_cast<uint32_t>(bytes[0]) << 24) |
              (static_cast<uint32_t>(bytes[1]) << 16) |
              (static_cast<uint32_t>(bytes[2]) << 8)  |
              (static_cast<uint32_t>(bytes[3]));
        return val;
    }

    // Reads binary IDX format files for MNIST or EMNIST
    // samplesPerClass: Her siniftan tam olarak kac ornek alinacagi (-1 ise tumu).
    //                  Bir sinif dolunca o sinifin diger ornekleri atlanir.
    // isLetterLabels:  true -> EMNIST Letters (1..26 -> 0..25), false -> Rakam (0..9)
    // forceTranspose:  -1 otomatik ("emnist-" iceriyorsa transpose), 0 hayir, 1 evet
    inline bool LoadIDX(
        const std::string& imagesPath,
        const std::string& labelsPath,
        DatasetContainer& outData,
        int samplesPerClass = -1,
        bool isLetterLabels = false,
        int forceTranspose = -1)
    {
        std::ifstream imgFile(imagesPath, std::ios::binary);
        if (!imgFile.is_open()) return false;

        std::ifstream lblFile(labelsPath, std::ios::binary);
        if (!lblFile.is_open()) return false;

        uint32_t imgMagic = ReadBigEndianUInt32(imgFile);
        uint32_t numImgs = ReadBigEndianUInt32(imgFile);
        uint32_t rows = ReadBigEndianUInt32(imgFile);
        uint32_t cols = ReadBigEndianUInt32(imgFile);

        uint32_t lblMagic = ReadBigEndianUInt32(lblFile);
        uint32_t numLbls = ReadBigEndianUInt32(lblFile);

        if (imgMagic != 2051 || lblMagic != 2049) {
            return false;
        }

        uint32_t avail = std::min(numImgs, numLbls);
        uint32_t planeBytes = rows * cols;
        int numClasses = isLetterLabels ? 26 : 10;

        bool needsTranspose = false;
        if (forceTranspose == 1) {
            needsTranspose = true;
        } else if (forceTranspose == 0) {
            needsTranspose = false;
        } else {
            needsTranspose = (imagesPath.find("emnist-") != std::string::npos);
        }

        outData.numSamples = 0;
        outData.imageWidth = cols;
        outData.imageHeight = rows;
        outData.inputDim = planeBytes;
        outData.images.clear();
        outData.labels.clear();

        uint32_t expectedTotal = avail;
        if (samplesPerClass > 0) {
            uint32_t target = static_cast<uint32_t>(samplesPerClass) * static_cast<uint32_t>(numClasses);
            expectedTotal = std::min(avail, target);
        }
        outData.images.reserve(static_cast<size_t>(expectedTotal) * planeBytes);
        outData.labels.reserve(expectedTotal);

        std::vector<int> classCounts(numClasses, 0);
        int completedClasses = 0;
        std::vector<unsigned char> imgBuffer(planeBytes);

        for (uint32_t i = 0; i < avail; i++) {
            unsigned char lbl = 0;
            lblFile.read(reinterpret_cast<char*>(&lbl), 1);
            if (!lblFile) break;

            int finalLabel = (int)lbl;
            if (isLetterLabels) {
                // EMNIST letters: 1-indexed (1=A ... 26=Z) -> 0-indexed (0=A ... 25=Z)
                if (finalLabel >= 1 && finalLabel <= 26) {
                    finalLabel -= 1;
                } else {
                    imgFile.seekg(static_cast<std::streamoff>(planeBytes), std::ios::cur);
                    continue;
                }
            }

            if (finalLabel < 0 || finalLabel >= numClasses) {
                imgFile.seekg(static_cast<std::streamoff>(planeBytes), std::ios::cur);
                continue;
            }

            // Bu sinif dolduysa goruntuyu okumadan atla
            if (samplesPerClass > 0 && classCounts[finalLabel] >= samplesPerClass) {
                imgFile.seekg(static_cast<std::streamoff>(planeBytes), std::ios::cur);
                continue;
            }

            imgFile.read(reinterpret_cast<char*>(imgBuffer.data()), planeBytes);
            if (!imgFile) break;

            size_t baseOffset = outData.images.size();
            outData.images.resize(baseOffset + planeBytes);
            float* dest = &outData.images[baseOffset];

            if (needsTranspose) {
                for (uint32_t r = 0; r < rows; r++) {
                    for (uint32_t c = 0; c < cols; c++) {
                        dest[r * cols + c] = static_cast<float>(imgBuffer[c * rows + r]) / 255.0f;
                    }
                }
            } else {
                for (uint32_t p = 0; p < planeBytes; p++) {
                    dest[p] = static_cast<float>(imgBuffer[p]) / 255.0f;
                }
            }

            outData.labels.push_back(finalLabel);
            outData.numSamples++;
            classCounts[finalLabel]++;

            if (samplesPerClass > 0 && classCounts[finalLabel] == samplesPerClass) {
                completedClasses++;
                if (completedClasses == numClasses) {
                    break; // Tum siniflar istenen sayiya ulasti
                }
            }
        }

        return outData.numSamples > 0;
    }

    // Procedural Synthetic Pattern Generator for immediate demonstration & fallback testing
    // Draws clean 28x28 bitmaps of digits (0-9) and uppercase letters (A-Z) with random stroke thickness, jitter, and blur
    inline void GenerateSyntheticCharacter(float* dest, int label, bool isLetter) {
        std::fill(dest, dest + 784, 0.0f);

        // Vector primitive definitions for standard glyphs on 7x7 grid upscaled to 28x28
        // We render lines with an anti-aliased Gaussian pen of variable thickness
        auto drawLine = [&](float x1, float y1, float x2, float y2, float thickness) {
            float dx = x2 - x1;
            float dy = y2 - y1;
            float len = std::sqrt(dx * dx + dy * dy);
            if (len < 0.001f) len = 0.001f;
            int steps = (int)(len * 3.0f) + 1;
            for (int s = 0; s <= steps; s++) {
                float t = (float)s / (float)steps;
                float px = x1 + t * dx;
                float py = y1 + t * dy;

                int rad = (int)std::ceil(thickness * 1.5f);
                for (int iy = -rad; iy <= rad; iy++) {
                    for (int ix = -rad; ix <= rad; ix++) {
                        int cx = (int)std::round(px) + ix;
                        int cy = (int)std::round(py) + iy;
                        if (cx >= 0 && cx < 28 && cy >= 0 && cy < 28) {
                            float dist = std::sqrt((float)(ix * ix + iy * iy));
                            float intensity = std::exp(-(dist * dist) / (2.0f * thickness * thickness));
                            int idx = cy * 28 + cx;
                            dest[idx] = std::min(1.0f, dest[idx] + intensity);
                        }
                    }
                }
            }
        };

        // Random jitter to simulate human handwriting
        float jx = (((float)rand() / (float)RAND_MAX) - 0.5f) * 2.0f;
        float jy = (((float)rand() / (float)RAND_MAX) - 0.5f) * 2.0f;
        float th = 1.1f + (((float)rand() / (float)RAND_MAX) * 0.4f);

        if (!isLetter) {
            // Digits 0 - 9
            switch (label) {
                case 0:
                    drawLine(8 + jx, 6 + jy, 20 + jx, 6 + jy, th);
                    drawLine(20 + jx, 6 + jy, 20 + jx, 22 + jy, th);
                    drawLine(20 + jx, 22 + jy, 8 + jx, 22 + jy, th);
                    drawLine(8 + jx, 22 + jy, 8 + jx, 6 + jy, th);
                    break;
                case 1:
                    drawLine(11 + jx, 8 + jy, 14 + jx, 5 + jy, th);
                    drawLine(14 + jx, 5 + jy, 14 + jx, 23 + jy, th);
                    drawLine(9 + jx, 23 + jy, 19 + jx, 23 + jy, th);
                    break;
                case 2:
                    drawLine(8 + jx, 7 + jy, 19 + jx, 7 + jy, th);
                    drawLine(19 + jx, 7 + jy, 20 + jx, 13 + jy, th);
                    drawLine(20 + jx, 13 + jy, 8 + jx, 23 + jy, th);
                    drawLine(8 + jx, 23 + jy, 20 + jx, 23 + jy, th);
                    break;
                case 3:
                    drawLine(8 + jx, 6 + jy, 19 + jx, 6 + jy, th);
                    drawLine(19 + jx, 6 + jy, 14 + jx, 14 + jy, th);
                    drawLine(14 + jx, 14 + jy, 19 + jx, 15 + jy, th);
                    drawLine(19 + jx, 15 + jy, 19 + jx, 22 + jy, th);
                    drawLine(19 + jx, 22 + jy, 8 + jx, 22 + jy, th);
                    break;
                case 4:
                    drawLine(17 + jx, 5 + jy, 8 + jx, 16 + jy, th);
                    drawLine(8 + jx, 16 + jy, 21 + jx, 16 + jy, th);
                    drawLine(17 + jx, 5 + jy, 17 + jx, 23 + jy, th);
                    break;
                case 5:
                    drawLine(19 + jx, 6 + jy, 8 + jx, 6 + jy, th);
                    drawLine(8 + jx, 6 + jy, 8 + jx, 14 + jy, th);
                    drawLine(8 + jx, 14 + jy, 19 + jx, 14 + jy, th);
                    drawLine(19 + jx, 14 + jy, 19 + jx, 22 + jy, th);
                    drawLine(19 + jx, 22 + jy, 8 + jx, 22 + jy, th);
                    break;
                case 6:
                    drawLine(18 + jx, 7 + jy, 8 + jx, 16 + jy, th);
                    drawLine(8 + jx, 16 + jy, 8 + jx, 22 + jy, th);
                    drawLine(8 + jx, 22 + jy, 19 + jx, 22 + jy, th);
                    drawLine(19 + jx, 22 + jy, 19 + jx, 14 + jy, th);
                    drawLine(19 + jx, 14 + jy, 8 + jx, 14 + jy, th);
                    break;
                case 7:
                    drawLine(7 + jx, 6 + jy, 21 + jx, 6 + jy, th);
                    drawLine(21 + jx, 6 + jy, 11 + jx, 23 + jy, th);
                    break;
                case 8:
                    drawLine(9 + jx, 6 + jy, 19 + jx, 6 + jy, th);
                    drawLine(19 + jx, 6 + jy, 19 + jx, 14 + jy, th);
                    drawLine(19 + jx, 14 + jy, 9 + jx, 14 + jy, th);
                    drawLine(9 + jx, 14 + jy, 9 + jx, 6 + jy, th);
                    drawLine(8 + jx, 14 + jy, 20 + jx, 14 + jy, th);
                    drawLine(20 + jx, 14 + jy, 20 + jx, 23 + jy, th);
                    drawLine(20 + jx, 23 + jy, 8 + jx, 23 + jy, th);
                    drawLine(8 + jx, 23 + jy, 8 + jx, 14 + jy, th);
                    break;
                case 9:
                    drawLine(19 + jx, 14 + jy, 8 + jx, 14 + jy, th);
                    drawLine(8 + jx, 14 + jy, 8 + jx, 6 + jy, th);
                    drawLine(8 + jx, 6 + jy, 19 + jx, 6 + jy, th);
                    drawLine(19 + jx, 6 + jy, 19 + jx, 23 + jy, th);
                    drawLine(19 + jx, 23 + jy, 10 + jx, 23 + jy, th);
                    break;
            }
        } else {
            // Letters A (0) to Z (25)
            switch (label) {
                case 0: // A
                    drawLine(7 + jx, 23 + jy, 14 + jx, 5 + jy, th);
                    drawLine(14 + jx, 5 + jy, 21 + jx, 23 + jy, th);
                    drawLine(10 + jx, 16 + jy, 18 + jx, 16 + jy, th);
                    break;
                case 1: // B
                    drawLine(8 + jx, 5 + jy, 8 + jx, 23 + jy, th);
                    drawLine(8 + jx, 5 + jy, 18 + jx, 5 + jy, th);
                    drawLine(18 + jx, 5 + jy, 18 + jx, 14 + jy, th);
                    drawLine(18 + jx, 14 + jy, 8 + jx, 14 + jy, th);
                    drawLine(18 + jx, 14 + jy, 19 + jx, 23 + jy, th);
                    drawLine(19 + jx, 23 + jy, 8 + jx, 23 + jy, th);
                    break;
                case 2: // C
                    drawLine(20 + jx, 7 + jy, 9 + jx, 7 + jy, th);
                    drawLine(9 + jx, 7 + jy, 9 + jx, 22 + jy, th);
                    drawLine(9 + jx, 22 + jy, 20 + jx, 22 + jy, th);
                    break;
                case 3: // D
                    drawLine(8 + jx, 5 + jy, 8 + jx, 23 + jy, th);
                    drawLine(8 + jx, 5 + jy, 16 + jx, 5 + jy, th);
                    drawLine(16 + jx, 5 + jy, 20 + jx, 14 + jy, th);
                    drawLine(20 + jx, 14 + jy, 16 + jx, 23 + jy, th);
                    drawLine(16 + jx, 23 + jy, 8 + jx, 23 + jy, th);
                    break;
                case 4: // E
                    drawLine(8 + jx, 5 + jy, 8 + jx, 23 + jy, th);
                    drawLine(8 + jx, 5 + jy, 20 + jx, 5 + jy, th);
                    drawLine(8 + jx, 14 + jy, 17 + jx, 14 + jy, th);
                    drawLine(8 + jx, 23 + jy, 20 + jx, 23 + jy, th);
                    break;
                case 5: // F
                    drawLine(8 + jx, 5 + jy, 8 + jx, 23 + jy, th);
                    drawLine(8 + jx, 5 + jy, 20 + jx, 5 + jy, th);
                    drawLine(8 + jx, 14 + jy, 17 + jx, 14 + jy, th);
                    break;
                case 6: // G
                    drawLine(20 + jx, 7 + jy, 8 + jx, 7 + jy, th);
                    drawLine(8 + jx, 7 + jy, 8 + jx, 22 + jy, th);
                    drawLine(8 + jx, 22 + jy, 20 + jx, 22 + jy, th);
                    drawLine(20 + jx, 22 + jy, 20 + jx, 14 + jy, th);
                    drawLine(20 + jx, 14 + jy, 14 + jx, 14 + jy, th);
                    break;
                case 7: // H
                    drawLine(8 + jx, 5 + jy, 8 + jx, 23 + jy, th);
                    drawLine(20 + jx, 5 + jy, 20 + jx, 23 + jy, th);
                    drawLine(8 + jx, 14 + jy, 20 + jx, 14 + jy, th);
                    break;
                case 8: // I
                    drawLine(10 + jx, 5 + jy, 18 + jx, 5 + jy, th);
                    drawLine(14 + jx, 5 + jy, 14 + jx, 23 + jy, th);
                    drawLine(10 + jx, 23 + jy, 18 + jx, 23 + jy, th);
                    break;
                case 9: // J
                    drawLine(12 + jx, 5 + jy, 20 + jx, 5 + jy, th);
                    drawLine(18 + jx, 5 + jy, 18 + jx, 21 + jy, th);
                    drawLine(18 + jx, 21 + jy, 10 + jx, 21 + jy, th);
                    drawLine(10 + jx, 21 + jy, 10 + jx, 16 + jy, th);
                    break;
                case 10: // K
                    drawLine(8 + jx, 5 + jy, 8 + jx, 23 + jy, th);
                    drawLine(20 + jx, 5 + jy, 8 + jx, 14 + jy, th);
                    drawLine(8 + jx, 14 + jy, 20 + jx, 23 + jy, th);
                    break;
                case 11: // L
                    drawLine(8 + jx, 5 + jy, 8 + jx, 23 + jy, th);
                    drawLine(8 + jx, 23 + jy, 20 + jx, 23 + jy, th);
                    break;
                case 12: // M
                    drawLine(7 + jx, 23 + jy, 7 + jx, 5 + jy, th);
                    drawLine(7 + jx, 5 + jy, 14 + jx, 15 + jy, th);
                    drawLine(14 + jx, 15 + jy, 21 + jx, 5 + jy, th);
                    drawLine(21 + jx, 5 + jy, 21 + jx, 23 + jy, th);
                    break;
                case 13: // N
                    drawLine(8 + jx, 23 + jy, 8 + jx, 5 + jy, th);
                    drawLine(8 + jx, 5 + jy, 20 + jx, 23 + jy, th);
                    drawLine(20 + jx, 23 + jy, 20 + jx, 5 + jy, th);
                    break;
                case 14: // O
                    drawLine(9 + jx, 6 + jy, 19 + jx, 6 + jy, th);
                    drawLine(19 + jx, 6 + jy, 19 + jx, 22 + jy, th);
                    drawLine(19 + jx, 22 + jy, 9 + jx, 22 + jy, th);
                    drawLine(9 + jx, 22 + jy, 9 + jx, 6 + jy, th);
                    break;
                case 15: // P
                    drawLine(8 + jx, 5 + jy, 8 + jx, 23 + jy, th);
                    drawLine(8 + jx, 5 + jy, 19 + jx, 5 + jy, th);
                    drawLine(19 + jx, 5 + jy, 19 + jx, 14 + jy, th);
                    drawLine(19 + jx, 14 + jy, 8 + jx, 14 + jy, th);
                    break;
                case 16: // Q
                    drawLine(9 + jx, 6 + jy, 19 + jx, 6 + jy, th);
                    drawLine(19 + jx, 6 + jy, 19 + jx, 21 + jy, th);
                    drawLine(19 + jx, 21 + jy, 9 + jx, 21 + jy, th);
                    drawLine(9 + jx, 21 + jy, 9 + jx, 6 + jy, th);
                    drawLine(15 + jx, 17 + jy, 22 + jx, 24 + jy, th);
                    break;
                case 17: // R
                    drawLine(8 + jx, 5 + jy, 8 + jx, 23 + jy, th);
                    drawLine(8 + jx, 5 + jy, 19 + jx, 5 + jy, th);
                    drawLine(19 + jx, 5 + jy, 19 + jx, 14 + jy, th);
                    drawLine(19 + jx, 14 + jy, 8 + jx, 14 + jy, th);
                    drawLine(13 + jx, 14 + jy, 20 + jx, 23 + jy, th);
                    break;
                case 18: // S
                    drawLine(19 + jx, 7 + jy, 9 + jx, 7 + jy, th);
                    drawLine(9 + jx, 7 + jy, 9 + jx, 14 + jy, th);
                    drawLine(9 + jx, 14 + jy, 19 + jx, 14 + jy, th);
                    drawLine(19 + jx, 14 + jy, 19 + jx, 22 + jy, th);
                    drawLine(19 + jx, 22 + jy, 8 + jx, 22 + jy, th);
                    break;
                case 19: // T
                    drawLine(7 + jx, 5 + jy, 21 + jx, 5 + jy, th);
                    drawLine(14 + jx, 5 + jy, 14 + jx, 23 + jy, th);
                    break;
                case 20: // U
                    drawLine(8 + jx, 5 + jy, 8 + jx, 21 + jy, th);
                    drawLine(8 + jx, 21 + jy, 20 + jx, 21 + jy, th);
                    drawLine(20 + jx, 21 + jy, 20 + jx, 5 + jy, th);
                    break;
                case 21: // V
                    drawLine(7 + jx, 5 + jy, 14 + jx, 23 + jy, th);
                    drawLine(14 + jx, 23 + jy, 21 + jx, 5 + jy, th);
                    break;
                case 22: // W
                    drawLine(7 + jx, 5 + jy, 9 + jx, 23 + jy, th);
                    drawLine(9 + jx, 23 + jy, 14 + jx, 14 + jy, th);
                    drawLine(14 + jx, 14 + jy, 19 + jx, 23 + jy, th);
                    drawLine(19 + jx, 23 + jy, 21 + jx, 5 + jy, th);
                    break;
                case 23: // X
                    drawLine(8 + jx, 5 + jy, 20 + jx, 23 + jy, th);
                    drawLine(20 + jx, 5 + jy, 8 + jx, 23 + jy, th);
                    break;
                case 24: // Y
                    drawLine(7 + jx, 5 + jy, 14 + jx, 14 + jy, th);
                    drawLine(21 + jx, 5 + jy, 14 + jx, 14 + jy, th);
                    drawLine(14 + jx, 14 + jy, 14 + jx, 23 + jy, th);
                    break;
                case 25: // Z
                    drawLine(8 + jx, 6 + jy, 20 + jx, 6 + jy, th);
                    drawLine(20 + jx, 6 + jy, 8 + jx, 22 + jy, th);
                    drawLine(8 + jx, 22 + jy, 20 + jx, 22 + jy, th);
                    break;
            }
        }
    }

    // Creates synthetic dataset with high variety and augmentations
    inline void GenerateSyntheticDataset(DatasetContainer& outData, int samplesPerClass, bool isLetter) {
        int numClasses = isLetter ? 26 : 10;
        int total = samplesPerClass * numClasses;

        outData.numSamples = total;
        outData.imageWidth = 28;
        outData.imageHeight = 28;
        outData.inputDim = 784;
        outData.images.resize(total * 784);
        outData.labels.resize(total);

        for (int c = 0; c < numClasses; c++) {
            for (int s = 0; s < samplesPerClass; s++) {
                int idx = c * samplesPerClass + s;
                outData.labels[idx] = c;
                GenerateSyntheticCharacter(&outData.images[idx * 784], c, isLetter);
            }
        }
    }
}
