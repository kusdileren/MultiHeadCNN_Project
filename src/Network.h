#pragma once
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <string>
#include <fstream>
#include <algorithm>
#include <random>

namespace CNN {

    enum TaskHead {
        HEAD_DIGIT = 0,  // 10 sinif: 0 - 9
        HEAD_LETTER = 1  // 26 sinif: A - Z
    };

    struct MultiHeadConfig {
        int numFilters1 = 16;      // 1. Conv2D katmani filtre sayisi (8, 16, 32)
        int numFilters2 = 32;      // 2. Conv2D katmani filtre sayisi (16, 32)
        int denseNeurons = 128;    // Ortak Dense (Tam Baglantili) noron sayisi (64, 128, 256)
        int poolSize = 2;          // MaxPooling 2x2
        int poolStride = 2;        // Adim = 2
        int numDigitClasses = 10;
        int numLetterClasses = 26;
        float learningRate = 0.0500f;
    };

    // En iyi validasyon epoch'unun agirliklarini saklamak icin kopya yapisi
    struct WeightSnapshot {
        std::vector<float> conv1W, conv1B;
        std::vector<float> conv2W, conv2B;
        std::vector<float> denseW, denseB;
        std::vector<float> digitW, digitB;
        std::vector<float> letterW, letterB;
    };

    // 2 Katmanli Ortak CNN (Conv1 -> Pool1 -> Conv2 -> Pool2) + FCN (Dense + Cift Softmax Baslik)
    class MultiHeadCNN {
    public:
        MultiHeadConfig config;

        // --- KATMAN 1: Conv2D_1 [numFilters1][1][3][3] ---
        std::vector<float> conv1Weights, conv1Biases;
        std::vector<float> conv1GradW, conv1GradB;

        // --- KATMAN 2: Conv2D_2 [numFilters2][numFilters1][3][3] ---
        std::vector<float> conv2Weights, conv2Biases;
        std::vector<float> conv2GradW, conv2GradB;

        // --- ORTAK FCN (DENSE): [denseNeurons][flattenDim] ---
        int flattenDim = 0; // numFilters2 * 7 * 7
        std::vector<float> denseWeights, denseBiases;
        std::vector<float> denseGradW, denseGradB;

        // --- RAKAM BASLIGI (10 sinif): [10][denseNeurons] ---
        std::vector<float> digitHeadWeights, digitHeadBiases;
        std::vector<float> digitHeadGradW, digitHeadGradB;

        // --- HARF BASLIGI (26 sinif): [26][denseNeurons] ---
        std::vector<float> letterHeadWeights, letterHeadBiases;
        std::vector<float> letterHeadGradW, letterHeadGradB;

        // --- ILERI BESLEME CIKIS MATRISLERI (Gorsellestirme ve Backprop icin) ---
        std::vector<float> conv1PreAct, conv1Act; // numFilters1 * 28 * 28
        std::vector<float> pool1Act;              // numFilters1 * 14 * 14
        std::vector<int>   pool1ArgMax;           // numFilters1 * 14 * 14

        std::vector<float> conv2PreAct, conv2Act; // numFilters2 * 14 * 14
        std::vector<float> pool2Act;              // numFilters2 * 7 * 7 (Flatten girisi)
        std::vector<int>   pool2ArgMax;           // numFilters2 * 7 * 7

        std::vector<float> densePreAct, denseAct; // denseNeurons
        std::vector<float> digitProbs;            // 10 (Softmax)
        std::vector<float> letterProbs;           // 26 (Softmax)

        // --- KAYDEDILEN MODEL METRIKLERI (v2/v3 model dosyasinda saklanir) ---
        float savedAccuracy = -1.0f;              // -1: henuz olculmedi (test dogrulugu)
        float savedBestLoss = 999.0f;             // en dusuk egitim kaybi
        std::vector<float> savedLossHistory;      // epoch egitim (train) kayip gecmisi
        float savedBestValAcc = -1.0f;            // en iyi validasyon dogrulugu
        int savedBestEpoch = 0;                   // en iyi validasyon epoch numarasi
        std::vector<float> savedValLossHistory;   // epoch validasyon (val) kayip gecmisi

        MultiHeadCNN(const MultiHeadConfig& cfg) {
            Initialize(cfg);
        }

        void Initialize(const MultiHeadConfig& cfg) {
            config = cfg;
            int F1 = config.numFilters1;
            int F2 = config.numFilters2;
            flattenDim = F2 * 7 * 7;

            savedAccuracy = -1.0f;
            savedBestLoss = 999.0f;
            savedLossHistory.clear();
            savedBestValAcc = -1.0f;
            savedBestEpoch = 0;
            savedValLossHistory.clear();

            std::mt19937 rng(42);

            // 1. Conv2D_1
            int c1Size = F1 * 9;
            conv1Weights.resize(c1Size);
            conv1Biases.assign(F1, 0.01f);
            conv1GradW.assign(c1Size, 0.0f);
            conv1GradB.assign(F1, 0.0f);
            FillNormal(conv1Weights, std::sqrt(2.0f / 9.0f), rng);

            // 2. Conv2D_2
            int c2Size = F2 * F1 * 9;
            conv2Weights.resize(c2Size);
            conv2Biases.assign(F2, 0.01f);
            conv2GradW.assign(c2Size, 0.0f);
            conv2GradB.assign(F2, 0.0f);
            FillNormal(conv2Weights, std::sqrt(2.0f / (float)(F1 * 9)), rng);

            // 3. Ortak Dense
            int dSize = config.denseNeurons * flattenDim;
            denseWeights.resize(dSize);
            denseBiases.assign(config.denseNeurons, 0.01f);
            denseGradW.assign(dSize, 0.0f);
            denseGradB.assign(config.denseNeurons, 0.0f);
            FillNormal(denseWeights, std::sqrt(2.0f / (float)flattenDim), rng);

            // 4. Rakam Basligi
            int digSize = config.numDigitClasses * config.denseNeurons;
            digitHeadWeights.resize(digSize);
            digitHeadBiases.assign(config.numDigitClasses, 0.0f);
            digitHeadGradW.assign(digSize, 0.0f);
            digitHeadGradB.assign(config.numDigitClasses, 0.0f);
            FillNormal(digitHeadWeights, std::sqrt(2.0f / (float)(config.denseNeurons + config.numDigitClasses)), rng); //xavier yöntemi var leakyrelu olmadığı için

            // 5. Harf Basligi
            int letSize = config.numLetterClasses * config.denseNeurons;
            letterHeadWeights.resize(letSize);
            letterHeadBiases.assign(config.numLetterClasses, 0.0f);
            letterHeadGradW.assign(letSize, 0.0f);
            letterHeadGradB.assign(config.numLetterClasses, 0.0f);
            FillNormal(letterHeadWeights, std::sqrt(2.0f / (float)(config.denseNeurons + config.numLetterClasses)), rng); //xavier yöntemi var leakyrelu olmadığı için

            // Ara aktivasyon tamponlari
            conv1PreAct.assign(F1 * 28 * 28, 0.0f);
            conv1Act.assign(F1 * 28 * 28, 0.0f);
            pool1Act.assign(F1 * 14 * 14, 0.0f);
            pool1ArgMax.assign(F1 * 14 * 14, 0);

            conv2PreAct.assign(F2 * 14 * 14, 0.0f);
            conv2Act.assign(F2 * 14 * 14, 0.0f);
            pool2Act.assign(F2 * 7 * 7, 0.0f);
            pool2ArgMax.assign(F2 * 7 * 7, 0);

            densePreAct.assign(config.denseNeurons, 0.0f);
            denseAct.assign(config.denseNeurons, 0.0f);
            digitProbs.assign(config.numDigitClasses, 0.0f);
            letterProbs.assign(config.numLetterClasses, 0.0f);
        }

        // ================= ILERI BESLEME (FORWARD PASS) =================
        void ForwardShared(const float* input28x28) {
            int F1 = config.numFilters1;
            int F2 = config.numFilters2;

            // 1. Conv2D_1 (28x28x1 -> 28x28xF1) + LeakyReLU (noron olmesini engeller)
            for (int f = 0; f < F1; f++) {
                const float* k = &conv1Weights[f * 9];
                float bias = conv1Biases[f];
                int outOff = f * 784;

                for (int r = 0; r < 28; r++) {
                    for (int c = 0; c < 28; c++) {
                        float sum = bias;
                        for (int kr = -1; kr <= 1; kr++) {
                            int inR = r + kr;
                            if (inR < 0 || inR >= 28) continue;
                            for (int kc = -1; kc <= 1; kc++) {
                                int inC = c + kc;
                                if (inC < 0 || inC >= 28) continue;
                                sum += input28x28[inR * 28 + inC] * k[(kr + 1) * 3 + (kc + 1)];
                            }
                        }
                        int idx = outOff + r * 28 + c;
                        conv1PreAct[idx] = sum;
                        conv1Act[idx] = (sum > 0.0f) ? sum : (0.01f * sum);
                    }
                }
            }

            // 2. MaxPooling_1 (28x28xF1 -> 14x14xF1)
            MaxPool2x2(conv1Act, F1, 28, 28, pool1Act, pool1ArgMax);

            // 3. Conv2D_2 (14x14xF1 -> 14x14xF2) + LeakyReLU
            for (int f2 = 0; f2 < F2; f2++) {
                float bias = conv2Biases[f2];
                int outOff = f2 * 196;

                for (int r = 0; r < 14; r++) {
                    for (int c = 0; c < 14; c++) {
                        float sum = bias;
                        for (int f1 = 0; f1 < F1; f1++) {
                            const float* inMap = &pool1Act[f1 * 196];
                            const float* k = &conv2Weights[(f2 * F1 + f1) * 9];
                            for (int kr = -1; kr <= 1; kr++) {
                                int inR = r + kr;
                                if (inR < 0 || inR >= 14) continue;
                                for (int kc = -1; kc <= 1; kc++) {
                                    int inC = c + kc;
                                    if (inC < 0 || inC >= 14) continue;
                                    sum += inMap[inR * 14 + inC] * k[(kr + 1) * 3 + (kc + 1)];
                                }
                            }
                        }
                        int idx = outOff + r * 14 + c;
                        conv2PreAct[idx] = sum;
                        conv2Act[idx] = (sum > 0.0f) ? sum : (0.01f * sum);
                    }
                }
            }

            // 4. MaxPooling_2 (14x14xF2 -> 7x7xF2)
            MaxPool2x2(conv2Act, F2, 14, 14, pool2Act, pool2ArgMax);

            // 5. Ortak FCN (Dense) Katmani: Flatten(pool2Act) -> denseNeurons + LeakyReLU
            const float* flatInput = pool2Act.data();
            for (int d = 0; d < config.denseNeurons; d++) {
                const float* w = &denseWeights[d * flattenDim];
                float sum = denseBiases[d];
                for (int p = 0; p < flattenDim; p++) {
                    sum += flatInput[p] * w[p];
                }
                densePreAct[d] = sum;
                denseAct[d] = (sum > 0.0f) ? sum : (0.01f * sum);
            }
        }

        // Tahmin (Forward + Softmax)
        int Predict(const float* input28x28, TaskHead head, std::vector<float>& outProbs) {
            ForwardShared(input28x28);
            if (head == HEAD_DIGIT) {
                ForwardSoftmaxHead(digitHeadWeights, digitHeadBiases, config.numDigitClasses, digitProbs);
                outProbs = digitProbs;
            } else {
                ForwardSoftmaxHead(letterHeadWeights, letterHeadBiases, config.numLetterClasses, letterProbs);
                outProbs = letterProbs;
            }

            int bestClass = 0;
            float maxProb = outProbs[0];
            for (size_t i = 1; i < outProbs.size(); i++) {
                if (outProbs[i] > maxProb) {
                    maxProb = outProbs[i];
                    bestClass = (int)i;
                }
            }
            return bestClass;
        }

        // ================= MINI-BATCH EGITIM (KARARLI GERIYE YAYILIM) =================
        // Tek tek orneklerdeki ani turev patlamalarini onlemek icin batchSize kadar
        // ornegin gradyani toplanir, ortalamasi alinip SGD ile agirliklar guncellenir.
        float TrainBatch(const float* const* rawInputs, const int* trueLabels, int batchSize, TaskHead head) {
            if (batchSize <= 0) return 0.0f;

            int numClasses = (head == HEAD_DIGIT) ? config.numDigitClasses : config.numLetterClasses;
            std::vector<float>& probs = (head == HEAD_DIGIT) ? digitProbs : letterProbs;
            std::vector<float>& headW = (head == HEAD_DIGIT) ? digitHeadWeights : letterHeadWeights;
            std::vector<float>& headB = (head == HEAD_DIGIT) ? digitHeadBiases : letterHeadBiases;
            std::vector<float>& headGradW = (head == HEAD_DIGIT) ? digitHeadGradW : letterHeadGradW;
            std::vector<float>& headGradB = (head == HEAD_DIGIT) ? digitHeadGradB : letterHeadGradB;

            // Gradyan biriktirme tamponlarini sifirla
            std::fill(conv1GradW.begin(), conv1GradW.end(), 0.0f);
            std::fill(conv1GradB.begin(), conv1GradB.end(), 0.0f);
            std::fill(conv2GradW.begin(), conv2GradW.end(), 0.0f);
            std::fill(conv2GradB.begin(), conv2GradB.end(), 0.0f);
            std::fill(denseGradW.begin(), denseGradW.end(), 0.0f);
            std::fill(denseGradB.begin(), denseGradB.end(), 0.0f);
            std::fill(headGradW.begin(), headGradW.end(), 0.0f);
            std::fill(headGradB.begin(), headGradB.end(), 0.0f);

            int F1 = config.numFilters1;
            int F2 = config.numFilters2;
            float totalLoss = 0.0f;
            int validCount = 0;

            std::vector<float> deltaHead(numClasses);
            std::vector<float> deltaDense(config.denseNeurons);
            std::vector<float> deltaFlat(flattenDim);
            std::vector<float> deltaConv2(F2 * 196);
            std::vector<float> deltaPool1(F1 * 196);
            std::vector<float> deltaConv1(F1 * 784);

            for (int b = 0; b < batchSize; b++) {
                int trueLabel = trueLabels[b];
                if (trueLabel < 0 || trueLabel >= numClasses) continue;
                validCount++;

                const float* input28x28 = rawInputs[b];

                // --- Ileri Besleme ---
                ForwardShared(input28x28);
                ForwardSoftmaxHead(headW, headB, numClasses, probs);
                totalLoss += -std::log(std::max(probs[trueLabel], 1e-12f));

                for (int c = 0; c < numClasses; c++) {
                    deltaHead[c] = probs[c] - (c == trueLabel ? 1.0f : 0.0f);
                }

                // 1. Cikis Basligi Gradyanlari
                std::fill(deltaDense.begin(), deltaDense.end(), 0.0f);
                for (int c = 0; c < numClasses; c++) {
                    float dH = deltaHead[c];
                    const float* wRow = &headW[c * config.denseNeurons];
                    float* gRow = &headGradW[c * config.denseNeurons];
                    for (int d = 0; d < config.denseNeurons; d++) {
                        deltaDense[d] += dH * wRow[d];
                        gRow[d] += dH * denseAct[d];
                    }
                    headGradB[c] += dH;
                }

                // Dense LeakyReLU turevi
                for (int d = 0; d < config.denseNeurons; d++) {
                    if (densePreAct[d] <= 0.0f) deltaDense[d] *= 0.01f;
                }

                // 2. Ortak Dense Gradyanlari -> deltaFlat
                std::fill(deltaFlat.begin(), deltaFlat.end(), 0.0f);
                const float* flatInput = pool2Act.data();
                for (int d = 0; d < config.denseNeurons; d++) {
                    float dD = deltaDense[d];
                    if (dD == 0.0f) continue;
                    const float* wRow = &denseWeights[d * flattenDim];
                    float* gRow = &denseGradW[d * flattenDim];
                    for (int p = 0; p < flattenDim; p++) {
                        deltaFlat[p] += dD * wRow[p];
                        gRow[p] += dD * flatInput[p];
                    }
                    denseGradB[d] += dD;
                }

                // 3. MaxPool_2 Geri Yayilimi + Conv2 LeakyReLU turevi
                std::fill(deltaConv2.begin(), deltaConv2.end(), 0.0f);
                MaxPool2x2Backward(deltaFlat, pool2ArgMax, F2, 14, 14, deltaConv2);
                for (int i = 0; i < F2 * 196; i++) {
                    if (conv2PreAct[i] <= 0.0f) deltaConv2[i] *= 0.01f;
                }

                // 4. Conv2D_2 Gradyanlari -> deltaPool1
                std::fill(deltaPool1.begin(), deltaPool1.end(), 0.0f);
                for (int f2 = 0; f2 < F2; f2++) {
                    int outOff = f2 * 196;
                    for (int r = 0; r < 14; r++) {
                        for (int c = 0; c < 14; c++) {
                            float dC = deltaConv2[outOff + r * 14 + c];
                            if (dC == 0.0f) continue;
                            conv2GradB[f2] += dC;

                            for (int f1 = 0; f1 < F1; f1++) {
                                const float* inMap = &pool1Act[f1 * 196];
                                float* dInMap = &deltaPool1[f1 * 196];
                                int base = (f2 * F1 + f1) * 9;
                                const float* k = &conv2Weights[base];
                                float* gK = &conv2GradW[base];

                                for (int kr = -1; kr <= 1; kr++) {
                                    int inR = r + kr;
                                    if (inR < 0 || inR >= 14) continue;
                                    for (int kc = -1; kc <= 1; kc++) {
                                        int inC = c + kc;
                                        if (inC < 0 || inC >= 14) continue;
                                        int kIdx = (kr + 1) * 3 + (kc + 1);
                                        gK[kIdx] += dC * inMap[inR * 14 + inC];
                                        dInMap[inR * 14 + inC] += dC * k[kIdx];
                                    }
                                }
                            }
                        }
                    }
                }

                // 5. MaxPool_1 Geri Yayilimi + Conv1 LeakyReLU turevi
                std::fill(deltaConv1.begin(), deltaConv1.end(), 0.0f);
                MaxPool2x2Backward(deltaPool1, pool1ArgMax, F1, 28, 28, deltaConv1);
                for (int i = 0; i < F1 * 784; i++) {
                    if (conv1PreAct[i] <= 0.0f) deltaConv1[i] *= 0.01f;
                }

                // 6. Conv2D_1 Gradyanlari
                for (int f1 = 0; f1 < F1; f1++) {
                    int outOff = f1 * 784;
                    float* gK = &conv1GradW[f1 * 9];
                    for (int r = 0; r < 28; r++) {
                        for (int c = 0; c < 28; c++) {
                            float dC = deltaConv1[outOff + r * 28 + c];
                            if (dC == 0.0f) continue;
                            conv1GradB[f1] += dC;

                            for (int kr = -1; kr <= 1; kr++) {
                                int inR = r + kr;
                                if (inR < 0 || inR >= 28) continue;
                                for (int kc = -1; kc <= 1; kc++) {
                                    int inC = c + kc;
                                    if (inC < 0 || inC >= 28) continue;
                                    gK[(kr + 1) * 3 + (kc + 1)] += dC * input28x28[inR * 28 + inC];
                                }
                            }
                        }
                    }
                }
            }

            if (validCount == 0) return 0.0f;

            // Ortalanmis gradyanlarla tum agirliklari guncelle (Mini-Batch SGD + Gradient Clipping)
            float invN = 1.0f / (float)validCount;
            UpdateParams(headW, headGradW, invN);
            UpdateParams(headB, headGradB, invN);
            UpdateParams(denseWeights, denseGradW, invN);
            UpdateParams(denseBiases, denseGradB, invN);
            UpdateParams(conv2Weights, conv2GradW, invN);
            UpdateParams(conv2Biases, conv2GradB, invN);
            UpdateParams(conv1Weights, conv1GradW, invN);
            UpdateParams(conv1Biases, conv1GradB, invN);

            return totalLoss * invN;
        }

        // Tek ornek egitimi (geriye donuk uyumluluk icin)
        float TrainSample(const float* rawInput, int trueLabel, TaskHead head) {
            return TrainBatch(&rawInput, &trueLabel, 1, head);
        }

        // ================= EN IYI AGIRLIK KOPYALAMA / GERI YUKLEME =================
        WeightSnapshot GetWeightSnapshot() const {
            WeightSnapshot snap;
            snap.conv1W = conv1Weights; snap.conv1B = conv1Biases;
            snap.conv2W = conv2Weights; snap.conv2B = conv2Biases;
            snap.denseW = denseWeights; snap.denseB = denseBiases;
            snap.digitW = digitHeadWeights; snap.digitB = digitHeadBiases;
            snap.letterW = letterHeadWeights; snap.letterB = letterHeadBiases;
            return snap;
        }

        void ApplyWeightSnapshot(const WeightSnapshot& snap) {
            conv1Weights = snap.conv1W; conv1Biases = snap.conv1B;
            conv2Weights = snap.conv2W; conv2Biases = snap.conv2B;
            denseWeights = snap.denseW; denseBiases = snap.denseB;
            digitHeadWeights = snap.digitW; digitHeadBiases = snap.digitB;
            letterHeadWeights = snap.letterW; letterHeadBiases = snap.letterB;
        }

        // ================= MODEL KAYDET / YUKLE =================
        bool IsHeadTrained(TaskHead h) const {
            const std::vector<float>& b = (h == HEAD_LETTER) ? letterHeadBiases : digitHeadBiases;
            for (float v : b) {
                if (v != 0.0f) return true;
            }
            return false;
        }

        bool SaveModel(const std::string& path) const {
            std::ofstream out(path, std::ios::binary);
            if (!out.is_open()) return false;

            const uint32_t magic = 0x4D48434E; // "MHCN"
            const uint32_t version = 3;        // v3: train + validation loss & en iyi validasyon dahil
            out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
            out.write(reinterpret_cast<const char*>(&version), sizeof(version));

            // Mimari ayarlari
            out.write(reinterpret_cast<const char*>(&config.numFilters1), sizeof(int));
            out.write(reinterpret_cast<const char*>(&config.numFilters2), sizeof(int));
            out.write(reinterpret_cast<const char*>(&config.denseNeurons), sizeof(int));
            out.write(reinterpret_cast<const char*>(&config.numDigitClasses), sizeof(int));
            out.write(reinterpret_cast<const char*>(&config.numLetterClasses), sizeof(int));

            // Conv1, Conv2, Dense ve iki basligin agirlik + bias degerleri
            WriteVec(out, conv1Weights);
            WriteVec(out, conv1Biases);
            WriteVec(out, conv2Weights);
            WriteVec(out, conv2Biases);
            WriteVec(out, denseWeights);
            WriteVec(out, denseBiases);
            WriteVec(out, digitHeadWeights);
            WriteVec(out, digitHeadBiases);
            WriteVec(out, letterHeadWeights);
            WriteVec(out, letterHeadBiases);

            // v2 metrikleri: test dogrulugu, en dusuk kayip ve train kayip grafigi
            out.write(reinterpret_cast<const char*>(&savedAccuracy), sizeof(float));
            out.write(reinterpret_cast<const char*>(&savedBestLoss), sizeof(float));
            uint32_t lossCount = static_cast<uint32_t>(savedLossHistory.size());
            out.write(reinterpret_cast<const char*>(&lossCount), sizeof(uint32_t));
            WriteVec(out, savedLossHistory);

            // v3 metrikleri: en iyi validasyon dogrulugu, epoch ve val kayip grafigi
            out.write(reinterpret_cast<const char*>(&savedBestValAcc), sizeof(float));
            out.write(reinterpret_cast<const char*>(&savedBestEpoch), sizeof(int));
            uint32_t valCount = static_cast<uint32_t>(savedValLossHistory.size());
            out.write(reinterpret_cast<const char*>(&valCount), sizeof(uint32_t));
            WriteVec(out, savedValLossHistory);

            return out.good();
        }

        bool LoadModel(const std::string& path) {
            std::ifstream in(path, std::ios::binary);
            if (!in.is_open()) return false;

            uint32_t magic = 0, version = 0;
            in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
            in.read(reinterpret_cast<char*>(&version), sizeof(version));
            if (!in || magic != 0x4D48434E || version < 1 || version > 3) return false;

            int f1 = 0, f2 = 0, denseN = 0, numDig = 0, numLet = 0;
            in.read(reinterpret_cast<char*>(&f1), sizeof(int));
            in.read(reinterpret_cast<char*>(&f2), sizeof(int));
            in.read(reinterpret_cast<char*>(&denseN), sizeof(int));
            in.read(reinterpret_cast<char*>(&numDig), sizeof(int));
            in.read(reinterpret_cast<char*>(&numLet), sizeof(int));
            if (!in || f1 <= 0 || f2 <= 0 || denseN <= 0 || numDig <= 0 || numLet <= 0) return false;

            // Once ayarlari kur ve vektor boyutlarini hazirla
            MultiHeadConfig loadedCfg = config;
            loadedCfg.numFilters1 = f1;
            loadedCfg.numFilters2 = f2;
            loadedCfg.denseNeurons = denseN;
            loadedCfg.numDigitClasses = numDig;
            loadedCfg.numLetterClasses = numLet;
            Initialize(loadedCfg);

            // Agirlik ve biaslari yerine koy
            ReadVec(in, conv1Weights);
            ReadVec(in, conv1Biases);
            ReadVec(in, conv2Weights);
            ReadVec(in, conv2Biases);
            ReadVec(in, denseWeights);
            ReadVec(in, denseBiases);
            ReadVec(in, digitHeadWeights);
            ReadVec(in, digitHeadBiases);
            ReadVec(in, letterHeadWeights);
            ReadVec(in, letterHeadBiases);

            if (!in.good()) return false;

            // v2+: test dogrulugu ve train kayip gecmisi
            if (version >= 2) {
                float acc = -1.0f, bestL = 999.0f;
                uint32_t lossCount = 0;
                in.read(reinterpret_cast<char*>(&acc), sizeof(float));
                in.read(reinterpret_cast<char*>(&bestL), sizeof(float));
                in.read(reinterpret_cast<char*>(&lossCount), sizeof(uint32_t));
                if (in && lossCount <= 10000) {
                    savedAccuracy = acc;
                    savedBestLoss = bestL;
                    savedLossHistory.resize(lossCount);
                    ReadVec(in, savedLossHistory);
                }
            }

            // v3+: validasyon dogrulugu ve val kayip gecmisi
            if (version >= 3) {
                float bestVal = -1.0f;
                int bestEp = 0;
                uint32_t valCount = 0;
                in.read(reinterpret_cast<char*>(&bestVal), sizeof(float));
                in.read(reinterpret_cast<char*>(&bestEp), sizeof(int));
                in.read(reinterpret_cast<char*>(&valCount), sizeof(uint32_t));
                if (in && valCount <= 10000) {
                    savedBestValAcc = bestVal;
                    savedBestEpoch = bestEp;
                    savedValLossHistory.resize(valCount);
                    ReadVec(in, savedValLossHistory);
                }
            }

            return true;
        }

        // ================= OZNITELIK HARITASI CIKARICILARI (FEATURE MAPS) =================
        std::vector<unsigned char> GetConv1FeatureMap(int idx) const {
            if (idx < 0 || idx >= config.numFilters1) return std::vector<unsigned char>(784, 0);
            return NormalizeMap(&conv1Act[idx * 784], 784);
        }

        std::vector<unsigned char> GetPool1FeatureMap(int idx) const {
            if (idx < 0 || idx >= config.numFilters1) return std::vector<unsigned char>(196, 0);
            return NormalizeMap(&pool1Act[idx * 196], 196);
        }

        std::vector<unsigned char> GetConv2FeatureMap(int idx) const {
            if (idx < 0 || idx >= config.numFilters2) return std::vector<unsigned char>(196, 0);
            return NormalizeMap(&conv2Act[idx * 196], 196);
        }

        std::vector<unsigned char> GetPool2FeatureMap(int idx) const {
            if (idx < 0 || idx >= config.numFilters2) return std::vector<unsigned char>(49, 0);
            return NormalizeMap(&pool2Act[idx * 49], 49);
        }

    private:
        static void WriteVec(std::ofstream& out, const std::vector<float>& v) {
            if (!v.empty()) {
                out.write(reinterpret_cast<const char*>(v.data()),
                          static_cast<std::streamsize>(v.size() * sizeof(float)));
            }
        }

        static void ReadVec(std::ifstream& in, std::vector<float>& v) {
            if (!v.empty()) {
                in.read(reinterpret_cast<char*>(v.data()),
                        static_cast<std::streamsize>(v.size() * sizeof(float)));
            }
        }

        void UpdateParams(std::vector<float>& params, const std::vector<float>& grads, float invN) {
            float lr = config.learningRate;
            for (size_t i = 0; i < params.size(); i++) {
                float g = std::clamp(grads[i] * invN, -5.0f, 5.0f);
                params[i] -= lr * g;
            }
        }

        static void FillNormal(std::vector<float>& vec, float stddev, std::mt19937& rng) {
            std::normal_distribution<float> dist(0.0f, stddev);
            for (float& v : vec) v = dist(rng);
        }

        static void MaxPool2x2(const std::vector<float>& in, int channels, int H, int W,
                               std::vector<float>& out, std::vector<int>& argMax) {
            int outH = H / 2;
            int outW = W / 2;
            int inPlane = H * W;
            int outPlane = outH * outW;

            for (int f = 0; f < channels; f++) {
                int inOff = f * inPlane;
                int outOff = f * outPlane;
                for (int pr = 0; pr < outH; pr++) {
                    int r0 = pr * 2;
                    for (int pc = 0; pc < outW; pc++) {
                        int c0 = pc * 2;
                        float maxVal = in[inOff + r0 * W + c0];
                        int best = 0;

                        float v01 = in[inOff + r0 * W + (c0 + 1)];
                        if (v01 > maxVal) { maxVal = v01; best = 1; }

                        float v10 = in[inOff + (r0 + 1) * W + c0];
                        if (v10 > maxVal) { maxVal = v10; best = 2; }

                        float v11 = in[inOff + (r0 + 1) * W + (c0 + 1)];
                        if (v11 > maxVal) { maxVal = v11; best = 3; }

                        int pIdx = outOff + pr * outW + pc;
                        out[pIdx] = maxVal;
                        argMax[pIdx] = best;
                    }
                }
            }
        }

        static void MaxPool2x2Backward(const std::vector<float>& deltaOut, const std::vector<int>& argMax,
                                       int channels, int H, int W, std::vector<float>& deltaIn) {
            int outH = H / 2;
            int outW = W / 2;
            int inPlane = H * W;
            int outPlane = outH * outW;

            for (int f = 0; f < channels; f++) {
                int inOff = f * inPlane;
                int outOff = f * outPlane;
                for (int pr = 0; pr < outH; pr++) {
                    int r0 = pr * 2;
                    for (int pc = 0; pc < outW; pc++) {
                        int c0 = pc * 2;
                        int pIdx = outOff + pr * outW + pc;
                        int best = argMax[pIdx];
                        int dr = (best >= 2) ? 1 : 0;
                        int dc = (best % 2 == 1) ? 1 : 0;
                        deltaIn[inOff + (r0 + dr) * W + (c0 + dc)] = deltaOut[pIdx];
                    }
                }
            }
        }

        void ForwardSoftmaxHead(const std::vector<float>& W, const std::vector<float>& B,
                                int numC, std::vector<float>& outProbs) {
            std::vector<float> logits(numC);
            float maxLogit = -1e9f;

            for (int c = 0; c < numC; c++) {
                const float* w = &W[c * config.denseNeurons];
                float sum = B[c];
                for (int d = 0; d < config.denseNeurons; d++) {
                    sum += denseAct[d] * w[d];
                }
                logits[c] = sum;
                if (sum > maxLogit) maxLogit = sum;
            }

			// Softmax hesaplamasi (numerik stabilite icin maxLogit cikarildi)
            float sumExp = 0.0f;
            for (int c = 0; c < numC; c++) {
                outProbs[c] = std::exp(logits[c] - maxLogit);
                sumExp += outProbs[c];
            }
            for (int c = 0; c < numC; c++) {
                outProbs[c] /= sumExp;
            }
        }

        static std::vector<unsigned char> NormalizeMap(const float* src, int size) {
            std::vector<unsigned char> bmp(size, 0);
            float maxVal = 0.0f;
            for (int i = 0; i < size; i++) {
                if (src[i] > maxVal) maxVal = src[i];
            }
            if (maxVal < 1e-5f) maxVal = 1.0f;
            for (int i = 0; i < size; i++) {
                int val = (int)((src[i] / maxVal) * 255.0f);
                bmp[i] = (unsigned char)std::clamp(val, 0, 255);
            }
            return bmp;
        }
    };
}
