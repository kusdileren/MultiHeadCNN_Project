#pragma once

#include "Process.h"
#include "Network.h"
#include "DatasetReader.h"
#include "FeatureMapForm.h"
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>

#using <System.dll>
#using <System.Windows.Forms.dll>
#using <System.Drawing.dll>

namespace CppCLRWinformsProjekt {

    using namespace System;
    using namespace System::ComponentModel;
    using namespace System::Collections;
    using namespace System::Windows::Forms;
    using namespace System::Drawing;
    using namespace System::Drawing::Drawing2D;
    using namespace System::Threading;

    public ref class Form1 : public System::Windows::Forms::Form
    {
    public:
        Form1(void)
        {
            InitializeComponent();

            this->DoubleBuffered = true;
            this->SetStyle(ControlStyles::OptimizedDoubleBuffer | ControlStyles::AllPaintingInWmPaint | ControlStyles::UserPaint, true);

            // Initialize CNN Network (2 Katmanli CNN: 16 -> 32 Filtre)
            CNN::MultiHeadConfig cfg;
            cfg.numFilters1 = 16;
            cfg.numFilters2 = 32;
            cfg.denseNeurons = 128;
            cfg.poolSize = 2;
            cfg.poolStride = 2;
            cfg.learningRate = 0.0500f;
            m_cnn = new CNN::MultiHeadCNN(cfg);

            // Allocate datasets
            m_trainData = new Dataset::DatasetContainer();
            m_testData = new Dataset::DatasetContainer();
            m_lossHistory = new std::vector<float>();
            m_valLossHistory = new std::vector<float>();
            m_classProbs = new std::vector<float>();

            // Setup drawing canvas
            m_canvasBitmap = gcnew Bitmap(picCanvas->Width, picCanvas->Height);
            ClearCanvas();

            // Default combobox selections (baslangic log kirliligini onlemek icin flag ile)
            m_isInitializing = true;
            cboDatasetMode->SelectedIndex = 0;  // EMNIST Harf
            cboConvFilters->SelectedIndex = 1;  // 16 -> 32 Filtre
            cboPooling->SelectedIndex = 0;      // Max 2x2 (x2)
            cboDenseNeurons->SelectedIndex = 1; // 128 Noron
            UpdatePerClassLimits(true);
            m_isInitializing = false;

            // Initial Lock State
            m_isDataLoaded = false;
            m_isModelReady = false;
            m_hasPredicted = false;
            m_isTraining = false;
            m_stopRequested = false;
            m_bestLoss = 999.0f;
            m_lastLoss = 0.0f;
            m_lastValLoss = 0.0f;
            m_bestValAcc = -1.0f;
            m_bestEpoch = 0;
            m_currentAccuracy = 0.0f;
            m_showHistogram = false;

            this->FormClosing += gcnew FormClosingEventHandler(this, &Form1::Form1_FormClosing);

            LogMessage(L"Sistem başarıyla başlatıldı. Aktif Mod: EMNIST Harf Tanıma (26 Sınıf).");
            if (!TryAutoLoadModelForCurrentMode()) {
                LogMessage(L"Kayıtlı model bulunamadı. Eğitim için 'Veri Setini Yükle' veya mevcut bir model için 'Modeli Yükle' butonuna basınız.");
            }
            ApplyLockState();
        }

    protected:
        ~Form1()
        {
            if (components) delete components;
            if (m_cnn) { delete m_cnn; m_cnn = nullptr; }
            if (m_trainData) { delete m_trainData; m_trainData = nullptr; }
            if (m_testData) { delete m_testData; m_testData = nullptr; }
            if (m_lossHistory) { delete m_lossHistory; m_lossHistory = nullptr; }
            if (m_valLossHistory) { delete m_valLossHistory; m_valLossHistory = nullptr; }
            if (m_classProbs) { delete m_classProbs; m_classProbs = nullptr; }
        }

    private:
        // Native CNN Pointers
        CNN::MultiHeadCNN* m_cnn = nullptr;
        Dataset::DatasetContainer* m_trainData = nullptr;
        Dataset::DatasetContainer* m_testData = nullptr;
        std::vector<float>* m_lossHistory = nullptr;
        std::vector<float>* m_valLossHistory = nullptr;
        std::vector<float>* m_classProbs = nullptr;

        // UI Drawing & State
        bool m_isInitializing = false;
        bool m_isDrawing = false;
        bool m_hasDrawn = false;
        Point m_lastPoint;
        Bitmap^ m_canvasBitmap;
        Thread^ m_trainThread = nullptr;
        bool m_isTraining = false;
        volatile bool m_stopRequested = false;
        CNN::TaskHead m_activeTrainHead = CNN::HEAD_LETTER;
        bool m_skipAutoLoad = false;

        // Lock & Metric State
        bool m_isDataLoaded = false;   // Egitim/test veri seti yuklendi mi?
        bool m_isModelReady = false;   // Model egitildi veya dosyadan yuklendi mi? (Tani icin yeterli)
        bool m_hasPredicted = false;
        float m_bestLoss = 999.0f;
        float m_lastLoss = 0.0f;
        float m_lastValLoss = 0.0f;
        float m_bestValAcc = -1.0f;
        int m_bestEpoch = 0;
        float m_currentAccuracy = 0.0f;
        bool m_showHistogram = false;

        // Delegates
        delegate void UpdateProgressDelegate(int currentEpoch, int totalEpochs, float trainLoss, float valLoss, float valAcc, bool isNewBest);
        delegate void TrainingFinishedDelegate(bool success, int bestEpoch, float bestValAcc, int testCorrect, int testTotal, bool usedTrainFallback);

        // UI Controls
        System::ComponentModel::Container^ components;

        // Panels (Cards)
        Panel^ pnlSidebar;
        Panel^ pnlDrawCard;
        Panel^ pnlLogCard;
        Panel^ pnlLossCard;
        Panel^ pnlResultsCard;

        // Sidebar Controls
        PictureBox^ picLogo;
        Label^ lblAppName;
        Label^ lblAppSub;

        Label^ lblSecDataset;
        Label^ lblDatasetMode;
        ComboBox^ cboDatasetMode;
        Label^ lblTrainPerClass;
        NumericUpDown^ numTrainPerClass;
        Label^ lblTestPerClass;
        NumericUpDown^ numTestPerClass;
        Button^ btnLoadData;
        Label^ lblTrainCount;
        Label^ lblTestCount;
        Label^ lblActiveMode;

        Label^ lblSecModel;
        Label^ lblConvFilters;
        ComboBox^ cboConvFilters;
        Label^ lblPooling;
        ComboBox^ cboPooling;
        Label^ lblDenseNeurons;
        ComboBox^ cboDenseNeurons;
        Label^ lblEpoch;
        NumericUpDown^ numEpoch;
        Label^ lblEta;
        NumericUpDown^ numEta;
        Button^ btnTrain;
        Button^ btnSaveModel;
        Button^ btnLoadModel;

        Label^ lblSecTest;
        Label^ lblAccuracy;
        Label^ lblModelStatus;

        // Draw Card Controls
        Label^ lblDrawTitle;
        PictureBox^ picCanvas;
        Button^ btnClear;
        Button^ btnPredict;
        Button^ btnFeatureMaps;
        Label^ lblConfidence;
        PictureBox^ picSmallInput;
        Label^ lblSmallInput;

        // Log Card Controls
        Label^ lblLogTitle;
        TextBox^ txtLog;

        // Loss Card Controls
        Label^ lblLossTitle;
        PictureBox^ picLossGraph;

        // Results Card Controls
        Label^ lblResultsTitle;
        Button^ btnToggleView;
        PictureBox^ picGauge;
        Label^ lblCheck1;
        Label^ lblCheck2;
        Label^ lblCheck3;
        Panel^ pnlResultsBanner;
        Label^ lblResultsBannerText;
        PictureBox^ picHistogram;

        // Yardimci: Managed String -> std::string (bellek sizintisi olmadan)
        std::string ManagedToNative(String^ s)
        {
            IntPtr ptr = System::Runtime::InteropServices::Marshal::StringToHGlobalAnsi(s);
            std::string res(static_cast<const char*>(ptr.ToPointer()));
            System::Runtime::InteropServices::Marshal::FreeHGlobal(ptr);
            return res;
        }

        // Yardimci: Aktif moda gore varsayilan model dosya yolu (models\harf_model.bin / rakam_model.bin)
        String^ GetModelsDirectory()
        {
            return System::IO::Path::Combine(Application::StartupPath, L"models");
        }

        String^ GetDefaultModelPath(bool isLetter)
        {
            return System::IO::Path::Combine(GetModelsDirectory(), isLetter ? L"harf_model.bin" : L"rakam_model.bin");
        }

        // Yardimci: Mod degisince sinif basina ornek ust limitlerini guncelle
        void UpdatePerClassLimits(bool isLetter)
        {
            Decimal maxTrain = isLetter ? Decimal(4800) : Decimal(6000);
            Decimal maxTest = isLetter ? Decimal(800) : Decimal(1000);

            if (numTrainPerClass->Value > maxTrain) numTrainPerClass->Value = maxTrain;
            numTrainPerClass->Maximum = maxTrain;

            if (numTestPerClass->Value > maxTest) numTestPerClass->Value = maxTest;
            numTestPerClass->Maximum = maxTest;
        }

        // Yardimci: Yuklenen modelin F1/F2/Dense ayarlarini arayuzle esitle
        void SyncModelUiFromConfig()
        {
            if (!m_cnn) return;
            if (m_cnn->config.numFilters1 == 8) cboConvFilters->SelectedIndex = 0;
            else if (m_cnn->config.numFilters1 == 32) cboConvFilters->SelectedIndex = 2;
            else cboConvFilters->SelectedIndex = 1;

            if (m_cnn->config.denseNeurons == 64) cboDenseNeurons->SelectedIndex = 0;
            else if (m_cnn->config.denseNeurons == 256) cboDenseNeurons->SelectedIndex = 2;
            else cboDenseNeurons->SelectedIndex = 1;
        }

        // Yardimci: Mevcut egitim/test/validasyon metriklerini kaydetmeden once m_cnn icine yaz
        void SyncMetricsToModel()
        {
            if (!m_cnn) return;
            m_cnn->savedAccuracy = (m_currentAccuracy > 0.0f) ? m_currentAccuracy : -1.0f;
            m_cnn->savedBestLoss = m_bestLoss;
            m_cnn->savedBestValAcc = m_bestValAcc;
            m_cnn->savedBestEpoch = m_bestEpoch;
            if (m_lossHistory) {
                m_cnn->savedLossHistory = *m_lossHistory;
            }
            if (m_valLossHistory) {
                m_cnn->savedValLossHistory = *m_valLossHistory;
            }
        }

        // Yardimci: Yuklenen modelin kayitli dogruluk ve kayip gecmisini arayuze yansit
        void RestoreLoadedModelMetrics(String^ modelPath)
        {
            if (!m_cnn) return;

            if (!m_cnn->savedLossHistory.empty()) {
                *m_lossHistory = m_cnn->savedLossHistory;
                m_lastLoss = m_lossHistory->back();
            } else {
                m_lossHistory->clear();
                m_lastLoss = 0.0f;
            }

            if (!m_cnn->savedValLossHistory.empty()) {
                *m_valLossHistory = m_cnn->savedValLossHistory;
                m_lastValLoss = m_valLossHistory->back();
            } else {
                m_valLossHistory->clear();
                m_lastValLoss = 0.0f;
            }

            m_bestValAcc = m_cnn->savedBestValAcc;
            m_bestEpoch = m_cnn->savedBestEpoch;

            if (m_cnn->savedBestLoss < 900.0f) {
                m_bestLoss = m_cnn->savedBestLoss;
            } else {
                m_bestLoss = 999.0f;
            }

            if (m_bestValAcc >= 0.0f) {
                lblCheck2->Text = String::Format(L"✅  En İyi Validasyon: %{0:F1} (Ep {1})", m_bestValAcc, m_bestEpoch);
            } else if (m_bestLoss < 900.0f) {
                lblCheck2->Text = String::Format(L"✅  En Düşük Kayıp: {0:F4}", m_bestLoss);
            } else {
                lblCheck2->Text = L"⚪  En Düşük Kayıp: --";
            }

            if (m_cnn->savedAccuracy >= 0.0f) {
                m_currentAccuracy = m_cnn->savedAccuracy;
                lblAccuracy->Text = String::Format(L"Doğruluk: %{0:F2}", m_currentAccuracy);
                lblCheck3->Text = String::Format(L"✅  Test Doğruluğu: %{0:F1}", m_currentAccuracy);
                lblResultsBannerText->Text = String::Format(
                    L"ℹ️  Kayıtlı model yüklendi (Test Doğruluğu: %{0:F2}). Doğrudan çizip tanıyabilirsiniz.",
                    m_currentAccuracy
                );
                LogMessage(String::Format(
                    L"Model yüklendi: '{0}' (Conv: {1}→{2}, Dense: {3}, Kayıtlı Doğruluk: %{4:F2}).",
                    modelPath, m_cnn->config.numFilters1, m_cnn->config.numFilters2,
                    m_cnn->config.denseNeurons, m_currentAccuracy
                ));
            } else {
                m_currentAccuracy = 0.0f;
                lblAccuracy->Text = L"Doğruluk: --%";
                lblCheck3->Text = L"⚪  Test Doğruluğu: --%";
                lblResultsBannerText->Text = L"ℹ️  Kayıtlı model yüklü. Doğrudan çizim yapıp tanıyabilirsiniz.";
                LogMessage(String::Format(
                    L"Model yüklendi: '{0}' (Conv: {1}→{2}, Dense: {3}).",
                    modelPath, m_cnn->config.numFilters1, m_cnn->config.numFilters2, m_cnn->config.denseNeurons
                ));
                LogMessage(L"Not: Bu dosya eski sürümde kaydedildiği için doğruluk kaydı içermiyor. Yeni eğitim yapıldığında doğruluk otomatik olarak dosyaya işlenir.");
            }

            lblCheck1->Text = L"✅  Kayıtlı Model Yüklendi!";
            lblModelStatus->Text = L"ℹ️ Kayıtlı model yüklü. Doğrudan çizim yapıp tanıyabilirsiniz.";

            picGauge->Invalidate();
            picLossGraph->Invalidate();
        }

        // Yardimci: Aktif modun kayitli model dosyasi varsa otomatik yukle
        bool TryAutoLoadModelForCurrentMode()
        {
            bool isLetter = (cboDatasetMode->SelectedIndex == 0);
            String^ modelPath = GetDefaultModelPath(isLetter);

            if (!System::IO::File::Exists(modelPath)) {
                return false;
            }

            if (m_cnn->LoadModel(ManagedToNative(modelPath))) {
                m_isModelReady = true;
                m_hasPredicted = false;
                SyncModelUiFromConfig();
                RestoreLoadedModelMetrics(modelPath);
                return true;
            }
            return false;
        }

        // Lock state management
        void ApplyLockState()
        {
            Color mutedBg = Color::FromArgb(51, 65, 85);

            // Egitim: veri seti yuklu olmalidir
            btnTrain->Enabled = m_isDataLoaded && !m_isTraining;
            btnTrain->BackColor = btnTrain->Enabled ? Color::FromArgb(16, 185, 129) : mutedBg;

            // Tani: model egitilmis veya dosyadan yuklenmis olmasi yeterlidir (veri seti sart degil!)
            btnPredict->Enabled = m_isModelReady && !m_isTraining;
            btnPredict->BackColor = btnPredict->Enabled ? Color::FromArgb(29, 78, 216) : mutedBg;

            // Feature Maps: en az bir tahmin yapilmis olmalidir
            btnFeatureMaps->Enabled = m_hasPredicted && m_isModelReady && !m_isTraining;
            btnFeatureMaps->BackColor = btnFeatureMaps->Enabled ? Color::FromArgb(124, 58, 237) : mutedBg;

            // Model kaydet / yukle
            btnSaveModel->Enabled = m_isModelReady && !m_isTraining;
            btnSaveModel->BackColor = btnSaveModel->Enabled ? Color::FromArgb(13, 148, 136) : mutedBg;

            btnLoadModel->Enabled = !m_isTraining;
            btnLoadModel->BackColor = btnLoadModel->Enabled ? Color::FromArgb(79, 70, 229) : mutedBg;

            btnLoadData->Enabled = !m_isTraining;
            btnLoadData->BackColor = btnLoadData->Enabled ? Color::FromArgb(37, 99, 235) : mutedBg;

            btnClear->Enabled = !m_isTraining;
            btnClear->BackColor = btnClear->Enabled ? Color::FromArgb(37, 99, 235) : mutedBg;

            cboDatasetMode->Enabled = !m_isTraining;
            numTrainPerClass->Enabled = !m_isTraining;
            numTestPerClass->Enabled = !m_isTraining;
            cboConvFilters->Enabled = !m_isTraining;
            cboPooling->Enabled = false;
            cboDenseNeurons->Enabled = !m_isTraining;
            numEpoch->Enabled = !m_isTraining;
            numEta->Enabled = !m_isTraining;
        }

        void Form1_FormClosing(Object^ sender, FormClosingEventArgs^ e)
        {
            // Egitim suruyorsa pencere kapanmadan once arka plan is parcacigini guvenle durdur
            if (m_isTraining && m_trainThread != nullptr) {
                m_stopRequested = true;
                m_trainThread->Join(1500);
            }
        }

        void InitializeComponent(void)
        {
            this->components = gcnew System::ComponentModel::Container();
            this->Text = L"CNN & Pooling ile MNIST (Rakam) ve EMNIST (Harf) Tanıma Sistemi";
            this->Size = System::Drawing::Size(1265, 775);
            this->StartPosition = FormStartPosition::CenterScreen;
            this->BackColor = Color::FromArgb(11, 17, 32); // Modern Dark Slate-900 background
            this->Font = gcnew System::Drawing::Font(L"Segoe UI", 9.0f);
            this->FormBorderStyle = System::Windows::Forms::FormBorderStyle::FixedSingle;
            this->MaximizeBox = false;

            // =========================================================================
            // 1. SOL PANEL (SIDEBAR)
            // =========================================================================
            pnlSidebar = gcnew Panel();
            pnlSidebar->Location = Point(14, 12);
            pnlSidebar->Size = System::Drawing::Size(240, 715);
            pnlSidebar->BackColor = Color::FromArgb(17, 24, 39); // Slate-800
            pnlSidebar->Paint += gcnew PaintEventHandler(this, &Form1::pnlCard_Paint);
            this->Controls->Add(pnlSidebar);

            // Brain / Neural Network Logo
            picLogo = gcnew PictureBox();
            picLogo->Location = Point(12, 12);
            picLogo->Size = System::Drawing::Size(216, 50);
            picLogo->BackColor = Color::Transparent;
            picLogo->Paint += gcnew PaintEventHandler(this, &Form1::picLogo_Paint);
            pnlSidebar->Controls->Add(picLogo);

            lblAppName = gcnew Label();
            lblAppName->Text = L"MNIST / EMNIST";
            lblAppName->Location = Point(12, 64);
            lblAppName->Size = System::Drawing::Size(216, 20);
            lblAppName->TextAlign = ContentAlignment::MiddleCenter;
            lblAppName->Font = gcnew System::Drawing::Font(L"Segoe UI", 11.5f, FontStyle::Bold);
            lblAppName->ForeColor = Color::FromArgb(248, 250, 252);
            pnlSidebar->Controls->Add(lblAppName);

            lblAppSub = gcnew Label();
            lblAppSub->Text = L"Tanıma Sistemi";
            lblAppSub->Location = Point(12, 85);
            lblAppSub->Size = System::Drawing::Size(216, 16);
            lblAppSub->TextAlign = ContentAlignment::MiddleCenter;
            lblAppSub->Font = gcnew System::Drawing::Font(L"Segoe UI", 8.5f);
            lblAppSub->ForeColor = Color::FromArgb(148, 163, 184);
            pnlSidebar->Controls->Add(lblAppSub);

            // Section 1: Veri Yönetimi
            lblSecDataset = gcnew Label();
            lblSecDataset->Text = L"📦  Veri Yönetimi";
            lblSecDataset->Location = Point(14, 106);
            lblSecDataset->AutoSize = true;
            lblSecDataset->Font = gcnew System::Drawing::Font(L"Segoe UI", 9.0f, FontStyle::Bold);
            lblSecDataset->ForeColor = Color::FromArgb(248, 250, 252);
            pnlSidebar->Controls->Add(lblSecDataset);

            lblDatasetMode = gcnew Label();
            lblDatasetMode->Text = L"Eğitim / Tanıma Modu:";
            lblDatasetMode->Location = Point(14, 126);
            lblDatasetMode->AutoSize = true;
            lblDatasetMode->Font = gcnew System::Drawing::Font(L"Segoe UI", 7.8f);
            lblDatasetMode->ForeColor = Color::FromArgb(148, 163, 184);
            pnlSidebar->Controls->Add(lblDatasetMode);

            cboDatasetMode = gcnew ComboBox();
            cboDatasetMode->DropDownStyle = ComboBoxStyle::DropDownList;
            cboDatasetMode->Items->AddRange(gcnew cli::array<System::Object^>{
                L"EMNIST Harf (A - Z, 26 Sınıf)",
                L"MNIST Rakam (0 - 9, 10 Sınıf)"
            });
            cboDatasetMode->Location = Point(14, 143);
            cboDatasetMode->Size = System::Drawing::Size(212, 23);
            cboDatasetMode->BackColor = Color::FromArgb(30, 41, 59);
            cboDatasetMode->ForeColor = Color::White;
            cboDatasetMode->FlatStyle = FlatStyle::Flat;
            cboDatasetMode->SelectedIndexChanged += gcnew EventHandler(this, &Form1::cboDatasetMode_SelectedIndexChanged);
            pnlSidebar->Controls->Add(cboDatasetMode);

            lblTrainPerClass = gcnew Label();
            lblTrainPerClass->Text = L"Train: sınıf başına";
            lblTrainPerClass->Location = Point(14, 171);
            lblTrainPerClass->AutoSize = true;
            lblTrainPerClass->Font = gcnew System::Drawing::Font(L"Segoe UI", 7.6f);
            lblTrainPerClass->ForeColor = Color::FromArgb(148, 163, 184);
            pnlSidebar->Controls->Add(lblTrainPerClass);

            lblTestPerClass = gcnew Label();
            lblTestPerClass->Text = L"Test: sınıf başına";
            lblTestPerClass->Location = Point(124, 171);
            lblTestPerClass->AutoSize = true;
            lblTestPerClass->Font = gcnew System::Drawing::Font(L"Segoe UI", 7.6f);
            lblTestPerClass->ForeColor = Color::FromArgb(148, 163, 184);
            pnlSidebar->Controls->Add(lblTestPerClass);

            numTrainPerClass = gcnew NumericUpDown();
            numTrainPerClass->Location = Point(14, 188);
            numTrainPerClass->Size = System::Drawing::Size(102, 23);
            numTrainPerClass->Minimum = 10;
            numTrainPerClass->Maximum = 6000;
            numTrainPerClass->Increment = 100;
            numTrainPerClass->Value = 1000;
            numTrainPerClass->BackColor = Color::FromArgb(30, 41, 59);
            numTrainPerClass->ForeColor = Color::White;
            pnlSidebar->Controls->Add(numTrainPerClass);

            numTestPerClass = gcnew NumericUpDown();
            numTestPerClass->Location = Point(124, 188);
            numTestPerClass->Size = System::Drawing::Size(102, 23);
            numTestPerClass->Minimum = 10;
            numTestPerClass->Maximum = 1000;
            numTestPerClass->Increment = 50;
            numTestPerClass->Value = 1000;
            numTestPerClass->BackColor = Color::FromArgb(30, 41, 59);
            numTestPerClass->ForeColor = Color::White;
            pnlSidebar->Controls->Add(numTestPerClass);

            btnLoadData = gcnew Button();
            btnLoadData->Text = L"▶  Veri Setini Yükle";
            btnLoadData->Location = Point(14, 217);
            btnLoadData->Size = System::Drawing::Size(212, 32);
            btnLoadData->BackColor = Color::FromArgb(37, 99, 235);
            btnLoadData->ForeColor = Color::White;
            btnLoadData->FlatStyle = FlatStyle::Flat;
            btnLoadData->FlatAppearance->BorderSize = 0;
            btnLoadData->Font = gcnew System::Drawing::Font(L"Segoe UI", 8.8f, FontStyle::Bold);
            btnLoadData->Cursor = Cursors::Hand;
            btnLoadData->Click += gcnew EventHandler(this, &Form1::btnLoadData_Click);
            pnlSidebar->Controls->Add(btnLoadData);

            lblTrainCount = gcnew Label();
            lblTrainCount->Text = L"Eğitim Verisi: 0 örnek";
            lblTrainCount->Location = Point(14, 253);
            lblTrainCount->AutoSize = true;
            lblTrainCount->Font = gcnew System::Drawing::Font(L"Segoe UI", 7.8f);
            lblTrainCount->ForeColor = Color::FromArgb(203, 213, 225);
            pnlSidebar->Controls->Add(lblTrainCount);

            lblTestCount = gcnew Label();
            lblTestCount->Text = L"Test Verisi: 0 örnek";
            lblTestCount->Location = Point(14, 269);
            lblTestCount->AutoSize = true;
            lblTestCount->Font = gcnew System::Drawing::Font(L"Segoe UI", 7.8f);
            lblTestCount->ForeColor = Color::FromArgb(203, 213, 225);
            pnlSidebar->Controls->Add(lblTestCount);

            lblActiveMode = gcnew Label();
            lblActiveMode->Text = L"🟢 Aktif: 26 Sınıf (A-Z Harf)";
            lblActiveMode->Location = Point(14, 286);
            lblActiveMode->AutoSize = true;
            lblActiveMode->Font = gcnew System::Drawing::Font(L"Segoe UI", 7.8f, FontStyle::Bold);
            lblActiveMode->ForeColor = Color::FromArgb(16, 185, 129);
            pnlSidebar->Controls->Add(lblActiveMode);

            // Section 2: CNN Pooling Modeli
            lblSecModel = gcnew Label();
            lblSecModel->Text = L"⚙️  CNN Pooling Modeli";
            lblSecModel->Location = Point(14, 309);
            lblSecModel->AutoSize = true;
            lblSecModel->Font = gcnew System::Drawing::Font(L"Segoe UI", 9.0f, FontStyle::Bold);
            lblSecModel->ForeColor = Color::FromArgb(248, 250, 252);
            pnlSidebar->Controls->Add(lblSecModel);

            lblConvFilters = gcnew Label();
            lblConvFilters->Text = L"Conv Filtreleri:";
            lblConvFilters->Location = Point(14, 329);
            lblConvFilters->AutoSize = true;
            lblConvFilters->Font = gcnew System::Drawing::Font(L"Segoe UI", 7.6f);
            lblConvFilters->ForeColor = Color::FromArgb(148, 163, 184);
            pnlSidebar->Controls->Add(lblConvFilters);

            lblPooling = gcnew Label();
            lblPooling->Text = L"Pooling (Sabit):";
            lblPooling->Location = Point(124, 329);
            lblPooling->AutoSize = true;
            lblPooling->Font = gcnew System::Drawing::Font(L"Segoe UI", 7.6f);
            lblPooling->ForeColor = Color::FromArgb(148, 163, 184);
            pnlSidebar->Controls->Add(lblPooling);

            cboConvFilters = gcnew ComboBox();
            cboConvFilters->DropDownStyle = ComboBoxStyle::DropDownList;
            cboConvFilters->Items->AddRange(gcnew cli::array<System::Object^>{ L"8 → 16 Filtre", L"16 → 32 Filtre", L"32 → 32 Filtre" });
            cboConvFilters->Location = Point(14, 345);
            cboConvFilters->Size = System::Drawing::Size(104, 23);
            cboConvFilters->BackColor = Color::FromArgb(30, 41, 59);
            cboConvFilters->ForeColor = Color::White;
            cboConvFilters->FlatStyle = FlatStyle::Flat;
            pnlSidebar->Controls->Add(cboConvFilters);

            cboPooling = gcnew ComboBox();
            cboPooling->DropDownStyle = ComboBoxStyle::DropDownList;
            cboPooling->Items->AddRange(gcnew cli::array<System::Object^>{ L"Max 2x2 (x2)" });
            cboPooling->Location = Point(124, 345);
            cboPooling->Size = System::Drawing::Size(102, 23);
            cboPooling->BackColor = Color::FromArgb(30, 41, 59);
            cboPooling->ForeColor = Color::FromArgb(148, 163, 184);
            cboPooling->FlatStyle = FlatStyle::Flat;
            cboPooling->Enabled = false;
            pnlSidebar->Controls->Add(cboPooling);

            lblDenseNeurons = gcnew Label();
            lblDenseNeurons->Text = L"Tam Bağlantılı (Dense) Nöron:";
            lblDenseNeurons->Location = Point(14, 372);
            lblDenseNeurons->AutoSize = true;
            lblDenseNeurons->Font = gcnew System::Drawing::Font(L"Segoe UI", 7.6f);
            lblDenseNeurons->ForeColor = Color::FromArgb(148, 163, 184);
            pnlSidebar->Controls->Add(lblDenseNeurons);

            cboDenseNeurons = gcnew ComboBox();
            cboDenseNeurons->DropDownStyle = ComboBoxStyle::DropDownList;
            cboDenseNeurons->Items->AddRange(gcnew cli::array<System::Object^>{ L"64 Nöron", L"128 Nöron", L"256 Nöron" });
            cboDenseNeurons->Location = Point(14, 388);
            cboDenseNeurons->Size = System::Drawing::Size(212, 23);
            cboDenseNeurons->BackColor = Color::FromArgb(30, 41, 59);
            cboDenseNeurons->ForeColor = Color::White;
            cboDenseNeurons->FlatStyle = FlatStyle::Flat;
            pnlSidebar->Controls->Add(cboDenseNeurons);

            lblEpoch = gcnew Label();
            lblEpoch->Text = L"Epoch:";
            lblEpoch->Location = Point(14, 415);
            lblEpoch->AutoSize = true;
            lblEpoch->Font = gcnew System::Drawing::Font(L"Segoe UI", 7.6f);
            lblEpoch->ForeColor = Color::FromArgb(148, 163, 184);
            pnlSidebar->Controls->Add(lblEpoch);

            lblEta = gcnew Label();
            lblEta->Text = L"Öğrenme Hızı (eta):";
            lblEta->Location = Point(122, 415);
            lblEta->AutoSize = true;
            lblEta->Font = gcnew System::Drawing::Font(L"Segoe UI", 7.6f);
            lblEta->ForeColor = Color::FromArgb(148, 163, 184);
            pnlSidebar->Controls->Add(lblEta);

            numEpoch = gcnew NumericUpDown();
            numEpoch->Location = Point(14, 431);
            numEpoch->Size = System::Drawing::Size(100, 23);
            numEpoch->Minimum = 1;
            numEpoch->Maximum = 500;
            numEpoch->Value = 10;
            numEpoch->BackColor = Color::FromArgb(30, 41, 59);
            numEpoch->ForeColor = Color::White;
            pnlSidebar->Controls->Add(numEpoch);

            numEta = gcnew NumericUpDown();
            numEta->Location = Point(122, 431);
            numEta->Size = System::Drawing::Size(104, 23);
            numEta->DecimalPlaces = 4;
            numEta->Increment = Decimal(0.0050);
            numEta->Minimum = Decimal(0.0001);
            numEta->Maximum = Decimal(1.0);
            numEta->Value = Decimal(0.0500);
            numEta->BackColor = Color::FromArgb(30, 41, 59);
            numEta->ForeColor = Color::White;
            pnlSidebar->Controls->Add(numEta);

            btnTrain = gcnew Button();
            btnTrain->Text = L"🚀  Eğitimi Başlat";
            btnTrain->Location = Point(14, 468);
            btnTrain->Size = System::Drawing::Size(212, 36);
            btnTrain->BackColor = Color::FromArgb(16, 185, 129);
            btnTrain->ForeColor = Color::White;
            btnTrain->FlatStyle = FlatStyle::Flat;
            btnTrain->FlatAppearance->BorderSize = 0;
            btnTrain->Font = gcnew System::Drawing::Font(L"Segoe UI", 9.0f, FontStyle::Bold);
            btnTrain->Cursor = Cursors::Hand;
            btnTrain->Click += gcnew EventHandler(this, &Form1::btnTrain_Click);
            pnlSidebar->Controls->Add(btnTrain);

            btnSaveModel = gcnew Button();
            btnSaveModel->Text = L"💾 Modeli Kaydet";
            btnSaveModel->Location = Point(14, 512);
            btnSaveModel->Size = System::Drawing::Size(103, 32);
            btnSaveModel->BackColor = Color::FromArgb(13, 148, 136);
            btnSaveModel->ForeColor = Color::White;
            btnSaveModel->FlatStyle = FlatStyle::Flat;
            btnSaveModel->FlatAppearance->BorderSize = 0;
            btnSaveModel->Font = gcnew System::Drawing::Font(L"Segoe UI", 7.8f, FontStyle::Bold);
            btnSaveModel->Cursor = Cursors::Hand;
            btnSaveModel->Click += gcnew EventHandler(this, &Form1::btnSaveModel_Click);
            pnlSidebar->Controls->Add(btnSaveModel);

            btnLoadModel = gcnew Button();
            btnLoadModel->Text = L"📂 Modeli Yükle";
            btnLoadModel->Location = Point(123, 512);
            btnLoadModel->Size = System::Drawing::Size(103, 32);
            btnLoadModel->BackColor = Color::FromArgb(79, 70, 229);
            btnLoadModel->ForeColor = Color::White;
            btnLoadModel->FlatStyle = FlatStyle::Flat;
            btnLoadModel->FlatAppearance->BorderSize = 0;
            btnLoadModel->Font = gcnew System::Drawing::Font(L"Segoe UI", 7.8f, FontStyle::Bold);
            btnLoadModel->Cursor = Cursors::Hand;
            btnLoadModel->Click += gcnew EventHandler(this, &Form1::btnLoadModel_Click);
            pnlSidebar->Controls->Add(btnLoadModel);

            // Section 3: Model Durumu ve Doğruluk
            lblSecTest = gcnew Label();
            lblSecTest->Text = L"📊  Model Durumu ve Doğruluk";
            lblSecTest->Location = Point(14, 560);
            lblSecTest->AutoSize = true;
            lblSecTest->Font = gcnew System::Drawing::Font(L"Segoe UI", 9.0f, FontStyle::Bold);
            lblSecTest->ForeColor = Color::FromArgb(248, 250, 252);
            pnlSidebar->Controls->Add(lblSecTest);

            lblAccuracy = gcnew Label();
            lblAccuracy->Text = L"Doğruluk: --%";
            lblAccuracy->Location = Point(14, 586);
            lblAccuracy->AutoSize = true;
            lblAccuracy->Font = gcnew System::Drawing::Font(L"Segoe UI", 12.0f, FontStyle::Bold);
            lblAccuracy->ForeColor = Color::FromArgb(16, 185, 129);
            pnlSidebar->Controls->Add(lblAccuracy);

            lblModelStatus = gcnew Label();
            lblModelStatus->Text = L"ℹ️ Lütfen önce 'Veri Setini Yükle' veya 'Modeli Yükle' butonuna tıklayınız.";
            lblModelStatus->Location = Point(14, 616);
            lblModelStatus->Size = System::Drawing::Size(212, 84);
            lblModelStatus->Font = gcnew System::Drawing::Font(L"Segoe UI", 8.0f);
            lblModelStatus->ForeColor = Color::FromArgb(148, 163, 184);
            pnlSidebar->Controls->Add(lblModelStatus);

            // =========================================================================
            // 2. ORTA ÜST PANEL (ÇİZ VE TANI KARTI)
            // =========================================================================
            pnlDrawCard = gcnew Panel();
            pnlDrawCard->Location = Point(266, 12);
            pnlDrawCard->Size = System::Drawing::Size(330, 445);
            pnlDrawCard->BackColor = Color::FromArgb(17, 24, 39);
            pnlDrawCard->Paint += gcnew PaintEventHandler(this, &Form1::pnlCard_Paint);
            this->Controls->Add(pnlDrawCard);

            lblDrawTitle = gcnew Label();
            lblDrawTitle->Text = L"🖼️  Harf Çiz ve Tanı";
            lblDrawTitle->Location = Point(16, 14);
            lblDrawTitle->AutoSize = true;
            lblDrawTitle->Font = gcnew System::Drawing::Font(L"Segoe UI", 9.5f, FontStyle::Bold);
            lblDrawTitle->ForeColor = Color::FromArgb(248, 250, 252);
            pnlDrawCard->Controls->Add(lblDrawTitle);

            picCanvas = gcnew PictureBox();
            picCanvas->Location = Point(20, 40);
            picCanvas->Size = System::Drawing::Size(288, 250);
            picCanvas->BackColor = Color::White;
            picCanvas->BorderStyle = BorderStyle::None;
            picCanvas->Cursor = Cursors::Cross;
            picCanvas->MouseDown += gcnew MouseEventHandler(this, &Form1::picCanvas_MouseDown);
            picCanvas->MouseMove += gcnew MouseEventHandler(this, &Form1::picCanvas_MouseMove);
            picCanvas->MouseUp += gcnew MouseEventHandler(this, &Form1::picCanvas_MouseUp);
            picCanvas->Paint += gcnew PaintEventHandler(this, &Form1::picCanvas_Paint);
            pnlDrawCard->Controls->Add(picCanvas);

            btnClear = gcnew Button();
            btnClear->Text = L"🧹  Temizle";
            btnClear->Location = Point(20, 300);
            btnClear->Size = System::Drawing::Size(138, 36);
            btnClear->BackColor = Color::FromArgb(37, 99, 235); // Blue
            btnClear->ForeColor = Color::White;
            btnClear->FlatStyle = FlatStyle::Flat;
            btnClear->FlatAppearance->BorderSize = 0;
            btnClear->Font = gcnew System::Drawing::Font(L"Segoe UI", 9.0f, FontStyle::Bold);
            btnClear->Cursor = Cursors::Hand;
            btnClear->Click += gcnew EventHandler(this, &Form1::btnClear_Click);
            pnlDrawCard->Controls->Add(btnClear);

            btnPredict = gcnew Button();
            btnPredict->Text = L"🖼️  Tanı";
            btnPredict->Location = Point(170, 300);
            btnPredict->Size = System::Drawing::Size(138, 36);
            btnPredict->BackColor = Color::FromArgb(29, 78, 216); // Deep Royal Blue
            btnPredict->ForeColor = Color::White;
            btnPredict->FlatStyle = FlatStyle::Flat;
            btnPredict->FlatAppearance->BorderSize = 0;
            btnPredict->Font = gcnew System::Drawing::Font(L"Segoe UI", 9.0f, FontStyle::Bold);
            btnPredict->Cursor = Cursors::Hand;
            btnPredict->Click += gcnew EventHandler(this, &Form1::btnPredict_Click);
            pnlDrawCard->Controls->Add(btnPredict);

            btnFeatureMaps = gcnew Button();
            btnFeatureMaps->Text = L"🔮  Öznitelik Haritaları (Feature Maps)";
            btnFeatureMaps->Location = Point(20, 342);
            btnFeatureMaps->Size = System::Drawing::Size(288, 30);
            btnFeatureMaps->BackColor = Color::FromArgb(124, 58, 237); // Rich Violet
            btnFeatureMaps->ForeColor = Color::White;
            btnFeatureMaps->FlatStyle = FlatStyle::Flat;
            btnFeatureMaps->FlatAppearance->BorderSize = 0;
            btnFeatureMaps->Font = gcnew System::Drawing::Font(L"Segoe UI", 8.5f, FontStyle::Bold);
            btnFeatureMaps->Cursor = Cursors::Hand;
            btnFeatureMaps->Click += gcnew EventHandler(this, &Form1::btnFeatureMaps_Click);
            pnlDrawCard->Controls->Add(btnFeatureMaps);

            lblConfidence = gcnew Label();
            lblConfidence->Text = L"Güven:  -- %";
            lblConfidence->Location = Point(20, 385);
            lblConfidence->Size = System::Drawing::Size(190, 48);
            lblConfidence->Font = gcnew System::Drawing::Font(L"Segoe UI", 12.0f, FontStyle::Bold);
            lblConfidence->ForeColor = Color::FromArgb(248, 250, 252);
            pnlDrawCard->Controls->Add(lblConfidence);

            picSmallInput = gcnew PictureBox();
            picSmallInput->Location = Point(254, 376);
            picSmallInput->Size = System::Drawing::Size(50, 50);
            picSmallInput->BackColor = Color::FromArgb(10, 15, 26);
            picSmallInput->BorderStyle = BorderStyle::FixedSingle;
            picSmallInput->SizeMode = PictureBoxSizeMode::StretchImage;
            pnlDrawCard->Controls->Add(picSmallInput);

            lblSmallInput = gcnew Label();
            lblSmallInput->Text = L"28x28 Giriş";
            lblSmallInput->Location = Point(246, 427);
            lblSmallInput->Size = System::Drawing::Size(66, 15);
            lblSmallInput->TextAlign = ContentAlignment::MiddleCenter;
            lblSmallInput->Font = gcnew System::Drawing::Font(L"Segoe UI", 7.2f);
            lblSmallInput->ForeColor = Color::FromArgb(148, 163, 184);
            pnlDrawCard->Controls->Add(lblSmallInput);

            // =========================================================================
            // 3. ORTA ALT PANEL (LOG KARTI)
            // =========================================================================
            pnlLogCard = gcnew Panel();
            pnlLogCard->Location = Point(266, 467);
            pnlLogCard->Size = System::Drawing::Size(330, 260);
            pnlLogCard->BackColor = Color::FromArgb(17, 24, 39);
            pnlLogCard->Paint += gcnew PaintEventHandler(this, &Form1::pnlCard_Paint);
            this->Controls->Add(pnlLogCard);

            lblLogTitle = gcnew Label();
            lblLogTitle->Text = L">_  Eğitim Süreci (Log)";
            lblLogTitle->Location = Point(16, 12);
            lblLogTitle->AutoSize = true;
            lblLogTitle->Font = gcnew System::Drawing::Font(L"Consolas", 9.5f, FontStyle::Bold);
            lblLogTitle->ForeColor = Color::FromArgb(248, 250, 252);
            pnlLogCard->Controls->Add(lblLogTitle);

            txtLog = gcnew TextBox();
            txtLog->Location = Point(14, 36);
            txtLog->Size = System::Drawing::Size(302, 210);
            txtLog->Multiline = true;
            txtLog->ReadOnly = true;
            txtLog->ScrollBars = ScrollBars::Vertical;
            txtLog->BackColor = Color::FromArgb(8, 12, 20); // Dark terminal
            txtLog->ForeColor = Color::FromArgb(226, 232, 240);
            txtLog->Font = gcnew System::Drawing::Font(L"Consolas", 8.2f);
            txtLog->BorderStyle = BorderStyle::None;
            pnlLogCard->Controls->Add(txtLog);

            // =========================================================================
            // 4. SAĞ ÜST PANEL (LOSS GRAFİK KARTI)
            // =========================================================================
            pnlLossCard = gcnew Panel();
            pnlLossCard->Location = Point(608, 12);
            pnlLossCard->Size = System::Drawing::Size(635, 445);
            pnlLossCard->BackColor = Color::FromArgb(17, 24, 39);
            pnlLossCard->Paint += gcnew PaintEventHandler(this, &Form1::pnlCard_Paint);
            this->Controls->Add(pnlLossCard);

            lblLossTitle = gcnew Label();
            lblLossTitle->Text = L"📈  Eğitim (Train) ve Doğrulama (Val) Kayıp Grafiği";
            lblLossTitle->Location = Point(16, 14);
            lblLossTitle->AutoSize = true;
            lblLossTitle->Font = gcnew System::Drawing::Font(L"Segoe UI", 9.5f, FontStyle::Bold);
            lblLossTitle->ForeColor = Color::FromArgb(248, 250, 252);
            pnlLossCard->Controls->Add(lblLossTitle);

            picLossGraph = gcnew PictureBox();
            picLossGraph->Location = Point(14, 40);
            picLossGraph->Size = System::Drawing::Size(607, 390);
            picLossGraph->BackColor = Color::Transparent;
            picLossGraph->Paint += gcnew PaintEventHandler(this, &Form1::picLossGraph_Paint);
            pnlLossCard->Controls->Add(picLossGraph);

            // =========================================================================
            // 5. SAĞ ALT PANEL (SONUÇLAR / DOĞRULUK KARTI)
            // =========================================================================
            pnlResultsCard = gcnew Panel();
            pnlResultsCard->Location = Point(608, 467);
            pnlResultsCard->Size = System::Drawing::Size(635, 260);
            pnlResultsCard->BackColor = Color::FromArgb(17, 24, 39);
            pnlResultsCard->Paint += gcnew PaintEventHandler(this, &Form1::pnlCard_Paint);
            this->Controls->Add(pnlResultsCard);

            lblResultsTitle = gcnew Label();
            lblResultsTitle->Text = L"🏆  Sonuçlar / Doğruluk";
            lblResultsTitle->Location = Point(16, 12);
            lblResultsTitle->AutoSize = true;
            lblResultsTitle->Font = gcnew System::Drawing::Font(L"Segoe UI", 9.5f, FontStyle::Bold);
            lblResultsTitle->ForeColor = Color::FromArgb(248, 250, 252);
            pnlResultsCard->Controls->Add(lblResultsTitle);

            btnToggleView = gcnew Button();
            btnToggleView->Text = L"📊  Histogramı Göster";
            btnToggleView->Location = Point(480, 10);
            btnToggleView->Size = System::Drawing::Size(140, 26);
            btnToggleView->BackColor = Color::FromArgb(30, 41, 59);
            btnToggleView->ForeColor = Color::FromArgb(203, 213, 225);
            btnToggleView->FlatStyle = FlatStyle::Flat;
            btnToggleView->FlatAppearance->BorderSize = 0;
            btnToggleView->Font = gcnew System::Drawing::Font(L"Segoe UI", 8.0f);
            btnToggleView->Cursor = Cursors::Hand;
            btnToggleView->Click += gcnew EventHandler(this, &Form1::btnToggleView_Click);
            pnlResultsCard->Controls->Add(btnToggleView);

            // Donut Gauge PictureBox
            picGauge = gcnew PictureBox();
            picGauge->Location = Point(30, 48);
            picGauge->Size = System::Drawing::Size(130, 130);
            picGauge->BackColor = Color::Transparent;
            picGauge->Paint += gcnew PaintEventHandler(this, &Form1::picGauge_Paint);
            pnlResultsCard->Controls->Add(picGauge);

            // Checklist labels
            lblCheck1 = gcnew Label();
            lblCheck1->Text = L"⏳  Eğitim Bekleniyor";
            lblCheck1->Location = Point(190, 60);
            lblCheck1->AutoSize = true;
            lblCheck1->Font = gcnew System::Drawing::Font(L"Segoe UI", 9.5f, FontStyle::Bold);
            lblCheck1->ForeColor = Color::FromArgb(248, 250, 252);
            pnlResultsCard->Controls->Add(lblCheck1);

            lblCheck2 = gcnew Label();
            lblCheck2->Text = L"⚪  En Düşük Kayıp: --";
            lblCheck2->Location = Point(190, 95);
            lblCheck2->AutoSize = true;
            lblCheck2->Font = gcnew System::Drawing::Font(L"Segoe UI", 9.0f);
            lblCheck2->ForeColor = Color::FromArgb(203, 213, 225);
            pnlResultsCard->Controls->Add(lblCheck2);

            lblCheck3 = gcnew Label();
            lblCheck3->Text = L"⚪  Test Doğruluğu: --%";
            lblCheck3->Location = Point(190, 130);
            lblCheck3->AutoSize = true;
            lblCheck3->Font = gcnew System::Drawing::Font(L"Segoe UI", 9.0f);
            lblCheck3->ForeColor = Color::FromArgb(203, 213, 225);
            pnlResultsCard->Controls->Add(lblCheck3);

            // Bottom Info Banner
            pnlResultsBanner = gcnew Panel();
            pnlResultsBanner->Location = Point(20, 195);
            pnlResultsBanner->Size = System::Drawing::Size(595, 48);
            pnlResultsBanner->BackColor = Color::FromArgb(15, 30, 60);
            pnlResultsBanner->Paint += gcnew PaintEventHandler(this, &Form1::pnlResultsBanner_Paint);
            pnlResultsCard->Controls->Add(pnlResultsBanner);

            lblResultsBannerText = gcnew Label();
            lblResultsBannerText->Text = L"ℹ️  Model henüz eğitilmedi. Soldaki panelden 'Eğitimi Başlat' butonuna tıklayınız.";
            lblResultsBannerText->Location = Point(12, 14);
            lblResultsBannerText->AutoSize = true;
            lblResultsBannerText->Font = gcnew System::Drawing::Font(L"Segoe UI", 8.5f);
            lblResultsBannerText->ForeColor = Color::FromArgb(147, 197, 253); // Light Blue-300
            pnlResultsBanner->Controls->Add(lblResultsBannerText);

            // Alternate view: Histogram
            picHistogram = gcnew PictureBox();
            picHistogram->Location = Point(14, 42);
            picHistogram->Size = System::Drawing::Size(607, 205);
            picHistogram->BackColor = Color::Transparent;
            picHistogram->Visible = false;
            picHistogram->Paint += gcnew PaintEventHandler(this, &Form1::picHistogram_Paint);
            pnlResultsCard->Controls->Add(picHistogram);
        }

        // ================= CUSTOM PAINTING & GRAPHICS =================

        void pnlCard_Paint(Object^ sender, PaintEventArgs^ e)
        {
            Panel^ pnl = safe_cast<Panel^>(sender);
            Graphics^ g = e->Graphics;
            g->SmoothingMode = SmoothingMode::AntiAlias;

            // Draw crisp subtle border around each dark card
            Pen^ p = gcnew Pen(Color::FromArgb(37, 49, 73), 1.0f);
            g->DrawRectangle(p, 0, 0, pnl->Width - 1, pnl->Height - 1);
            delete p;
        }

        void pnlResultsBanner_Paint(Object^ sender, PaintEventArgs^ e)
        {
            Panel^ pnl = safe_cast<Panel^>(sender);
            Graphics^ g = e->Graphics;
            Pen^ p = gcnew Pen(Color::FromArgb(37, 99, 235), 1.0f);
            g->DrawRectangle(p, 0, 0, pnl->Width - 1, pnl->Height - 1);
            delete p;
        }

        void picLogo_Paint(Object^ sender, PaintEventArgs^ e)
        {
            Graphics^ g = e->Graphics;
            g->SmoothingMode = SmoothingMode::AntiAlias;

            // Draw stylish high-tech neural network icon
            int cx = picLogo->Width / 2;
            int cy = 25;

            Pen^ wirePen = gcnew Pen(Color::FromArgb(56, 189, 248), 1.5f); // Cyan
            Brush^ nodeBrush = gcnew SolidBrush(Color::FromArgb(14, 165, 233));
            Brush^ centerBrush = gcnew SolidBrush(Color::FromArgb(248, 250, 252));

            // Hexagonal neural cluster
            PointF p0(cx, cy - 14);
            PointF p1(cx + 14, cy - 7);
            PointF p2(cx + 14, cy + 8);
            PointF p3(cx, cy + 15);
            PointF p4(cx - 14, cy + 8);
            PointF p5(cx - 14, cy - 7);
            PointF cP(cx, cy);

            g->DrawLine(wirePen, p0, p1);
            g->DrawLine(wirePen, p1, p2);
            g->DrawLine(wirePen, p2, p3);
            g->DrawLine(wirePen, p3, p4);
            g->DrawLine(wirePen, p4, p5);
            g->DrawLine(wirePen, p5, p0);

            g->DrawLine(wirePen, p0, cP);
            g->DrawLine(wirePen, p2, cP);
            g->DrawLine(wirePen, p4, cP);

            cli::array<PointF>^ nodes = gcnew cli::array<PointF>{ p0, p1, p2, p3, p4, p5 };
            for each (PointF pt in nodes) {
                g->FillEllipse(nodeBrush, pt.X - 3.5f, pt.Y - 3.5f, 7.0f, 7.0f);
            }
            g->FillEllipse(centerBrush, cP.X - 4.5f, cP.Y - 4.5f, 9.0f, 9.0f);

            delete wirePen; delete nodeBrush; delete centerBrush;
        }

        // Circular Gauge (Donut Chart)
        void picGauge_Paint(Object^ sender, PaintEventArgs^ e)
        {
            Graphics^ g = e->Graphics;
            g->SmoothingMode = SmoothingMode::AntiAlias;

            int w = picGauge->Width;
            int h = picGauge->Height;
            float pad = 12.0f;
            RectangleF rect(pad, pad, w - pad * 2, h - pad * 2);

            // Dark background track
            Pen^ trackPen = gcnew Pen(Color::FromArgb(30, 41, 59), 9.0f);
            g->DrawEllipse(trackPen, rect);
            delete trackPen;

            // Emerald green arc
            if (m_isModelReady && m_currentAccuracy > 0.0f) {
                Pen^ progPen = gcnew Pen(Color::FromArgb(16, 185, 129), 9.0f);
                progPen->StartCap = LineCap::Round;
                progPen->EndCap = LineCap::Round;
                float sweepAngle = (m_currentAccuracy / 100.0f) * 360.0f;
                g->DrawArc(progPen, rect, -90.0f, sweepAngle);
                delete progPen;
            }

            // Center text
            StringFormat^ sf = gcnew StringFormat();
            sf->Alignment = StringAlignment::Center;
            sf->LineAlignment = StringAlignment::Center;

            if (m_isModelReady && m_currentAccuracy > 0.0f) {
                System::Drawing::Font^ fNum = gcnew System::Drawing::Font(L"Segoe UI", 14.0f, FontStyle::Bold);
                Brush^ brNum = gcnew SolidBrush(Color::White);
                g->DrawString(String::Format(L"{0:F1}%", m_currentAccuracy), fNum, brNum, (float)(w / 2), (float)(h / 2 - 8), sf);
                delete fNum; delete brNum;

                System::Drawing::Font^ fSub = gcnew System::Drawing::Font(L"Segoe UI", 8.0f);
                Brush^ brSub = gcnew SolidBrush(Color::FromArgb(148, 163, 184));
                g->DrawString(L"Doğruluk", fSub, brSub, (float)(w / 2), (float)(h / 2 + 12), sf);
                delete fSub; delete brSub;
            } else {
                System::Drawing::Font^ fNum = gcnew System::Drawing::Font(L"Segoe UI", 13.0f, FontStyle::Bold);
                Brush^ brNum = gcnew SolidBrush(Color::FromArgb(100, 116, 139));
                g->DrawString(L"-- %", fNum, brNum, (float)(w / 2), (float)(h / 2 - 6), sf);
                delete fNum; delete brNum;

                System::Drawing::Font^ fSub = gcnew System::Drawing::Font(L"Segoe UI", 7.5f);
                Brush^ brSub = gcnew SolidBrush(Color::FromArgb(100, 116, 139));
                g->DrawString(L"Bekleniyor", fSub, brSub, (float)(w / 2), (float)(h / 2 + 12), sf);
                delete fSub; delete brSub;
            }
            delete sf;
        }

        void btnToggleView_Click(Object^ sender, EventArgs^ e)
        {
            m_showHistogram = !m_showHistogram;
            if (m_showHistogram) {
                btnToggleView->Text = L"🏆  Sonuçları Göster";
                picGauge->Visible = false;
                lblCheck1->Visible = false;
                lblCheck2->Visible = false;
                lblCheck3->Visible = false;
                pnlResultsBanner->Visible = false;
                picHistogram->Visible = true;
                picHistogram->Invalidate();
            } else {
                btnToggleView->Text = L"📊  Histogramı Göster";
                picHistogram->Visible = false;
                picGauge->Visible = true;
                lblCheck1->Visible = true;
                lblCheck2->Visible = true;
                lblCheck3->Visible = true;
                pnlResultsBanner->Visible = true;
                picGauge->Invalidate();
            }
        }

        // ================= LOSS GRAPH (TRAIN + VALIDATION) =================
        void picLossGraph_Paint(Object^ sender, PaintEventArgs^ e)
        {
            Graphics^ g = e->Graphics;
            g->SmoothingMode = SmoothingMode::AntiAlias;
            int w = picLossGraph->Width;
            int h = picLossGraph->Height;

            // Ust bilgi rozetleri: Train (pembe-kirmizi), Val (turkuaz), En Iyi Val / En Dusuk (yesil)
            System::Drawing::Font^ badgeFont = gcnew System::Drawing::Font(L"Segoe UI", 8.0f, FontStyle::Bold);
            Brush^ textBrush = gcnew SolidBrush(Color::White);

            int badgeY = 6;
            int trainBadgeX = 55;
            int valBadgeX = 215;
            int bestBadgeX = 395;

            // Train Badge
            String^ trainLossStr = (m_lastLoss > 0.0f) ? String::Format(L"Train: {0:F4}", m_lastLoss) : L"Train: --";
            Brush^ redDot = gcnew SolidBrush(Color::FromArgb(244, 63, 94));
            g->FillEllipse(redDot, (float)trainBadgeX, (float)(badgeY + 4), 7.0f, 7.0f);
            g->DrawString(trainLossStr, badgeFont, textBrush, (float)(trainBadgeX + 11), (float)badgeY);
            delete redDot;

            // Validation Badge
            String^ valLossStr = (m_lastValLoss > 0.0f) ? String::Format(L"Val: {0:F4}", m_lastValLoss) : L"Val: --";
            Brush^ cyanDot = gcnew SolidBrush(Color::FromArgb(56, 189, 248));
            g->FillEllipse(cyanDot, (float)valBadgeX, (float)(badgeY + 4), 7.0f, 7.0f);
            g->DrawString(valLossStr, badgeFont, textBrush, (float)(valBadgeX + 11), (float)badgeY);
            delete cyanDot;

            // Best Val Acc / Best Loss Badge
            String^ bestStr;
            if (m_bestValAcc >= 0.0f) {
                bestStr = String::Format(L"En İyi Val: %{0:F1} (Ep {1})", m_bestValAcc, m_bestEpoch);
            } else if (m_bestLoss < 900.0f) {
                bestStr = String::Format(L"En Düşük: {0:F4}", m_bestLoss);
            } else {
                bestStr = L"En İyi Val: --";
            }
            Brush^ grnDot = gcnew SolidBrush(Color::FromArgb(16, 185, 129));
            g->FillEllipse(grnDot, (float)bestBadgeX, (float)(badgeY + 4), 7.0f, 7.0f);
            g->DrawString(bestStr, badgeFont, textBrush, (float)(bestBadgeX + 11), (float)badgeY);
            delete grnDot;

            int left = 55;
            int right = w - 20;
            int top = 36;
            int bottom = h - 36;
            int plotW = right - left;
            int plotH = bottom - top;

            Pen^ gridPen = gcnew Pen(Color::FromArgb(26, 36, 54), 1.0f);
            Pen^ axisPen = gcnew Pen(Color::FromArgb(51, 65, 85), 1.0f);
            System::Drawing::Font^ axisFont = gcnew System::Drawing::Font(L"Segoe UI", 7.8f);
            Brush^ axisBrush = gcnew SolidBrush(Color::FromArgb(148, 163, 184));

            // Grid lines
            for (int i = 0; i <= 5; i++) {
                int y = top + (plotH * i) / 5;
                g->DrawLine(gridPen, left, y, right, y);
            }
            for (int i = 0; i <= 5; i++) {
                int x = left + (plotW * i) / 5;
                g->DrawLine(gridPen, x, top, x, bottom);
            }

            g->DrawLine(axisPen, left, top, left, bottom);
            g->DrawLine(axisPen, left, bottom, right, bottom);

            g->DrawString(L"Epoch İlerlemesi", axisFont, axisBrush, (float)(left + plotW / 2 - 40), (float)(bottom + 12));

            if (!m_lossHistory || m_lossHistory->empty()) {
                g->DrawString(L"Eğitim başlatıldığında Train ve Validasyon kayıp eğrileri burada çizilecektir.", axisFont, axisBrush, (float)(left + plotW / 2 - 185), (float)(top + plotH / 2 - 6));
                delete badgeFont; delete textBrush; delete gridPen; delete axisPen; delete axisFont; delete axisBrush;
                return;
            }

            // Her iki egri (Train + Val) icin ortak Y ekseni olcegi hesapla
            float maxLoss = 0.0f;
            float minLoss = 1e9f;
            for (float val : *m_lossHistory) {
                if (val > maxLoss) maxLoss = val;
                if (val < minLoss) minLoss = val;
            }
            if (m_valLossHistory) {
                for (float val : *m_valLossHistory) {
                    if (val > maxLoss) maxLoss = val;
                    if (val < minLoss) minLoss = val;
                }
            }
            if (maxLoss <= minLoss) maxLoss = minLoss + 1.0f;
            maxLoss *= 1.08f;

            // Y ekseni etiketleri
            for (int i = 0; i <= 5; i++) {
                float val = maxLoss * (1.0f - (float)i / 5.0f);
                int y = top + (plotH * i) / 5;
                g->DrawString(val.ToString(L"F2"), axisFont, axisBrush, 14.0f, (float)(y - 7));
            }

            // 1. Train Loss egrisi (Pembe-Kirmizi + degrade alan)
            int count = (int)m_lossHistory->size();
            cli::array<PointF>^ pts = gcnew cli::array<PointF>(count);
            for (int i = 0; i < count; i++) {
                float x = left + (count > 1 ? (float)i / (float)(count - 1) * plotW : (float)plotW * 0.5f);
                float normLoss = ((*m_lossHistory)[i]) / maxLoss;
                float y = bottom - normLoss * plotH;
                pts[i] = PointF(x, y);
            }

            if (count >= 2) {
                GraphicsPath^ path = gcnew GraphicsPath();
                path->AddLine(PointF(pts[0].X, (float)bottom), pts[0]);
                path->AddLines(pts);
                path->AddLine(pts[count - 1], PointF(pts[count - 1].X, (float)bottom));
                path->CloseFigure();

                RectangleF bounds((float)left, (float)top, (float)plotW, (float)plotH);
                LinearGradientBrush^ areaBrush = gcnew LinearGradientBrush(
                    bounds,
                    Color::FromArgb(45, 244, 63, 94),
                    Color::FromArgb(0, 11, 17, 32),
                    LinearGradientMode::Vertical
                );
                g->FillPath(areaBrush, path);
                delete path;
                delete areaBrush;
            }

            Pen^ trainPen = gcnew Pen(Color::FromArgb(244, 63, 94), 2.2f);
            trainPen->LineJoin = LineJoin::Round;
            if (count == 1) {
                g->FillEllipse(Brushes::Crimson, pts[0].X - 4.0f, pts[0].Y - 4.0f, 8.0f, 8.0f);
            } else {
                g->DrawLines(trainPen, pts);
                Brush^ nodeBrush = gcnew SolidBrush(Color::FromArgb(244, 63, 94));
                Brush^ nodeCenter = gcnew SolidBrush(Color::White);
                for (int i = 0; i < count; i++) {
                    if (count > 50 && (i % (count / 25) != 0) && i != count - 1) continue;
                    g->FillEllipse(nodeBrush, pts[i].X - 3.5f, pts[i].Y - 3.5f, 7.0f, 7.0f);
                    g->FillEllipse(nodeCenter, pts[i].X - 1.5f, pts[i].Y - 1.5f, 3.0f, 3.0f);
                }
                delete nodeBrush; delete nodeCenter;
            }
            delete trainPen;

            // 2. Validation Loss egrisi (Turkuaz / Sky Blue - ayri cizgi)
            if (m_valLossHistory && !m_valLossHistory->empty()) {
                int vCount = (int)m_valLossHistory->size();
                cli::array<PointF>^ vPts = gcnew cli::array<PointF>(vCount);
                for (int i = 0; i < vCount; i++) {
                    float x = left + (count > 1 ? (float)i / (float)(count - 1) * plotW : (float)plotW * 0.5f);
                    float normLoss = ((*m_valLossHistory)[i]) / maxLoss;
                    float y = bottom - normLoss * plotH;
                    vPts[i] = PointF(x, y);
                }

                Pen^ valPen = gcnew Pen(Color::FromArgb(56, 189, 248), 2.2f);
                valPen->LineJoin = LineJoin::Round;
                Brush^ vNodeBrush = gcnew SolidBrush(Color::FromArgb(56, 189, 248));
                Brush^ vNodeCenter = gcnew SolidBrush(Color::White);

                if (vCount == 1) {
                    g->FillEllipse(vNodeBrush, vPts[0].X - 4.0f, vPts[0].Y - 4.0f, 8.0f, 8.0f);
                } else {
                    g->DrawLines(valPen, vPts);
                    for (int i = 0; i < vCount; i++) {
                        if (vCount > 50 && (i % (vCount / 25) != 0) && i != vCount - 1) continue;
                        g->FillEllipse(vNodeBrush, vPts[i].X - 3.5f, vPts[i].Y - 3.5f, 7.0f, 7.0f);
                        g->FillEllipse(vNodeCenter, vPts[i].X - 1.5f, vPts[i].Y - 1.5f, 3.0f, 3.0f);
                    }
                }
                delete valPen; delete vNodeBrush; delete vNodeCenter;
            }

            delete badgeFont; delete textBrush; delete gridPen; delete axisPen; delete axisFont; delete axisBrush;
        }

        // ================= HISTOGRAM PAINT =================
        void picHistogram_Paint(Object^ sender, PaintEventArgs^ e)
        {
            Graphics^ g = e->Graphics;
            g->SmoothingMode = SmoothingMode::AntiAlias;
            int w = picHistogram->Width;
            int h = picHistogram->Height;

            int leftMargin = 30;
            int rightMargin = 12;
            int topMargin = 16;
            int bottomMargin = 26;
            int plotW = w - leftMargin - rightMargin;
            int plotH = h - topMargin - bottomMargin;

            Pen^ gridPen = gcnew Pen(Color::FromArgb(30, 41, 59), 1.0f);
            Pen^ axisPen = gcnew Pen(Color::FromArgb(51, 65, 85), 1.0f);
            System::Drawing::Font^ labelFont = gcnew System::Drawing::Font(L"Segoe UI", 7.0f);
            Brush^ textBrush = gcnew SolidBrush(Color::FromArgb(148, 163, 184));

            for (int pct = 0; pct <= 100; pct += 25) {
                int y = topMargin + (int)(plotH * (1.0f - (float)pct / 100.0f));
                g->DrawLine(gridPen, leftMargin, y, leftMargin + plotW, y);
                g->DrawString(pct.ToString(), labelFont, textBrush, 4.0f, (float)(y - 6));
            }
            g->DrawLine(axisPen, leftMargin, topMargin, leftMargin, topMargin + plotH);
            g->DrawLine(axisPen, leftMargin, topMargin + plotH, leftMargin + plotW, topMargin + plotH);

            if (!m_classProbs || m_classProbs->empty()) {
                g->DrawString(L"Bir karakter çizip 'Tanı' butonuna bastığınızda sınıf güven dağılımı burada görüntülenecektir.",
                    labelFont, textBrush, (float)(leftMargin + 40), (float)(topMargin + plotH / 2 - 8));
                delete gridPen; delete axisPen; delete labelFont; delete textBrush;
                return;
            }

            int numClasses = (int)m_classProbs->size();
            float barSlot = (float)plotW / (float)numClasses;
            float barW = std::max(4.0f, barSlot * 0.75f);

            int maxIdx = 0;
            float maxP = (*m_classProbs)[0];
            for (int c = 1; c < numClasses; c++) {
                if ((*m_classProbs)[c] > maxP) {
                    maxP = (*m_classProbs)[c];
                    maxIdx = c;
                }
            }

            for (int c = 0; c < numClasses; c++) {
                float prob = (*m_classProbs)[c];
                int barH = (int)(plotH * prob);
                int bx = leftMargin + (int)(c * barSlot + (barSlot - barW) * 0.5f);
                int by = topMargin + plotH - barH;

                System::Drawing::Rectangle barRect(bx, by, (int)barW, std::max(2, barH));
                bool isWinner = (c == maxIdx);

                Color colTop = isWinner ? Color::FromArgb(52, 211, 153) : Color::FromArgb(56, 189, 248);
                Color colBot = isWinner ? Color::FromArgb(5, 150, 105)  : Color::FromArgb(14, 116, 144);

                LinearGradientBrush^ br = gcnew LinearGradientBrush(barRect, colTop, colBot, LinearGradientMode::Vertical);
                g->FillRectangle(br, barRect);
                delete br;

                String^ classLabel = (numClasses == 26) ?
                    Char((wchar_t)(L'A' + c)).ToString() : c.ToString();

                int labelY = topMargin + plotH + 2;
                if (numClasses == 26 && (c % 2 == 1)) labelY += 10;

                Brush^ lblBrush = isWinner ? gcnew SolidBrush(Color::FromArgb(16, 185, 129)) : textBrush;
                g->DrawString(classLabel, labelFont, lblBrush, (float)(bx - 2), (float)labelY);
                if (isWinner) delete lblBrush;
            }

            delete gridPen; delete axisPen; delete labelFont; delete textBrush;
        }

        // ================= DRAWING CANVAS =================
        void ClearCanvas()
        {
            Graphics^ g = Graphics::FromImage(m_canvasBitmap);
            g->Clear(Color::White);
            delete g;
            m_hasDrawn = false;
            picCanvas->Invalidate();
            lblConfidence->Text = L"Güven:  -- %";
            if (picSmallInput->Image) {
                delete picSmallInput->Image;
                picSmallInput->Image = nullptr;
            }
        }

        void btnClear_Click(Object^ sender, EventArgs^ e)
        {
            if (m_isTraining) return;
            ClearCanvas();
            m_classProbs->clear();
            picHistogram->Invalidate();
        }

        void picCanvas_MouseDown(Object^ sender, MouseEventArgs^ e)
        {
            if (m_isTraining) return;
            if (e->Button == System::Windows::Forms::MouseButtons::Left) {
                m_isDrawing = true;
                m_hasDrawn = true;
                m_lastPoint = e->Location;

                // Tek tiklamada da nokta birak (bos tuval tahminini engeller)
                Graphics^ g = Graphics::FromImage(m_canvasBitmap);
                g->SmoothingMode = SmoothingMode::AntiAlias;
                Brush^ br = gcnew SolidBrush(Color::FromArgb(15, 23, 42));
                g->FillEllipse(br, (float)e->X - 11.0f, (float)e->Y - 11.0f, 22.0f, 22.0f);
                delete br;
                delete g;
                picCanvas->Invalidate();
            }
        }

        void picCanvas_MouseMove(Object^ sender, MouseEventArgs^ e)
        {
            if (m_isTraining) return;
            if (m_isDrawing) {
                Graphics^ g = Graphics::FromImage(m_canvasBitmap);
                g->SmoothingMode = SmoothingMode::AntiAlias;
                Pen^ pen = gcnew Pen(Color::FromArgb(15, 23, 42), 22.0f);
                pen->StartCap = LineCap::Round;
                pen->EndCap = LineCap::Round;
                pen->LineJoin = LineJoin::Round;

                g->DrawLine(pen, m_lastPoint, e->Location);
                m_lastPoint = e->Location;

                delete pen;
                delete g;
                picCanvas->Invalidate();
            }
        }

        void picCanvas_MouseUp(Object^ sender, MouseEventArgs^ e)
        {
            m_isDrawing = false;
        }

        void picCanvas_Paint(Object^ sender, PaintEventArgs^ e)
        {
            e->Graphics->DrawImage(m_canvasBitmap, 0, 0);

            // Watermark matching user screenshot: pencil + hint
            if (!m_hasDrawn) {
                Graphics^ g = e->Graphics;
                g->SmoothingMode = SmoothingMode::AntiAlias;

                int cx = picCanvas->Width / 2;
                int cy = picCanvas->Height / 2 - 20;

                // Stylized slanted pencil icon
                Pen^ pncPen = gcnew Pen(Color::FromArgb(148, 163, 184), 2.5f);
                g->DrawLine(pncPen, cx + 12, cy - 18, cx + 22, cy - 8);
                g->DrawLine(pncPen, cx + 22, cy - 8, cx - 8, cy + 22);
                g->DrawLine(pncPen, cx - 8, cy + 22, cx - 18, cy + 22);
                g->DrawLine(pncPen, cx - 18, cy + 22, cx - 18, cy + 12);
                g->DrawLine(pncPen, cx - 18, cy + 12, cx + 12, cy - 18);
                delete pncPen;

                String^ mainHint = (cboDatasetMode->SelectedIndex == 0) ?
                    L"Fareyle buraya bir harf çizin" : L"Fareyle buraya bir rakam çizin";
                String^ subHint = L"veya örnek görüntü kullanın";

                System::Drawing::Font^ fMain = gcnew System::Drawing::Font(L"Segoe UI", 9.5f, FontStyle::Regular);
                System::Drawing::Font^ fSub = gcnew System::Drawing::Font(L"Segoe UI", 8.0f, FontStyle::Regular);
                Brush^ brMain = gcnew SolidBrush(Color::FromArgb(100, 116, 139));
                Brush^ brSub = gcnew SolidBrush(Color::FromArgb(148, 163, 184));

                StringFormat^ sf = gcnew StringFormat();
                sf->Alignment = StringAlignment::Center;
                sf->LineAlignment = StringAlignment::Center;

                g->DrawString(mainHint, fMain, brMain, (float)cx, (float)(cy + 42), sf);
                g->DrawString(subHint, fSub, brSub, (float)cx, (float)(cy + 60), sf);

                delete fMain; delete fSub; delete brMain; delete brSub; delete sf;
            }
        }

        // ================= EVENT HANDLERS =================
        void LogMessage(String^ msg)
        {
            String^ timeStr = DateTime::Now.ToString(L"HH:mm:ss");
            txtLog->AppendText(String::Format(L"[{0}]  {1}\r\n", timeStr, msg));
            txtLog->SelectionStart = txtLog->Text->Length;
            txtLog->ScrollToCaret();
        }

        void cboDatasetMode_SelectedIndexChanged(Object^ sender, EventArgs^ e)
        {
            if (m_isTraining || m_isInitializing) return;

            bool isLetter = (cboDatasetMode->SelectedIndex == 0);
            UpdatePerClassLimits(isLetter);

            if (isLetter) {
                lblDrawTitle->Text = L"🖼️  Harf Çiz ve Tanı";
                lblActiveMode->Text = L"🟢 Aktif: 26 Sınıf (A-Z Harf)";
                lblActiveMode->ForeColor = Color::FromArgb(16, 185, 129);
                LogMessage(L"Mod değiştirildi: EMNIST Harf Tanıma (26 Sınıf).");
            } else {
                lblDrawTitle->Text = L"🖼️  Rakam Çiz ve Tanı";
                lblActiveMode->Text = L"🟢 Aktif: 10 Sınıf (0-9 Rakam)";
                lblActiveMode->ForeColor = Color::FromArgb(16, 185, 129);
                LogMessage(L"Mod değiştirildi: MNIST Rakam Tanıma (10 Sınıf).");
            }

            // Eski veri setini temizle (egitim ve test icin yeniden yuklenmelidir)
            m_isDataLoaded = false;
            m_isModelReady = false;
            m_hasPredicted = false;
            m_currentAccuracy = 0.0f;
            m_bestLoss = 999.0f;
            m_lastLoss = 0.0f;
            m_lastValLoss = 0.0f;
            m_bestValAcc = -1.0f;
            m_bestEpoch = 0;

            if (m_trainData) {
                m_trainData->numSamples = 0;
                m_trainData->images.clear();
                m_trainData->labels.clear();
            }
            if (m_testData) {
                m_testData->numSamples = 0;
                m_testData->images.clear();
                m_testData->labels.clear();
            }
            if (m_lossHistory) m_lossHistory->clear();
            if (m_valLossHistory) m_valLossHistory->clear();
            if (m_classProbs) m_classProbs->clear();

            lblTrainCount->Text = L"Eğitim Verisi: 0 örnek";
            lblTestCount->Text = L"Test Verisi: 0 örnek";
            lblAccuracy->Text = L"Doğruluk: --%";
            lblConfidence->Text = L"Güven:  -- %";
            lblCheck2->Text = L"⚪  En Düşük Kayıp: --";
            lblCheck3->Text = L"⚪  Test Doğruluğu: --%";

            // Yeni modun kayitli model dosyasi varsa otomatik yukle (veri yuklemeden tanima yapilabilsin)
            if (!m_skipAutoLoad && !TryAutoLoadModelForCurrentMode()) {
                lblModelStatus->Text = L"ℹ️ Kayıtlı model yok. Veri setini yükleyip eğitebilir veya model yükleyebilirsiniz.";
                lblCheck1->Text = L"⏳  Eğitim / Model Bekleniyor";
                lblResultsBannerText->Text = L"ℹ️  Bu mod için kayıtlı model bulunamadı. Veri yükleyip eğitin veya 'Modeli Yükle' kullanın.";
            }

            ClearCanvas();
            ApplyLockState();

            picLossGraph->Invalidate();
            picGauge->Invalidate();
            picHistogram->Invalidate();
        }

        cli::array<String^>^ GetDatasetSearchFolders()
        {
            String^ exeDataDir = System::IO::Path::Combine(Application::StartupPath, L"data_set\\");
            String^ parentDataDir = System::IO::Path::Combine(Application::StartupPath, L"..\\data_set\\");
            String^ userProfile = Environment::GetFolderPath(Environment::SpecialFolder::UserProfile);
            String^ downloadsDir = System::IO::Path::Combine(userProfile, L"Downloads\\");
            String^ downloadsEmnistDir = System::IO::Path::Combine(downloadsDir, L"emnist_source_files\\");
            return gcnew cli::array<String^>{
                L"data_set\\",
                exeDataDir,
                parentDataDir,
                downloadsDir,
                downloadsEmnistDir,
                L""
            };
        }

        bool LoadTestDatasetOnly(bool isLetter, int testPerClass)
        {
            std::vector<std::string> testImgCandidates;
            std::vector<std::string> testLblCandidates;
            if (isLetter) {
                testImgCandidates.push_back("emnist-letters-test-images-idx3-ubyte");
                testLblCandidates.push_back("emnist-letters-test-labels-idx1-ubyte");
                testImgCandidates.push_back("emnist-letters-test-images.idx3-ubyte");
                testLblCandidates.push_back("emnist-letters-test-labels.idx1-ubyte");
            } else {
                testImgCandidates.push_back("emnist-mnist-test-images-idx3-ubyte");
                testLblCandidates.push_back("emnist-mnist-test-labels-idx1-ubyte");
                testImgCandidates.push_back("emnist-digits-test-images-idx3-ubyte");
                testLblCandidates.push_back("emnist-digits-test-labels-idx1-ubyte");
                testImgCandidates.push_back("t10k-images.idx3-ubyte");
                testLblCandidates.push_back("t10k-labels.idx1-ubyte");
                testImgCandidates.push_back("t10k-images-idx3-ubyte");
                testLblCandidates.push_back("t10k-labels-idx1-ubyte");
            }

            for each (String^ folder in GetDatasetSearchFolders()) {
                for (size_t ti = 0; ti < testImgCandidates.size(); ti++) {
                    String^ fullTestImg = folder + gcnew String(testImgCandidates[ti].c_str());
                    String^ fullTestLbl = folder + gcnew String(testLblCandidates[ti].c_str());
                    if (System::IO::File::Exists(fullTestImg) && System::IO::File::Exists(fullTestLbl)) {
                        if (Dataset::LoadIDX(ManagedToNative(fullTestImg), ManagedToNative(fullTestLbl), *m_testData, testPerClass, isLetter)) {
                            lblTestCount->Text = String::Format(L"Test Verisi: {0} örnek", m_testData->numSamples);
                            LogMessage(String::Format(
                                L"Resmi test setinden toplam {0} test örneği yüklendi (sınıf başı hedef: {1}).",
                                m_testData->numSamples, testPerClass
                            ));
                            return true;
                        }
                    }
                }
            }
            return false;
        }

        void btnLoadData_Click(Object^ sender, EventArgs^ e)
        {
            if (m_isTraining) return;

            // Onceki veri setlerini temizle
            m_trainData->numSamples = 0;
            m_trainData->images.clear();
            m_trainData->labels.clear();
            m_testData->numSamples = 0;
            m_testData->images.clear();
            m_testData->labels.clear();

            bool isLetter = (cboDatasetMode->SelectedIndex == 0);
            int trainPerClass = (int)numTrainPerClass->Value;
            int testPerClass = (int)numTestPerClass->Value;

            LogMessage(String::Format(
                L"{0} taranıyor... (Sınıf başına Train: {1}, Test: {2})",
                (isLetter ? L"EMNIST harf veri seti" : L"MNIST rakam veri seti"),
                trainPerClass, testPerClass
            ));

            bool loaded = false;

            std::vector<std::string> imgCandidates;
            std::vector<std::string> lblCandidates;

            if (isLetter) {
                imgCandidates.push_back("emnist-letters-train-images-idx3-ubyte");
                lblCandidates.push_back("emnist-letters-train-labels-idx1-ubyte");
                imgCandidates.push_back("emnist-letters-train-images.idx3-ubyte");
                lblCandidates.push_back("emnist-letters-train-labels.idx1-ubyte");
            } else {
                imgCandidates.push_back("emnist-mnist-train-images-idx3-ubyte");
                lblCandidates.push_back("emnist-mnist-train-labels-idx1-ubyte");
                imgCandidates.push_back("emnist-digits-train-images-idx3-ubyte");
                lblCandidates.push_back("emnist-digits-train-labels-idx1-ubyte");
                imgCandidates.push_back("train-images.idx3-ubyte");
                lblCandidates.push_back("train-labels.idx1-ubyte");
                imgCandidates.push_back("train-images-idx3-ubyte");
                lblCandidates.push_back("train-labels-idx1-ubyte");
            }

            for each (String^ folder in GetDatasetSearchFolders()) {
                for (size_t i = 0; i < imgCandidates.size(); i++) {
                    String^ fullImgPath = folder + gcnew String(imgCandidates[i].c_str());
                    String^ fullLblPath = folder + gcnew String(lblCandidates[i].c_str());

                    if (System::IO::File::Exists(fullImgPath) && System::IO::File::Exists(fullLblPath)) {
                        if (Dataset::LoadIDX(ManagedToNative(fullImgPath), ManagedToNative(fullLblPath), *m_trainData, trainPerClass, isLetter)) {
                            loaded = true;
                            LogMessage(String::Format(
                                L"'{0}' konumundan toplam {1} eğitim örneği yüklendi (sınıf başı hedef: {2}).",
                                fullImgPath, m_trainData->numSamples, trainPerClass
                            ));
                            LoadTestDatasetOnly(isLetter, testPerClass);
                            break;
                        }
                    }
                }
                if (loaded) break;
            }

            if (!loaded) {
                MessageBox::Show(
                    L"IDX formatlı veri seti dosyaları bulunamadı!\n\n"
                    L"Lütfen data_set klasörüne EMNIST/MNIST dosyalarını yerleştirin.\n"
                    L"Şimdilik dahili sentetik veri üreteci kullanılacaktır.",
                    L"Veri Seti Bilgilendirmesi", MessageBoxButtons::OK, MessageBoxIcon::Information
                );

                Dataset::GenerateSyntheticDataset(*m_trainData, std::min(trainPerClass, 200), isLetter);
                Dataset::GenerateSyntheticDataset(*m_testData, std::min(testPerClass, 50), isLetter);

                LogMessage(String::Format(
                    L"Dahili veri üreteci aktif edildi: {0} eğitim, {1} test örneği hazırlandı.",
                    m_trainData->numSamples, m_testData->numSamples
                ));
                loaded = true;
            }

            if (loaded) {
                lblTrainCount->Text = String::Format(L"Eğitim Verisi: {0} örnek", m_trainData->numSamples);
                lblTestCount->Text = String::Format(L"Test Verisi: {0} örnek", m_testData->numSamples);
                m_isDataLoaded = true;

                // Kayitli model zaten yukluyse onu bozma; kullanici dogrudan taniyabilir veya yeniden egitebilir
                if (m_isModelReady) {
                    lblModelStatus->Text = L"ℹ️ Veri seti ve kayıtlı model hazır. Çizip tanıyabilir veya yeniden eğitebilirsiniz.";
                    lblResultsBannerText->Text = L"ℹ️  Veri seti ve kayıtlı model hazır. Çizim yapıp tanıyabilir veya 'Eğitimi Başlat' ile yeniden eğitebilirsiniz.";
                } else {
                    lblModelStatus->Text = L"ℹ️ Veri seti hazır. 'Eğitimi Başlat' butonuna basabilirsiniz.";
                    lblResultsBannerText->Text = L"ℹ️  Veri seti hazırlandı. Modeli eğitmek için 'Eğitimi Başlat' butonuna tıklayınız.";
                    lblCheck1->Text = L"⏳  Eğitim Bekleniyor";
                    lblCheck2->Text = L"⚪  En Düşük Kayıp: --";
                    lblCheck3->Text = L"⚪  Test Doğruluğu: --%";
                }

                ApplyLockState();
                picLossGraph->Invalidate();
                picGauge->Invalidate();
                picHistogram->Invalidate();
            }
        }

        void btnSaveModel_Click(Object^ sender, EventArgs^ e)
        {
            if (m_isTraining) return;
            if (!m_isModelReady) {
                MessageBox::Show(
                    L"Kaydedilecek eğitilmiş veya yüklenmiş bir model bulunmuyor.",
                    L"Model Hazır Değil", MessageBoxButtons::OK, MessageBoxIcon::Warning
                );
                return;
            }

            bool isLetter = (cboDatasetMode->SelectedIndex == 0);
            String^ modelsDir = GetModelsDirectory();
            System::IO::Directory::CreateDirectory(modelsDir);

            SaveFileDialog^ dlg = gcnew SaveFileDialog();
            dlg->Title = L"Modeli Kaydet";
            dlg->InitialDirectory = modelsDir;
            dlg->FileName = isLetter ? L"harf_model.bin" : L"rakam_model.bin";
            dlg->Filter = L"CNN Model Dosyası (*.bin)|*.bin|Tüm Dosyalar (*.*)|*.*";

            if (dlg->ShowDialog(this) == System::Windows::Forms::DialogResult::OK) {
                SyncMetricsToModel();
                if (m_cnn->SaveModel(ManagedToNative(dlg->FileName))) {
                    LogMessage(String::Format(L"Model başarıyla kaydedildi: '{0}'", dlg->FileName));
                    lblModelStatus->Text = L"ℹ️ Model dosyaya kaydedildi.";
                } else {
                    MessageBox::Show(L"Model dosyası kaydedilemedi!", L"Kayıt Hatası", MessageBoxButtons::OK, MessageBoxIcon::Error);
                }
            }
            delete dlg;
        }

        void btnLoadModel_Click(Object^ sender, EventArgs^ e)
        {
            if (m_isTraining) return;

            String^ modelsDir = GetModelsDirectory();
            System::IO::Directory::CreateDirectory(modelsDir);

            OpenFileDialog^ dlg = gcnew OpenFileDialog();
            dlg->Title = L"Kayıtlı Modeli Yükle";
            dlg->InitialDirectory = modelsDir;
            dlg->Filter = L"CNN Model Dosyası (*.bin)|*.bin|Tüm Dosyalar (*.*)|*.*";

            if (dlg->ShowDialog(this) == System::Windows::Forms::DialogResult::OK) {
                if (m_cnn->LoadModel(ManagedToNative(dlg->FileName))) {
                    bool lt = m_cnn->IsHeadTrained(CNN::HEAD_LETTER);
                    bool dt = m_cnn->IsHeadTrained(CNN::HEAD_DIGIT);
                    if (lt != dt) { // Yalnizca bir baslik egitilmisse modu otomatik ona cevir
                        int want = lt ? 0 : 1; // 0 = Harf, 1 = Rakam
                        if (cboDatasetMode->SelectedIndex != want) {
                            m_skipAutoLoad = true;
                            cboDatasetMode->SelectedIndex = want;
                            m_skipAutoLoad = false;
                        }
                    }

                    m_isModelReady = true;
                    m_hasPredicted = false;
                    SyncModelUiFromConfig();
                    RestoreLoadedModelMetrics(dlg->FileName);
                    ApplyLockState();
                } else {
                    MessageBox::Show(
                        L"Seçilen dosya geçerli bir MultiHeadCNN model dosyası değil!",
                        L"Yükleme Hatası", MessageBoxButtons::OK, MessageBoxIcon::Error
                    );
                }
            }
            delete dlg;
        }

        void btnTrain_Click(Object^ sender, EventArgs^ e)
        {
            if (m_isTraining) return;

            if (!m_isDataLoaded || m_trainData->numSamples == 0) {
                MessageBox::Show(
                    L"Eğitime başlamadan önce veri seti yüklenmelidir.\nLütfen önce 'Veri Setini Yükle' butonuna tıklayınız.",
                    L"Veri Seti Yüklenmedi", MessageBoxButtons::OK, MessageBoxIcon::Warning
                );
                return;
            }

            int numFilters1 = 16;
            int numFilters2 = 32;
            if (cboConvFilters->SelectedIndex == 0) { numFilters1 = 8; numFilters2 = 16; }
            else if (cboConvFilters->SelectedIndex == 2) { numFilters1 = 32; numFilters2 = 32; }

            int denseNeurons = 128;
            if (cboDenseNeurons->SelectedIndex == 0) denseNeurons = 64;
            else if (cboDenseNeurons->SelectedIndex == 2) denseNeurons = 256;

            int epochs = (int)numEpoch->Value;
            float eta = (float)numEta->Value;

            CNN::MultiHeadConfig cfg;
            cfg.numFilters1 = numFilters1;
            cfg.numFilters2 = numFilters2;
            cfg.denseNeurons = denseNeurons;
            cfg.poolSize = 2;
            cfg.poolStride = 2;
            cfg.learningRate = eta;

            m_cnn->Initialize(cfg);
            m_currentAccuracy = 0.0f;
            m_lossHistory->clear();
            m_valLossHistory->clear();
            m_bestLoss = 999.0f;
            m_lastLoss = 0.0f;
            m_lastValLoss = 0.0f;
            m_bestValAcc = -1.0f;
            m_bestEpoch = 0;

            m_stopRequested = false;
            m_isTraining = true;
            m_isModelReady = false;
            m_hasPredicted = false;
            m_activeTrainHead = (cboDatasetMode->SelectedIndex == 0) ? CNN::HEAD_LETTER : CNN::HEAD_DIGIT;

            lblAccuracy->Text = L"Doğruluk: --%";
            lblCheck2->Text = L"⚪  En İyi Validasyon: --";
            lblCheck3->Text = L"⚪  Test Doğruluğu: --%";
            picGauge->Invalidate();
            picLossGraph->Invalidate();
            ApplyLockState();

            int estVal = std::max(1, m_trainData->numSamples / 10);
            int estTrain = m_trainData->numSamples - estVal;
            LogMessage(String::Format(
                L"Eğitim başlatıldı. Başlık: {0}, Conv: {1}→{2}, Dense: {3}, Epoch: {4}, eta: {5:F4}",
                (m_activeTrainHead == CNN::HEAD_LETTER ? L"EMNIST Harf (26 Sınıf)" : L"MNIST Rakam (10 Sınıf)"),
                numFilters1, numFilters2, denseNeurons, epochs, eta
            ));
            LogMessage(String::Format(
                L"Katmanlı ayrım (%90/%10): ~{0} Eğitim, ~{1} Validasyon (Test setine dokunulmadı).",
                estTrain, estVal
            ));

            lblCheck1->Text = L"⚙️  Model Eğitiliyor...";
            lblResultsBannerText->Text = L"⏳  Model arka planda eğitiliyor (%90 Train / %10 Validation)...";

            m_trainThread = gcnew Thread(gcnew ParameterizedThreadStart(this, &Form1::TrainWorkerThread));
            m_trainThread->IsBackground = true;
            m_trainThread->Start(epochs);
        }

        void TrainWorkerThread(Object^ epochObj)
        {
            int totalEpochs = (int)epochObj;
            CNN::TaskHead head = m_activeTrainHead;
            int numClasses = (head == CNN::HEAD_LETTER) ? 26 : 10;

            // 1. Egitim verisini sinif dengeli (stratified) %90 Train / %10 Validation olarak ayir
            //    Test setine (m_testData) kesinlikle dokunulmaz!
            int N = m_trainData->numSamples;
            std::vector<std::vector<int>> byClass(numClasses);
            for (int i = 0; i < N; i++) {
                int lbl = m_trainData->labels[i];
                if (lbl >= 0 && lbl < numClasses) {
                    byClass[lbl].push_back(i);
                }
            }

            std::mt19937 shuffleRng(42);
            std::vector<int> trainIndices;
            std::vector<int> valIndices;
            for (int c = 0; c < numClasses; c++) {
                auto& cls = byClass[c];
                std::shuffle(cls.begin(), cls.end(), shuffleRng);
                int valCount = (cls.size() >= 2) ? std::max(1, (int)(cls.size() / 10)) : 0;
                for (int k = 0; k < (int)cls.size(); k++) {
                    if (k < valCount) valIndices.push_back(cls[k]);
                    else trainIndices.push_back(cls[k]);
                }
            }

            int nTrain = (int)trainIndices.size();
            int nVal = (int)valIndices.size();
            if (nTrain == 0) return;

            // En iyi validasyon dogrulugunu veren epoch'un agirliklarini saklamak icin
            float bestValAcc = -1.0f;
            float bestValLoss = 1e9f;
            int bestEpoch = 0;
            CNN::WeightSnapshot bestWeights;

            const int B = 32;
            std::vector<const float*> ptrs(B);
            std::vector<int> labs(B);
            std::vector<float> valProbs;

            for (int epoch = 1; epoch <= totalEpochs; epoch++) {
                if (m_stopRequested) return;

                // --- A. EGITIM ASAMASI (%90 Train) ---
                std::shuffle(trainIndices.begin(), trainIndices.end(), shuffleRng);

                float totalTrainLoss = 0.0f;
                for (int i = 0; i < nTrain; i += B) {
                    if (m_stopRequested) return;
                    int n = std::min(B, nTrain - i);
                    for (int k = 0; k < n; k++) {
                        int idx = trainIndices[i + k];
                        ptrs[k] = &m_trainData->images[idx * 784];
                        labs[k] = m_trainData->labels[idx];
                    }
                    totalTrainLoss += m_cnn->TrainBatch(ptrs.data(), labs.data(), n, head) * n;
                }
                float avgTrainLoss = totalTrainLoss / (float)nTrain;

                // --- B. VALIDASYON ASAMASI (%10 Validation - augmentation ve agirlik guncellemesi yok) ---
                float valLossSum = 0.0f;
                int valCorrect = 0;
                for (int i = 0; i < nVal; i++) {
                    if (m_stopRequested) return;
                    int idx = valIndices[i];
                    const float* img = &m_trainData->images[idx * 784];
                    int lbl = m_trainData->labels[idx];

                    int pred = m_cnn->Predict(img, head, valProbs);
                    if (pred == lbl) valCorrect++;
                    if (lbl >= 0 && lbl < (int)valProbs.size()) {
                        valLossSum += -std::log(std::max(valProbs[lbl], 1e-12f));
                    }
                }
                float avgValLoss = (nVal > 0) ? (valLossSum / (float)nVal) : avgTrainLoss;
                float valAcc = (nVal > 0) ? ((float)valCorrect / (float)nVal * 100.0f) : 0.0f;

                // --- C. EN IYI MODEL SECIMI (Best Validation Checkpoint) ---
                bool isNewBest = false;
                if (nVal > 0 && (valAcc > bestValAcc || (valAcc == bestValAcc && avgValLoss < bestValLoss))) {
                    bestValAcc = valAcc;
                    bestValLoss = avgValLoss;
                    bestEpoch = epoch;
                    bestWeights = m_cnn->GetWeightSnapshot();
                    isNewBest = true;
                }

                if (!m_stopRequested && !this->IsDisposed && this->IsHandleCreated) {
                    this->BeginInvoke(
                        gcnew UpdateProgressDelegate(this, &Form1::OnProgressUpdate),
                        epoch, totalEpochs, avgTrainLoss, avgValLoss, valAcc, isNewBest
                    );
                }
            }

            // Egitim bittiginde en iyi validasyon epoch'unun agirliklarini geri yukle
            if (!m_stopRequested && bestEpoch > 0) {
                m_cnn->ApplyWeightSnapshot(bestWeights);
            }

            // Dokunulmamis test seti degerlendirmesini arka planda yap (arayuz donmasin)
            int testCorrect = 0;
            int testTotal = 0;
            bool usedTrainFallback = false;
            if (!m_stopRequested) {
                const Dataset::DatasetContainer* evalData = m_testData;
                if (m_testData->numSamples == 0 && m_trainData->numSamples > 0) {
                    evalData = m_trainData;
                    usedTrainFallback = true;
                }
                testTotal = evalData->numSamples;
                std::vector<float> testProbs;
                for (int i = 0; i < testTotal; i++) {
                    if (m_stopRequested) return;
                    const float* img = &evalData->images[i * 784];
                    int pred = m_cnn->Predict(img, head, testProbs);
                    if (pred == evalData->labels[i]) {
                        testCorrect++;
                    }
                }
            }

            if (!m_stopRequested && !this->IsDisposed && this->IsHandleCreated) {
                this->BeginInvoke(
                    gcnew TrainingFinishedDelegate(this, &Form1::OnTrainingFinished),
                    true, bestEpoch, bestValAcc, testCorrect, testTotal, usedTrainFallback
                );
            }
        }

        void OnProgressUpdate(int currentEpoch, int totalEpochs, float trainLoss, float valLoss, float valAcc, bool isNewBest)
        {
            // UI thread uzerinde guvenli guncelleme
            m_lossHistory->push_back(trainLoss);
            m_valLossHistory->push_back(valLoss);
            m_lastLoss = trainLoss;
            m_lastValLoss = valLoss;
            if (trainLoss < m_bestLoss) m_bestLoss = trainLoss;
            if (isNewBest) {
                m_bestValAcc = valAcc;
                m_bestEpoch = currentEpoch;
            }

            if (currentEpoch == totalEpochs) {
                lblCheck1->Text = L"📊  Test Seti Ölçülüyor...";
                lblResultsBannerText->Text = L"⏳  Eğitim bitti, dokunulmamış test seti arka planda ölçülüyor...";
            } else {
                lblCheck1->Text = String::Format(L"⚙️  Eğitiliyor: Epoch {0} / {1}", currentEpoch, totalEpochs);
            }
            if (m_bestValAcc >= 0.0f) {
                lblCheck2->Text = String::Format(L"⭐  En İyi Val: %{0:F1} (Ep {1})", m_bestValAcc, m_bestEpoch);
            } else {
                lblCheck2->Text = String::Format(L"📉  En Düşük Kayıp: {0:F4}", m_bestLoss);
            }
            picLossGraph->Invalidate();

            if (totalEpochs <= 20 || isNewBest || currentEpoch == 1 || currentEpoch % 5 == 0 || currentEpoch == totalEpochs) {
                String^ bestTag = isNewBest ? L"  ★ En İyi" : L"";
                LogMessage(String::Format(
                    L"Epoch {0}/{1} | Train Loss: {2:F4} | Val Loss: {3:F4} | Val Doğruluk: %{4:F1}{5}",
                    currentEpoch, totalEpochs, trainLoss, valLoss, valAcc, bestTag
                ));
            }
        }

        void OnTrainingFinished(bool success, int bestEpoch, float bestValAcc, int testCorrect, int testTotal, bool usedTrainFallback)
        {
            m_isTraining = false;
            m_isModelReady = true;
            m_hasPredicted = false;

            lblCheck1->Text = L"✅  Eğitim Tamamlandı!";
            if (bestEpoch > 0) {
                m_bestEpoch = bestEpoch;
                m_bestValAcc = bestValAcc;
                lblCheck2->Text = String::Format(L"✅  En İyi Validasyon: %{0:F1} (Ep {1})", bestValAcc, bestEpoch);
                LogMessage(String::Format(
                    L"Eğitim tamamlandı! En iyi model seçildi: Epoch {0} (Validasyon Doğruluğu: %{1:F2}).",
                    bestEpoch, bestValAcc
                ));
            } else {
                lblCheck2->Text = String::Format(L"✅  En Düşük Kayıp: {0:F4}", m_bestLoss);
                LogMessage(L"Model eğitimi tamamlandı.");
            }

            if (testTotal > 0) {
                float acc = (float)testCorrect / (float)testTotal * 100.0f;
                m_currentAccuracy = acc;
                m_cnn->savedAccuracy = acc;

                String^ evalType = usedTrainFallback ? L"Eğitim Seti" : L"Test Seti";
                lblAccuracy->Text = String::Format(L"Doğruluk: %{0:F2}", acc);
                lblCheck3->Text = String::Format(L"✅  Test Doğruluğu: %{0:F1}", acc);
                lblResultsBannerText->Text = L"ℹ️  Modeliniz başarıyla eğitildi ve test edildi.";
                lblModelStatus->Text = String::Format(L"ℹ️ {0}: {1}/{2} doğru (%{3:F1})", evalType, testCorrect, testTotal, acc);
                LogMessage(String::Format(L"{0} Değerlendirmesi: {1}/{2} doğru, Başarı Oranı: %{3:F2}", evalType, testCorrect, testTotal, acc));
                picGauge->Invalidate();
            }

            bool isLetter = (m_activeTrainHead == CNN::HEAD_LETTER);
            String^ modelsDir = GetModelsDirectory();
            System::IO::Directory::CreateDirectory(modelsDir);
            String^ autoSavePath = GetDefaultModelPath(isLetter);

            SyncMetricsToModel();
            if (m_cnn->SaveModel(ManagedToNative(autoSavePath))) {
                LogMessage(String::Format(L"En iyi model (Train+Val grafiği ve doğrulukla) kaydedildi: '{0}'", autoSavePath));
            } else {
                LogMessage(String::Format(L"Uyarı: Model otomatik kaydedilemedi: '{0}'", autoSavePath));
            }

            ApplyLockState();
        }

        void btnPredict_Click(Object^ sender, EventArgs^ e)
        {
            if (!m_isModelReady) {
                MessageBox::Show(
                    L"Tahmin yapmadan önce model eğitilmeli veya 'Modeli Yükle' ile kayıtlı bir model yüklenmelidir.",
                    L"Model Hazır Değil", MessageBoxButtons::OK, MessageBoxIcon::Warning
                );
                return;
            }

            if (!m_hasDrawn) {
                MessageBox::Show(
                    L"Lütfen önce çizim alanına fareyle bir karakter çiziniz.",
                    L"Çizim Gerekli", MessageBoxButtons::OK, MessageBoxIcon::Information
                );
                return;
            }

            CNN::TaskHead head = (cboDatasetMode->SelectedIndex == 0) ? CNN::HEAD_LETTER : CNN::HEAD_DIGIT;
            if (!m_cnn->IsHeadTrained(head)) {
                MessageBox::Show(
                    L"Seçili mod için eğitilmiş model yüklü değil. Doğru modu seçin veya ilgili modeli yükleyin.",
                    L"Model Uyuşmazlığı", MessageBoxButtons::OK, MessageBoxIcon::Warning
                );
                return;
            }

            float input28x28[784];
            Utils::ProcessCanvasTo28x28(m_canvasBitmap, input28x28);

            std::vector<unsigned char> previewBytes(784);
            for (int i = 0; i < 784; i++) {
                previewBytes[i] = (unsigned char)(input28x28[i] * 255.0f);
            }
            if (picSmallInput->Image) delete picSmallInput->Image;
            picSmallInput->Image = Utils::CreateBitmapFromGrayscale(previewBytes.data(), 28, 28, 2);

            int predClass = m_cnn->Predict(input28x28, head, *m_classProbs);
            float confidence = (*m_classProbs)[predClass] * 100.0f;

            if (head == CNN::HEAD_LETTER) {
                wchar_t letter = (wchar_t)(L'A' + predClass);
                lblConfidence->Text = String::Format(L"Tahmin: {0}\nGüven:  %{1:F1}", letter, confidence);
                LogMessage(String::Format(L"Harf Sınıflandırma: '{0}' (Güven: %{1:F1})", letter, confidence));
            } else {
                lblConfidence->Text = String::Format(L"Tahmin: {0}\nGüven:  %{1:F1}", predClass, confidence);
                LogMessage(String::Format(L"Rakam Sınıflandırma: '{0}' (Güven: %{1:F1})", predClass, confidence));
            }

            m_hasPredicted = true;
            ApplyLockState();

            picHistogram->Invalidate();
        }

        void btnFeatureMaps_Click(Object^ sender, EventArgs^ e)
        {
            if (!m_hasPredicted) {
                MessageBox::Show(
                    L"Öznitelik haritalarını incelemek için önce bir çizim yapıp 'Tanı' butonuna basınız.\n"
                    L"Haritalar, son yapılan tahmin sırasındaki Conv2D ve MaxPooling aktivasyonlarını gösterir.",
                    L"Önce Tahmin Yapınız", MessageBoxButtons::OK, MessageBoxIcon::Information
                );
                return;
            }

            // Tuvaldeki son cizimin guncel aktivasyon haritalarini hesapla
            if (m_hasDrawn) {
                float input28x28[784];
                Utils::ProcessCanvasTo28x28(m_canvasBitmap, input28x28);
                m_cnn->ForwardShared(input28x28);
            }

            FeatureMapForm^ frm = gcnew FeatureMapForm(m_cnn);
            frm->ShowDialog(this);
        }
    };
}
