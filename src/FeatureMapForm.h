#pragma once
#include "Network.h"
#include "Process.h"

#using <System.dll>
#using <System.Windows.Forms.dll>
#using <System.Drawing.dll>

using namespace System;
using namespace System::ComponentModel;
using namespace System::Collections;
using namespace System::Windows::Forms;
using namespace System::Drawing;

namespace CppCLRWinformsProjekt {

    public ref class FeatureMapForm : public System::Windows::Forms::Form
    {
    public:
        FeatureMapForm(CNN::MultiHeadCNN* cnn)
        {
            this->m_cnn = cnn;
            InitializeComponent();
            PopulateFeatureMaps();
        }

    protected:
        ~FeatureMapForm()
        {
            if (components) delete components;
        }

    private:
        CNN::MultiHeadCNN* m_cnn;
        System::ComponentModel::Container^ components;

        TabControl^ tabLayers;
        FlowLayoutPanel^ flowConv1;
        FlowLayoutPanel^ flowPool1;
        FlowLayoutPanel^ flowConv2;
        FlowLayoutPanel^ flowPool2;
        Label^ lblConv1Title;
        Label^ lblPool1Title;
        Label^ lblConv2Title;
        Label^ lblPool2Title;
        TextBox^ txtExplanation;

        void InitializeComponent(void)
        {
            this->Text = L"Öznitelik Haritaları (Feature Maps) - 2 Katmanlı CNN & MaxPooling";
            this->Size = System::Drawing::Size(945, 710);
            this->StartPosition = FormStartPosition::CenterParent;
            this->BackColor = Color::FromArgb(11, 17, 32); // Dark Slate-900
            this->Font = gcnew System::Drawing::Font(L"Segoe UI", 9.0f);

            Label^ lblHeader = gcnew Label();
            lblHeader->Text = L"🔮  2 Katmanlı Evrişim (Conv2D) ve Havuzlama (MaxPooling) Öznitelik Haritaları";
            lblHeader->Font = gcnew System::Drawing::Font(L"Segoe UI", 12.0f, FontStyle::Bold);
            lblHeader->ForeColor = Color::FromArgb(248, 250, 252);
            lblHeader->Location = Point(20, 14);
            lblHeader->AutoSize = true;
            this->Controls->Add(lblHeader);

            // 2 Katmani gosteren TabControl
            tabLayers = gcnew TabControl();
            tabLayers->Location = Point(20, 48);
            tabLayers->Size = System::Drawing::Size(890, 420);
            this->Controls->Add(tabLayers);

            // --- SEKME 1: KATMAN 1 ---
            TabPage^ tab1 = gcnew TabPage(L"1. Katman: Conv1 (28x28) → Pool1 (14x14)");
            tab1->BackColor = Color::FromArgb(11, 17, 32);

            lblConv1Title = gcnew Label();
            lblConv1Title->Font = gcnew System::Drawing::Font(L"Segoe UI", 9.5f, FontStyle::Bold);
            lblConv1Title->ForeColor = Color::FromArgb(56, 189, 248);
            lblConv1Title->Location = Point(10, 10);
            lblConv1Title->AutoSize = true;
            tab1->Controls->Add(lblConv1Title);

            flowConv1 = CreateFlowPanel(10, 34);
            tab1->Controls->Add(flowConv1);

            lblPool1Title = gcnew Label();
            lblPool1Title->Font = gcnew System::Drawing::Font(L"Segoe UI", 9.5f, FontStyle::Bold);
            lblPool1Title->ForeColor = Color::FromArgb(52, 211, 153);
            lblPool1Title->Location = Point(448, 10);
            lblPool1Title->AutoSize = true;
            tab1->Controls->Add(lblPool1Title);

            flowPool1 = CreateFlowPanel(448, 34);
            tab1->Controls->Add(flowPool1);

            tabLayers->TabPages->Add(tab1);

            // --- SEKME 2: KATMAN 2 ---
            TabPage^ tab2 = gcnew TabPage(L"2. Katman: Conv2 (14x14) → Pool2 (7x7)");
            tab2->BackColor = Color::FromArgb(11, 17, 32);

            lblConv2Title = gcnew Label();
            lblConv2Title->Font = gcnew System::Drawing::Font(L"Segoe UI", 9.5f, FontStyle::Bold);
            lblConv2Title->ForeColor = Color::FromArgb(56, 189, 248);
            lblConv2Title->Location = Point(10, 10);
            lblConv2Title->AutoSize = true;
            tab2->Controls->Add(lblConv2Title);

            flowConv2 = CreateFlowPanel(10, 34);
            tab2->Controls->Add(flowConv2);

            lblPool2Title = gcnew Label();
            lblPool2Title->Font = gcnew System::Drawing::Font(L"Segoe UI", 9.5f, FontStyle::Bold);
            lblPool2Title->ForeColor = Color::FromArgb(52, 211, 153);
            lblPool2Title->Location = Point(448, 10);
            lblPool2Title->AutoSize = true;
            tab2->Controls->Add(lblPool2Title);

            flowPool2 = CreateFlowPanel(448, 34);
            tab2->Controls->Add(flowPool2);

            tabLayers->TabPages->Add(tab2);

            // Aciklama Basligi
            Label^ lblExp = gcnew Label();
            lblExp->Text = L"📘  Öznitelik Çıkarımı, Havuzlama ve Çok Başlı Ağ Süreci Açıklaması:";
            lblExp->Font = gcnew System::Drawing::Font(L"Segoe UI", 9.5f, FontStyle::Bold);
            lblExp->ForeColor = Color::FromArgb(248, 250, 252);
            lblExp->Location = Point(20, 478);
            lblExp->AutoSize = true;
            this->Controls->Add(lblExp);

            txtExplanation = gcnew TextBox();
            txtExplanation->Location = Point(20, 502);
            txtExplanation->Size = System::Drawing::Size(890, 155);
            txtExplanation->Multiline = true;
            txtExplanation->ReadOnly = true;
            txtExplanation->ScrollBars = ScrollBars::Vertical;
            txtExplanation->BackColor = Color::FromArgb(15, 23, 42);
            txtExplanation->ForeColor = Color::FromArgb(226, 232, 240);
            txtExplanation->BorderStyle = BorderStyle::FixedSingle;
            txtExplanation->Font = gcnew System::Drawing::Font(L"Consolas", 8.8f);
            this->Controls->Add(txtExplanation);
        }

        FlowLayoutPanel^ CreateFlowPanel(int x, int y)
        {
            FlowLayoutPanel^ fp = gcnew FlowLayoutPanel();
            fp->Location = Point(x, y);
            fp->Size = System::Drawing::Size(425, 348);
            fp->AutoScroll = true;
            fp->BackColor = Color::FromArgb(17, 24, 39);
            fp->BorderStyle = BorderStyle::FixedSingle;
            return fp;
        }

        void AddFeatureCards(FlowLayoutPanel^ panel, int layerType, int count, int mapW, int mapH, int scale, String^ prefix, Color labelColor)
        {
            panel->SuspendLayout();
            for (int f = 0; f < count; f++) {
                Panel^ card = gcnew Panel();
                card->Size = System::Drawing::Size(94, 114);
                card->Margin = System::Windows::Forms::Padding(4);
                card->BackColor = Color::FromArgb(30, 41, 59);

                PictureBox^ pb = gcnew PictureBox();
                pb->Size = System::Drawing::Size(82, 82);
                pb->Location = Point(6, 6);
                pb->SizeMode = PictureBoxSizeMode::StretchImage;
                pb->BorderStyle = BorderStyle::FixedSingle;

                std::vector<unsigned char> bytes;
                if (layerType == 0) bytes = m_cnn->GetConv1FeatureMap(f);
                else if (layerType == 1) bytes = m_cnn->GetPool1FeatureMap(f);
                else if (layerType == 2) bytes = m_cnn->GetConv2FeatureMap(f);
                else bytes = m_cnn->GetPool2FeatureMap(f);

                pb->Image = Utils::CreateBitmapFromGrayscale(bytes.data(), mapW, mapH, scale);
                card->Controls->Add(pb);

                Label^ lbl = gcnew Label();
                lbl->Text = String::Format(L"{0} #{1}", prefix, f + 1);
                lbl->Location = Point(6, 92);
                lbl->AutoSize = true;
                lbl->Font = gcnew System::Drawing::Font(L"Segoe UI", 7.8f, FontStyle::Bold);
                lbl->ForeColor = labelColor;
                card->Controls->Add(lbl);

                panel->Controls->Add(card);
            }
            panel->ResumeLayout();
        }

        void PopulateFeatureMaps()
        {
            if (!m_cnn) return;

            int f1 = m_cnn->config.numFilters1;
            int f2 = m_cnn->config.numFilters2;
            int flatDim = m_cnn->flattenDim;
            int denseN = m_cnn->config.denseNeurons;

            lblConv1Title->Text = String::Format(L"Conv2D_1 + LeakyReLU ({0} Filtre, 28x28):", f1);
            lblPool1Title->Text = String::Format(L"MaxPool_1 ({0} Harita, 14x14):", f1);
            lblConv2Title->Text = String::Format(L"Conv2D_2 + LeakyReLU ({0} Filtre, 14x14):", f2);
            lblPool2Title->Text = String::Format(L"MaxPool_2 ({0} Harita, 7x7):", f2);

            Color cyanCol = Color::FromArgb(56, 189, 248);
            Color greenCol = Color::FromArgb(52, 211, 153);

            AddFeatureCards(flowConv1, 0, f1, 28, 28, 3, L"C1 Filtre", cyanCol);
            AddFeatureCards(flowPool1, 1, f1, 14, 14, 6, L"P1 Havuz", greenCol);
            AddFeatureCards(flowConv2, 2, f2, 14, 14, 6, L"C2 Filtre", cyanCol);
            AddFeatureCards(flowPool2, 3, f2, 7, 7, 12, L"P2 Havuz", greenCol);

            // Secili parametrelere gore dinamik aciklama metni
            txtExplanation->Text = String::Format(
                L"1. EVRİŞİM & HAVUZLAMA BLOĞU (Conv1 + MaxPool1):\r\n"
                L"   28x28 giriş görüntüsü {0} adet 3x3 filtre ile taranarak yatay/dikey kenar gibi temel öznitelikler çıkarılır.\r\n"
                L"   LeakyReLU aktivasyonu sonrası 2x2 MaxPooling uygulanarak boyut 28x28'den 14x14'e indirilir.\r\n\r\n"
                L"2. DERİN EVRİŞİM & HAVUZLAMA BLOĞU (Conv2 + MaxPool2):\r\n"
                L"   1. katmandan gelen {0} adet 14x14 harita, {1} adet 3x3 derin filtre ile işlenerek köşe, yay ve halka gibi\r\n"
                L"   üst düzey şekil birleşimleri yakalanır. İkinci 2x2 MaxPooling sonrası boyut 7x7'ye düşer (ötelenme değişmezliği).\r\n\r\n"
                L"3. FCN (TAM BAĞLANTILI) & ÇOK BAŞLI (MULTI-HEAD) SINIFLANDIRMA:\r\n"
                L"   Son havuzlama katmanından çıkan {1}x7x7 = {2} boyutlu vektör düzleştirilip (Flatten) {3} nöronlu ortak Dense\r\n"
                L"   katmana aktarılır. Buradan sonra Rakam Başlığı (10 sınıf) ve Harf Başlığı (26 sınıf) bağımsız Softmax üretir.",
                f1, f2, flatDim, denseN
            );
        }
    };
}
