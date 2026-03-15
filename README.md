# Imbalanced Classification & Neural Network
## Bank Customer Churn — AI Engineer Test

Repositori ini berisi jawaban lengkap soal tes posisi **AI Engineer** di PT Data Integrasi Inovasi.

---

## 📁 Struktur Repositori

```
├── Imbalanced Classification & NN - Completed.ipynb   # Notebook utama (lengkap dengan output)
├── Customer-Churn-Records-v2.csv                       # Dataset Bank Customer Churn
└── README.md
```

---

## 📊 Dataset

Dataset yang digunakan adalah [Bank Customer Churn](https://www.kaggle.com/datasets/radheshyamkollipara/bank-customer-churn) (versi modifikasi).

- **Total data:** 8.121 baris, 15 kolom
- **Target variable:** `Exited` (0 = tidak churn, 1 = churn)
- **Distribusi kelas:** 7.962 (Exited=0) vs 159 (Exited=1) → rasio ~50:1 (sangat imbalanced)
- **Fitur yang digunakan:** `EstimatedSalary` dan `Balance`

---

## 📝 Ringkasan Jawaban

### Soal 1 — Imbalanced Dataset
- Dibuat dataset dari `EstimatedSalary` dan `Balance` sebagai fitur, `Exited` sebagai target
- Fungsi `train_and_evaluate_with_oversampling` dilengkapi dengan StratifiedKFold (k=5)
- **Perbedaan approach 1d vs 1e:** Approach 1e melakukan oversampling sebelum CV sehingga terjadi *data leakage* — F1 macro menjadi 0.9889 (sangat optimis dan tidak realistis). Approach 1d yang benar hanya 0.4976 namun lebih jujur
- **StratifiedKFold** lebih cocok untuk imbalanced data karena mempertahankan proporsi kelas di setiap fold

### Soal 2 — Oversampling
| Metode | Mean Accuracy | Mean F1 macro | Mean Precision macro | Mean Recall macro |
|--------|:---:|:---:|:---:|:---:|
| Random Oversampler | 0.9636 | 0.4976 | 0.4976 | 0.4977 |
| SMOTE | 0.7195 | 0.4388 | 0.5020 | 0.5208 |

Random Oversampler unggul karena distribusi kelas minoritas tidak membentuk cluster yang jelas di feature space 2D, sehingga interpolasi SMOTE kurang efektif.

### Soal 3 — Undersampling
| Metode | Mean F1 macro |
|--------|:---:|
| NearMiss | 0.9117 |
| Random UnderSampler | 0.5140 |

NearMiss jauh lebih unggul karena memilih sampel mayoritas yang paling informatif (terdekat dengan kelas minoritas di decision boundary).

### Soal 4 — Cost-Sensitive Learning
| Class Weight | F1 macro | TP |
|---|:---:|:---:|
| Tanpa weights | 0.4906 | 0 |
| `{0:1, 1:2}` | 0.4901 | 0 |
| `{0:1, 1:99}` | 0.4895 | 0 |

Ketiga model tidak berhasil mendeteksi kelas minoritas (TP=0) karena hanya 2 fitur yang dipakai dan kedua kelas overlap hampir sempurna di feature space tersebut.

### Soal 5 — Neural Network dan Pipeline
| Model | F1 macro | F1 micro |
|---|:---:|:---:|
| MLP-A `(50, 40, 20)` | 0.4943 | 0.9775 |
| MLP-B `(100, 80)` | 0.4915 | 0.9628 |
| Pipeline SMOTE + MLP-A | 0.1841 | 0.2513 |
| Pipeline RUS + MLP-A | 0.2971 | 0.4364 |

**MLP-A** dipilih sebagai model terbaik. Arsitektur funnel (semakin mengecil) lebih cocok untuk dataset 2 fitur ini.

### Soal 6 — Teoritis Neural Network
- **Output layer multiclass:** Dibutuhkan **N neuron** (N = jumlah kelas) dengan aktivasi Softmax
- **`hidden_layer_sizes`:** Lebih banyak neuron/layer → kapasitas lebih besar namun risiko overfitting lebih tinggi
- **`learning_rate_init`:** Terlalu besar → diverge/tidak stabil; terlalu kecil → konvergensi lambat; nilai optimal dicari via hyperparameter tuning

---

## ⚙️ Environment

```
Python        3.10+
scikit-learn  1.x
imbalanced-learn (imblearn)
numpy
pandas
matplotlib
```

---

## 🚀 Cara Menjalankan

1. Clone repositori ini
2. Install dependencies: `pip install scikit-learn imbalanced-learn pandas numpy matplotlib`
3. Buka notebook: `jupyter notebook "Imbalanced Classification & NN - Completed.ipynb"`
4. Pastikan file `Customer-Churn-Records-v2.csv` berada di direktori yang sama dengan notebook
5. Jalankan semua cell secara berurutan

---

*Dikerjakan sebagai bagian dari seleksi posisi AI Engineer — PT Data Integrasi Inovasi*
