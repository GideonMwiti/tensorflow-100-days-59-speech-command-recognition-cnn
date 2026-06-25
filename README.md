# Project 59: Speech Command Recognition (CNN)

This project implements a **2D Convolutional Neural Network (CNN)** to classify spoken commands (*"yes"*, *"no"*, *"stop"*, and *"go"*) from 1-second audio clips. The pipeline synthesizes highly distinct human phonetic speech profiles, converts raw waveforms into Mel-Frequency Cepstral Coefficients (MFCCs) 2D spectrogram representations, and trains a CNN model.

---

## 1. Acoustic Phonetics & Theory

Speech recognition models must capture structural differences between phonetic features. By modeling speech phonemes, we represent:
1. **Fricatives (/s/)**: Produced by forcing air through a narrow channel, creating turbulent noise. In a spectrogram, this appears as unvoiced high-frequency energy bursts (usually above 4 kHz).
2. **Glides (/y/)**: Semivowels characterized by continuous transitions of vocal tract formants as they glide into vowel configurations.
3. **Nasals (/n/)**: Sound is modulated through the nasal cavity, producing a low-frequency nasal murmur around 250 Hz with lower amplitude due to structural absorption.
4. **Vowel Formants (/e/, /o/)**: Peaks in the frequency spectrum of the voice source, representing vocal tract resonances.
5. **Plosives (/t/, /g/)**: Formed by blocking the vocal tract followed by a sudden release of air, creating a silent gap (closure) followed by a transient burst.

### Mel-Frequency Cepstral Coefficients (MFCCs)
The Mel scale models the human auditory system's non-linear perception of pitch, which is more sensitive to lower frequencies than higher ones. The transformation from hertz ($f$) to mels ($m$) is given by:

$$m = 2595 \log_{10} \left(1 + \frac{f}{700}\right)$$

The sequence representation is extracted via:
1. **Pre-emphasis**: Boosting high frequencies to balance the spectral envelope:
   $$s'(n) = s(n) - \alpha s(n-1)$$
2. **Framing & Windowing**: Splitting signals into short overlapping segments (e.g., 25ms frames shifted by 10ms) and multiplying by a Hamming window to reduce spectral leakage.
3. **Power Spectrum**: Computing the Discrete Fourier Transform (DFT) magnitude squared.
4. **Mel Filterbank**: Multiplying the power spectrum by a set of overlapping triangular bandpass filters spaced along the Mel scale.
5. **Discrete Cosine Transform (DCT-II)**: Transforming log filterbank energies to cepstral coefficients to decorrelate features:
   $$C(n) = \sum_{k=0}^{K-1} L(k) \cos \left( \frac{\pi n (2k + 1)}{2K} \right)$$
   where $L(k)$ is the log energy of the $k$-th Mel filter, and $C(n)$ is the resulting $n$-th MFCC coefficient.

A 2D CNN slides filters across time frames and Mel coefficients to learn the temporal and spectral edges that define these phonemes.

---

## 2. Pipeline Architecture
1. **Speech Synthesizer**: Generates 1-second clips at $F_s = 16000$ Hz:
   - **"yes"**: /y/ glide (rising pitch and formants), /e/ vowel voicing, and high-frequency /s/ frication.
   - **"no"**: Soft /n/ nasal murmur (250 Hz) transitioning to falling diphthong vowel /o/.
   - **"stop"**: Sibilant /s/, closure silence, transient /t/ release burst, and vowel /o/.
   - **"go"**: Voicing pre-hum, /g/ release burst, and vowel /o/.
2. **Feature Extraction**: Converts waveforms into 2D matrices of shape `(TimeSteps, N_MFCC, 1)`.
3. **2D CNN Classifier**:
   - `Conv2D` layer (16 filters, $3 \times 3$, ReLU) + `MaxPooling2D` ($2 \times 2$)
   - `Conv2D` layer (32 filters, $3 \times 3$, ReLU) + `MaxPooling2D` ($2 \times 2$)
   - `Flatten` $\rightarrow$ `Dense` (64, ReLU) $\rightarrow$ `BatchNormalization` $\rightarrow$ `Dropout(0.35)` $\rightarrow$ `Dense` (4, Softmax).
4. **Visual Dashboard**: Automatically saves training curves, confusion matrix, and 2D spectrogram comparison to `speech_commands_results.png`.

---

## 3. How to Run
Run the pipeline to train the model and generate the evaluation dashboard:
```bash
python main.py
```

---

## Results

Upon execution, the script trains the model and outputs the following analysis dashboard:

![Speech Command Recognition Results](speech_commands_results.png)
