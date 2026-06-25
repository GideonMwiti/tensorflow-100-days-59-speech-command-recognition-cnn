import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

# ------------------------------------------------------------------ #
# Graceful imports for optional audio dependencies
# ------------------------------------------------------------------ #
try:
    import librosa
    LIBROSA_OK = True
except Exception:
    LIBROSA_OK = False

# ------------------------------------------------------------------ #
# Constants
# ------------------------------------------------------------------ #
CLASSES      = ["yes", "no", "stop", "go"]
SR           = 16000
DURATION     = 1.0  # seconds
N_MFCC       = 20
N_SAMPLES_PER_CLASS = 150

# ------------------------------------------------------------------ #
# High-Quality Synthesized Audio Generators for Speech Commands
# ------------------------------------------------------------------ #
def synthesize_command_wave(class_name, duration=DURATION, sr=SR, rng=None):
    if rng is None:
        rng = np.random.RandomState()
        
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    signal = np.zeros_like(t)
    
    if class_name == "yes":
        # /y/ -> /e/ -> /s/
        # 1. /y/ glide (0.05 to 0.2s): rising pitch F0 = 130 -> 150 Hz
        # Formants: F1 around 300 -> 500 Hz, F2 around 2000 -> 1800 Hz
        # 2. /e/ vowel (0.2 to 0.5s): F0 = 150 -> 130 Hz. F1=500 Hz, F2=1800 Hz
        # 3. /s/ fricative (0.5 to 0.9s): unvoiced high frequency bandpass-like noise (4000-8000 Hz)
        
        voicing_mask = (t >= 0.05) & (t < 0.5)
        fric_mask = (t >= 0.5) & (t < 0.9)
        
        # Voiced part (/y/ -> /e/)
        t_voiced = t[voicing_mask]
        if len(t_voiced) > 0:
            f0 = 130.0 + 20.0 * np.minimum(1.0, (t_voiced - 0.05) / 0.15)
            f1 = 300.0 + 200.0 * np.minimum(1.0, (t_voiced - 0.05) / 0.15)
            f2 = 2000.0 - 200.0 * np.minimum(1.0, (t_voiced - 0.05) / 0.15)
            
            phase0 = 2.0 * np.pi * np.cumsum(f0) / sr
            vocal = np.sin(phase0)
            vocal += 0.5 * np.sin(2.0 * np.pi * np.cumsum(f1) / sr)
            vocal += 0.3 * np.sin(2.0 * np.pi * np.cumsum(f2) / sr)
            
            env_voiced = np.ones_like(t_voiced)
            env_voiced = np.minimum(env_voiced, (t_voiced - 0.05) * 20.0)  # Attack
            env_voiced = np.minimum(env_voiced, (0.5 - t_voiced) * 10.0)   # Decay
            signal[voicing_mask] = vocal * env_voiced
            
        # Unvoiced part (/s/)
        t_fric = t[fric_mask]
        if len(t_fric) > 0:
            noise = rng.normal(0, 1.0, len(t_fric))
            # High-pass filter via finite difference to simulate /s/ noise
            noise = noise - 0.95 * np.concatenate([[0], noise[:-1]])
            env_fric = np.ones_like(t_fric)
            env_fric = np.minimum(env_fric, (t_fric - 0.5) * 30.0)
            env_fric = np.minimum(env_fric, (0.9 - t_fric) * 15.0)
            signal[fric_mask] = noise * env_fric * 0.7
            
    elif class_name == "no":
        # /n/ -> /o/
        # 1. Nasal consonant /n/ (0.05 to 0.3s): low frequency, low amplitude
        # F0 = 120 Hz. F1 = 250 Hz (nasal murmur)
        # 2. Vowel /o/ (0.3 to 0.85s): F0 = 120 -> 95 Hz. F1: 600 -> 450 Hz, F2: 1100 -> 900 Hz
        
        voicing_mask = (t >= 0.05) & (t < 0.85)
        t_voiced = t[voicing_mask]
        if len(t_voiced) > 0:
            is_n = t_voiced < 0.3
            is_o = t_voiced >= 0.3
            
            f0 = np.zeros_like(t_voiced)
            f0[is_n] = 120.0
            f0[is_o] = 120.0 - 25.0 * (t_voiced[is_o] - 0.3) / 0.55
            
            phase0 = 2.0 * np.pi * np.cumsum(f0) / sr
            
            formants = np.zeros_like(t_voiced)
            # n part
            formants[is_n] = 0.8 * np.sin(2.0 * np.pi * 250.0 * t_voiced[is_n])
            # o part
            t_o = t_voiced[is_o]
            f1 = 600.0 - 150.0 * (t_o - 0.3) / 0.55
            f2 = 1100.0 - 200.0 * (t_o - 0.3) / 0.55
            formants[is_o] = (np.sin(2.0 * np.pi * np.cumsum(f1) / sr) + 
                              0.5 * np.sin(2.0 * np.pi * np.cumsum(f2) / sr))
            
            vocal = np.sin(phase0) + 0.5 * formants
            
            env = np.ones_like(t_voiced)
            env[is_n] = 0.35 * np.minimum(1.0, (t_voiced[is_n] - 0.05) * 30.0)
            env[is_o] = np.minimum(1.0, (0.85 - t_voiced[is_o]) * 10.0)
            signal[voicing_mask] = vocal * env
            
    elif class_name == "stop":
        # /s/ -> /t/ gap -> /t/ release -> /o/ -> /p/ gap
        # 1. /s/ sibilant (0.05 to 0.28s)
        # 2. Closure gap /t/ (0.28 to 0.35s): silent
        # 3. Release burst /t/ (0.35 to 0.38s): short transient noise
        # 4. Vowel /o/ (0.38 to 0.75s): voiced, formants F1=700 Hz, F2=1200 Hz
        
        s_mask = (t >= 0.05) & (t < 0.28)
        burst_mask = (t >= 0.35) & (t < 0.38)
        vowel_mask = (t >= 0.38) & (t < 0.75)
        
        # /s/ part
        t_s = t[s_mask]
        if len(t_s) > 0:
            noise = rng.normal(0, 0.8, len(t_s))
            noise = noise - 0.95 * np.concatenate([[0], noise[:-1]])
            env_s = np.minimum(1.0, (t_s - 0.05) * 30.0) * np.minimum(1.0, (0.28 - t_s) * 30.0)
            signal[s_mask] = noise * env_s * 0.6
            
        # Burst /t/ part
        t_b = t[burst_mask]
        if len(t_b) > 0:
            noise = rng.normal(0, 1.2, len(t_b))
            env_b = np.exp(-120.0 * (t_b - 0.35))
            signal[burst_mask] = noise * env_b * 0.8
            
        # Vowel /o/ part
        t_v = t[vowel_mask]
        if len(t_v) > 0:
            f0 = 135.0 - 25.0 * (t_v - 0.38) / 0.37
            f1 = 700.0 * np.ones_like(t_v)
            f2 = 1200.0 * np.ones_like(t_v)
            
            phase0 = 2.0 * np.pi * np.cumsum(f0) / sr
            vocal = np.sin(phase0)
            vocal += 0.5 * np.sin(2.0 * np.pi * np.cumsum(f1) / sr)
            vocal += 0.3 * np.sin(2.0 * np.pi * np.cumsum(f2) / sr)
            
            env_v = np.ones_like(t_v)
            env_v = np.minimum(env_v, (t_v - 0.38) * 40.0)
            env_v = np.minimum(env_v, (0.75 - t_v) * 15.0)
            signal[vowel_mask] = vocal * env_v
            
    else: # "go"
        # /g/ release -> /o/
        # 1. Pre-voicing hum /g/ (0.05 to 0.15s): low amplitude hum
        # 2. Release burst /g/ (0.15 to 0.18s): short transient low-pass burst
        # 3. Vowel /o/ (0.18 to 0.8s)
        
        hum_mask = (t >= 0.05) & (t < 0.15)
        burst_mask = (t >= 0.15) & (t < 0.18)
        vowel_mask = (t >= 0.18) & (t < 0.8)
        
        # Hum /g/
        t_h = t[hum_mask]
        if len(t_h) > 0:
            signal[hum_mask] = 0.25 * np.sin(2.0 * np.pi * 90.0 * t_h)
            
        # Burst /g/
        t_b = t[burst_mask]
        if len(t_b) > 0:
            noise = rng.normal(0, 0.7, len(t_b))
            noise = np.convolve(noise, [0.4, 0.4, 0.2], mode='same')
            env_b = np.exp(-80.0 * (t_b - 0.15))
            signal[burst_mask] = noise * env_b * 0.5
            
        # Vowel /o/
        t_v = t[vowel_mask]
        if len(t_v) > 0:
            f0 = 145.0 - 35.0 * (t_v - 0.18) / 0.62
            f1 = 500.0 - 100.0 * (t_v - 0.18) / 0.62
            f2 = 1000.0 - 150.0 * (t_v - 0.18) / 0.62
            
            phase0 = 2.0 * np.pi * np.cumsum(f0) / sr
            vocal = np.sin(phase0)
            vocal += 0.5 * np.sin(2.0 * np.pi * np.cumsum(f1) / sr)
            vocal += 0.3 * np.sin(2.0 * np.pi * np.cumsum(f2) / sr)
            
            env_v = np.ones_like(t_v)
            env_v = np.minimum(env_v, (t_v - 0.18) * 35.0)
            env_v = np.minimum(env_v, (0.8 - t_v) * 8.0)
            signal[vowel_mask] = vocal * env_v
            
    # Rescale signal amplitude
    peak = np.max(np.abs(signal))
    if peak > 0:
        signal /= peak
        
    return signal.astype(np.float32)

# ------------------------------------------------------------------ #
# Mel-Frequency Cepstral Coefficients Extractor (Pure-Numpy)
# ------------------------------------------------------------------ #
def extract_mfcc_numpy(signal, sr=SR, n_mfcc=N_MFCC):
    frame_len = int(0.025 * sr)
    hop_len   = int(0.010 * sr)
    n_fft     = 512
    n_filters = 40
    pre_emph  = 0.97
    
    # 1. Pre-emphasis
    emph = np.concatenate([[signal[0]], signal[1:] - pre_emph * signal[:-1]])
    
    # 2. Framing
    n_frm  = 1 + (len(emph) - frame_len) // hop_len
    if n_frm <= 0:
        return np.zeros((1, n_mfcc), dtype=np.float32)
        
    frames = np.stack([emph[i*hop_len : i*hop_len+frame_len] * np.hamming(frame_len)
                       for i in range(n_frm)])
                       
    # 3. Power Spectrum
    pow_sp = np.abs(np.fft.rfft(frames, n=n_fft)) ** 2
    
    # 4. Mel Filterbank
    def hz2mel(h): return 2595.0 * np.log10(1.0 + h / 700.0)
    def mel2hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    
    mel_pts = np.linspace(hz2mel(0.0), hz2mel(sr / 2.0), n_filters + 2)
    hz_pts  = mel2hz(mel_pts)
    bins    = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    
    fb = np.zeros((n_filters, n_fft // 2 + 1))
    for m in range(1, n_filters + 1):
        lo, cen, hi = bins[m-1], bins[m], bins[m+1]
        for k in range(lo, cen):
            if cen > lo: fb[m-1, k] = (k - lo) / (cen - lo)
        for k in range(cen, hi):
            if hi > cen: fb[m-1, k] = (hi - k) / (hi - cen)
            
    # Apply filterbank
    mel_sp = np.dot(pow_sp, fb.T)
    mel_sp = np.where(mel_sp == 0, 1e-10, mel_sp)
    log_ml = np.log(mel_sp)
    
    # 5. Discrete Cosine Transform (DCT-II Orthonormal)
    N   = log_ml.shape[1]
    k   = np.arange(n_mfcc, dtype=np.float64)
    n   = np.arange(N, dtype=np.float64)
    cos = np.cos(np.pi * k[:, None] * (2.0 * n[None, :] + 1) / (2.0 * N))
    out = np.dot(log_ml, cos.T)
    out[:, 0]  *= np.sqrt(1.0 / (4.0 * N))
    out[:, 1:] *= np.sqrt(1.0 / (2.0 * N))
    
    return out.astype(np.float32)

# ------------------------------------------------------------------ #
# Unified Feature Extraction Wrapper
# ------------------------------------------------------------------ #
def extract_mfcc_sequence(signal, sr=SR, n_mfcc=N_MFCC):
    if LIBROSA_OK:
        # Match hop size of 10ms (160 samples at 16000 Hz)
        mfccs = librosa.feature.mfcc(y=signal.astype(np.float32), sr=sr, n_mfcc=n_mfcc,
                                     n_fft=512, hop_length=160)
        return mfccs.T.astype(np.float32)
    else:
        return extract_mfcc_numpy(signal, sr=sr, n_mfcc=n_mfcc)

# ------------------------------------------------------------------ #
# Main Entry Point
# ------------------------------------------------------------------ #
def main():
    print("====================================================")
    print("Project 59: Speech Command Recognition (CNN)")
    print("====================================================")
    print(f"  librosa     : {'available' if LIBROSA_OK else 'NOT installed (using Numpy fallback)'}\n")

    # 1. Synthesize Speech Audio Dataset
    print("Step 1: Generating synthetic speech commands database...")
    rng = np.random.RandomState(42)
    audio_data, labels = [], []
    
    for c_idx, class_name in enumerate(CLASSES):
        for _ in range(N_SAMPLES_PER_CLASS):
            sig = synthesize_command_wave(class_name, duration=DURATION, rng=rng)
            # Add minor volume perturbation
            sig *= rng.uniform(0.75, 1.0)
            # Add minor Gaussian channel noise
            sig += rng.normal(0, 0.005, len(sig))
            
            audio_data.append(sig)
            labels.append(c_idx)
            
    # Extract sequential features: shape will be (samples, timesteps, n_mfcc, 1)
    temp_feat = extract_mfcc_sequence(audio_data[0])
    time_steps = temp_feat.shape[0]
    
    X = np.zeros((len(audio_data), time_steps, N_MFCC, 1), dtype=np.float32)
    for idx, wave in enumerate(audio_data):
        feat = extract_mfcc_sequence(wave)
        # Handle shape boundary differences due to rounding offsets
        min_steps = min(time_steps, feat.shape[0])
        X[idx, :min_steps, :, 0] = feat[:min_steps, :]
        
    y = np.array(labels, dtype=np.int32)
    print(f"  Spectrogram Tensor Shape: {X.shape}")
    print(f"  Classes                 : {CLASSES}\n")

    # 2. Train/Val/Test Stratified Split
    def strat_split(X_data, y_data, ratio, seed):
        rng_split = np.random.RandomState(seed)
        tr_idx, te_idx = [], []
        for c in np.unique(y_data):
            idx = rng_split.permutation(np.where(y_data == c)[0])
            n = max(1, int(len(idx) * ratio))
            te_idx.extend(idx[:n])
            tr_idx.extend(idx[n:])
        return X_data[tr_idx], X_data[te_idx], y_data[tr_idx], y_data[te_idx]

    X_tv, X_test, y_tv, y_test = strat_split(X, y, 0.20, 101)
    X_train, X_val, y_train, y_val = strat_split(X_tv, y_tv, 0.15, 202)
    
    # 3. Z-Score Spectrogram Normalization
    mean_val = X_train.mean(axis=(0, 1, 2), keepdims=True)
    std_val  = X_train.std(axis=(0, 1, 2), keepdims=True)
    std_val  = np.where(std_val == 0, 1.0, std_val)
    
    X_train = (X_train - mean_val) / std_val
    X_val   = (X_val - mean_val) / std_val
    X_test  = (X_test - mean_val) / std_val
    
    print(f"Splits: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}\n")

    # 4. Build & Train 2D CNN Network
    print("Step 2: Constructing 2D CNN Speech Command Classifier...")
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(time_steps, N_MFCC, 1)),
        tf.keras.layers.Conv2D(16, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.2),
        
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.25),
        
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.35),
        tf.keras.layers.Dense(len(CLASSES), activation='softmax')
    ], name="SpeechCommandsCNN")
    
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    model.summary()

    EPOCHS, BATCH_SIZE = 25, 32
    print(f"\nStep 3: Training 2D CNN for {EPOCHS} epochs...")
    history = model.fit(X_train, y_train,
                        epochs=EPOCHS,
                        batch_size=BATCH_SIZE,
                        validation_data=(X_val, y_val),
                        shuffle=True,
                        verbose=1)

    # Save model
    model_path = "speech_commands_cnn_model.keras"
    model.save(model_path)
    print(f"\n[OK] Model saved as '{model_path}'")

    # Evaluate model
    _, test_acc = model.evaluate(X_test, y_test, verbose=0)
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print(f"[OK] Evaluation Test Accuracy: {test_acc*100:.1f}%\n")

    # 5. Draw Results Grid Dashboard
    print("Step 4: Drawing results dashboard...")
    fig = plt.figure(figsize=(16, 12))
    gs  = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.30)

    # ── Panel 1: Accuracy & Loss Curves ──
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(history.history['accuracy'], color='#2ecc71', linewidth=2, label='Train Acc')
    ax1.plot(history.history['val_accuracy'], color='#3498db', linewidth=2, label='Val Acc')
    ax1.axhline(test_acc, color='#e74c3c', linestyle='--', label=f'Test Acc: {test_acc*100:.1f}%')
    ax1.set_title("CNN Accuracy Convergence", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend(fontsize=9, loc='lower right')
    ax1.grid(True, linestyle='--', alpha=0.5)

    # ── Panel 2: Confusion Matrix ──
    ax2 = fig.add_subplot(gs[0, 1])
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int32)
    for true, pred in zip(y_test, y_pred):
        cm[true, pred] += 1
        
    im = ax2.imshow(cm, cmap='Blues', interpolation='nearest')
    ax2.set_title("Speech Commands Confusion Matrix", fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=ax2)
    tick_marks = np.arange(len(CLASSES))
    ax2.set_xticks(tick_marks)
    ax2.set_xticklabels(CLASSES, rotation=20, ha='right', fontsize=9)
    ax2.set_yticks(tick_marks)
    ax2.set_yticklabels(CLASSES, fontsize=9)
    ax2.set_xlabel('Predicted Command', fontweight='bold')
    ax2.set_ylabel('True Command', fontweight='bold')
    
    # Annotate CM numbers
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            color = "white" if cm[i, j] > np.max(cm)/2 else "black"
            ax2.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center", color=color, fontweight='bold')

    # ── Panel 3: Visual 2D MFCC spectrogram comparison across commands ──
    ax3 = fig.add_subplot(gs[1, 0])
    
    # Extract one sample spectrogram from each class
    spec_yes   = X_test[y_test == 0][0][:, :, 0]
    spec_no    = X_test[y_test == 1][0][:, :, 0]
    spec_stop  = X_test[y_test == 2][0][:, :, 0]
    spec_go    = X_test[y_test == 3][0][:, :, 0]
    
    # Stack them side by side with spacer columns
    spacer = np.zeros((time_steps, 8))
    full_visual = np.hstack([spec_yes, spacer, spec_no, spacer, spec_stop, spacer, spec_go])
    
    im3 = ax3.imshow(full_visual.T, aspect='auto', cmap='magma', origin='lower')
    ax3.set_title("2D Spectrogram Textures (Yes | No | Stop | Go)", fontsize=12, fontweight='bold')
    ax3.set_xlabel("Time Frame Step")
    ax3.set_ylabel("MFCC Filter Index")
    
    # Annotate separators
    w = spec_yes.shape[0]
    ax3.axvline(w, color='white', linestyle='--', alpha=0.8)
    ax3.axvline(2*w + 8, color='white', linestyle='--', alpha=0.8)
    ax3.axvline(3*w + 16, color='white', linestyle='--', alpha=0.8)

    # ── Panel 4: 2D CNN Architecture Schematic ──
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis('off')
    ax4.set_xlim(0, 10)
    ax4.set_ylim(0, 10)
    ax4.set_title("CNN 2D Speech Recognition Processing Pipeline", fontsize=12, fontweight='bold')

    # Draw boxes for sequence workflow
    boxes = [
        (5.0, 9.2, "2D Spectrogram Input", f"[{time_steps} x {N_MFCC} x 1] Tensor", "#34495e"),
        (5.0, 7.2, "Conv2D (16 Filters, 3x3) + MaxPool", "Phoneme & Fricative Edge Detection", "#2980b9"),
        (5.0, 5.2, "Conv2D (32 Filters, 3x3) + MaxPool", "Temporal Acoustic Pattern Synthesis", "#8e44ad"),
        (5.0, 3.2, "Flatten & Fully Connected L2", "Feature Dense Projection", "#27ae60"),
        (5.0, 1.2, "Speech Command Output", "Softmax outputs [yes, no, stop, go]", "#d35400")
    ]
    for x, y_coord, title, desc, color in boxes:
        ax4.add_patch(mpatches.FancyBboxPatch(
            (x - 3.8, y_coord - 0.65), 7.6, 1.3,
            boxstyle="round,pad=0.08", facecolor=color, alpha=0.15, edgecolor=color, linewidth=2.0))
        ax4.text(x, y_coord + 0.15, title, ha='center', va='center', fontsize=10.0, color=color, fontweight='bold')
        ax4.text(x, y_coord - 0.35, desc, ha='center', va='center', fontsize=8.0, color='#444444')
        if y_coord > 2.0:
            ax4.annotate('', xy=(x, y_coord - 0.73), xytext=(x, y_coord - 1.48),
                         arrowprops=dict(arrowstyle="->", color="#95a5a6", lw=2.0))

    fig.suptitle("Project 59: Speech Command Recognition (CNN)\n"
                 f"Convolutional Neural Network (CNN)  |  Test Set Accuracy: {test_acc*100:.1f}%",
                 fontsize=14, fontweight='bold', color='#2c3e50')
                 
    output_filename = "speech_commands_results.png"
    plt.savefig(output_filename, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"[OK] Evaluation dashboard saved as '{output_filename}'")
    print("====================================================")


if __name__ == "__main__":
    main()
