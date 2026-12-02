from __future__ import annotations

#-----training and validation parameters-----
K = 3
L = 0
g = 3
HOP = 1024
threshold = 0.511
validation_track = "Prelude-in-E-Minor-Nr-4.wav"
dataset_file = "./traindata.npz"
RANDOM_SEED = 42
#--------------------------------------------

import os
# TensorFlow configuration (before importing TensorFlow)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_DETERMINISTIC_OPS"] = "1"

import tensorflow as tf
from typing import Union
import numpy as np
import librosa
import pretty_midi
from pathlib import Path
import scipy
from scipy.ndimage import label
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import find_peaks
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)
ArrayLike = Union[np.ndarray, list]
tf.config.experimental.enable_op_determinism()

def exponential_temporal_weights(radius, decay=2.0, normalize=True):
    """
    Construct an exponential temporal weighting profile.

    weights[d] corresponds to the temporal distance d.
    weights[0] is always zero.
    """
    if radius < 0:
        raise ValueError("radius must be nonnegative.")
    if decay <= 0:
        raise ValueError("decay must be positive.")

    weights = np.zeros(radius + 1, dtype=np.float64)

    if radius > 0:
        lags = np.arange(1, radius + 1)
        weights[1:] = np.exp(-lags / decay)

        if normalize:
            weights[1:] /= weights[1:].sum()

    return weights


def make_pitch_cross_weights(midi_notes, interval_weights):
    """
    Construct a pitch-dependent cross-correlation matrix.

    interval_weights:
        Dictionary mapping pitch intervals (in semitones) to
        penalty weights.

        For example:
            {0: 1.0, 4: 0.5, 7: 0.5}

        This assigns weights to octave, major-third and
        perfect-fifth relationships.

    The resulting matrix is symmetric and has a zero diagonal.
    """
    midi_notes = np.asarray(midi_notes)

    if midi_notes.ndim != 1:
        raise ValueError("midi_notes must be one-dimensional.")

    n = len(midi_notes)
    C = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(i + 1, n):
            interval = abs(int(midi_notes[i]) - int(midi_notes[j])) % 12

            # Account for the symmetric interval.
            if interval not in interval_weights:
                interval = (12 - interval) % 12

            weight = interval_weights.get(interval, 0.0)

            C[i, j] = weight
            C[j, i] = weight

    return C

def med_filter(X, sz=5):
  X_r = np.zeros(X.shape)
  for i in range(X.shape[0]):
    X_r[i,:] = scipy.ndimage.median_filter(X[i,:], size=sz, cval=0, mode='constant')
  return X_r

def make_pitch_cross_weights_v2(
    midi_notes,
    *,
    close_weight=0.15,
    close_range=4,
    close_decay=2.0,
    interval_weights=None,
    normalize=True
):
    """
    Construct a pitch decorrelation matrix.

    Combines:
      1. Local pitch proximity penalties.
      2. Harmonic interval penalties.

    Returns a symmetric matrix with zero diagonal.
    """

    midi_notes = np.asarray(midi_notes, dtype=np.int64)

    if interval_weights is None:
        interval_weights = {
            0: 0.25,   # Octaves
            4: 0.10,   # Major thirds
            7: 0.10,   # Perfect fifths
        }

    n = len(midi_notes)
    C = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(i + 1, n):

            distance = abs(int(midi_notes[i]) - int(midi_notes[j]))

            # Local pitch proximity
            if distance <= close_range:
                local_penalty = (
                    close_weight *
                    np.exp(-distance / close_decay)
                )
            else:
                local_penalty = 0.0

            # Harmonic interval penalty
            interval = distance % 12

            harmonic_penalty = interval_weights.get(
                interval,
                interval_weights.get((12 - interval) % 12, 0.0)
            )

            weight = local_penalty + harmonic_penalty

            C[i, j] = weight
            C[j, i] = weight

    np.fill_diagonal(C, 0.0)

    # Normalize the maximum row sum.
    if normalize:
        row_sums = C.sum(axis=1)
        scale = max(row_sums.max(), 1e-12)
        C /= scale

    return C

def enforce_min_duration(B, min_len=10):
    for q in range(B.shape[0]):
        labels, n = label(B[q])
        for i in range(1, n+1):
            if np.sum(labels == i) < min_len:
                B[q][labels == i] = 0
    return B

def normalize_NMF(W,H):
  W_c = W.copy()
  H_c = H.copy()
  for i in range(W_c.shape[1]):
    c = np.sum(W_c[:,i])
    W_c[:,i] /= c 
    H_c[i,:] *= c
  return (W_c,H_c)

def _tf_temporal_product(H, V):
    """TensorFlow equivalent of the NumPy _temporal_product helper."""
    if V.shape.rank == 1:
        T = H.shape[1]
        result = tf.zeros_like(H)

        # V[lag] is the weight for both directions at temporal lag `lag`.
        for lag in range(1, min(int(V.shape[0]), int(T))):
            weight = V[lag]
            left = tf.concat(
                [tf.zeros_like(H[:, :lag]), weight * H[:, :-lag]],
                axis=1,
            )
            right = tf.concat(
                [weight * H[:, lag:], tf.zeros_like(H[:, :lag])],
                axis=1,
            )
            result = result + left
            result = result + right

        return result

    return tf.matmul(H, V)

def _tf_beta_divergence(X, Y, r, eps):
    """Bregman divergence for phi''(x) = x**(-r), as in the NumPy version."""
    Y = tf.maximum(Y, eps)

    if np.isclose(r, 0.0):
        return 0.5 * tf.reduce_sum(tf.square(X - Y))

    if np.isclose(r, 1.0):
        positive = X > 0.0
        safe_ratio = tf.where(positive, X / Y, tf.ones_like(X))
        x_log_ratio = tf.where(
            positive,
            X * tf.math.log(safe_ratio),
            tf.zeros_like(X),
        )
        return tf.reduce_sum(x_log_ratio - X + Y)

    if np.isclose(r, 2.0):
        X_safe = tf.maximum(X, eps)
        ratio = X_safe / Y
        return tf.reduce_sum(ratio - tf.math.log(ratio) - 1.0)

    beta = 2.0 - r
    return tf.reduce_sum(
        (
            tf.pow(X, beta)
            + (beta - 1.0) * tf.pow(Y, beta)
            - beta * X * tf.pow(Y, beta - 1.0)
        )
        / (beta * (beta - 1.0))
    )

def regularized_nmf_tf(
    X,
    n_components=None,
    *,
    W_init=None,
    H_init=None,
    # Divergence
    divergence="euclidean",
    r=None,
    # Sparsity regularization
    mu1=0.0,
    p=1.0,
    # Cross-correlation regularization
    mu2=0.0,
    cross_weights=None,
    # Temporal regularization
    mu3=0.0,
    temporal_weights=None,
    temporal_exponential=False,
    # Optimization
    update="both",
    normalize_W=True,
    max_iter=300,
    tol=1e-5,
    random_state=None,
    eps=1e-10,
    return_history=False,
):
    """
    TensorFlow/GPU implementation of regularized NMF.

    The public arguments, defaults, update equations, initialization,
    convergence test, and return structure match regularized_nmf() from
    the NumPy implementation. Computation uses float64 to minimize
    numerical differences from that implementation.

    Parameters and return values have the same meaning as regularized_nmf.
    W and H are returned as NumPy float64 arrays.
    """
    # -------------------------------------------------------
    # Input validation (kept equivalent to the NumPy version)
    # -------------------------------------------------------
    X_np = np.asarray(X, dtype=np.float64)

    if X_np.ndim != 2:
        raise ValueError("X must be a two-dimensional matrix.")

    if not np.all(np.isfinite(X_np)):
        raise ValueError("X contains NaN or infinite values.")

    if np.any(X_np < 0):
        raise ValueError("X must be nonnegative.")

    F, T = X_np.shape

    if F == 0 or T == 0:
        raise ValueError("X must not have empty dimensions.")

    if not 0 < p < 2:
        raise ValueError("p must satisfy 0 < p < 2.")

    if min(mu1, mu2, mu3) < 0:
        raise ValueError("Regularization coefficients must be nonnegative.")

    if max_iter < 1:
        raise ValueError("max_iter must be positive.")

    if tol < 0:
        raise ValueError("tol must be nonnegative.")

    if eps <= 0:
        raise ValueError("eps must be positive.")

    update = update.lower()

    if update not in ("both", "h", "w"):
        raise ValueError("update must be 'both', 'H' or 'W'.")

    # -------------------------------------------------------
    # Divergence parameter
    # -------------------------------------------------------
    if r is None:
        divergence_map = {
            "euclidean": 0.0,
            "kl": 1.0,
            "is": 2.0,
            "itakura-saito": 2.0,
        }

        if divergence.lower() not in divergence_map:
            raise ValueError(
                "divergence must be 'euclidean', 'kl' or 'is'."
            )

        r = divergence_map[divergence.lower()]

    r = float(r)

    if not 0 <= r <= 2:
        raise ValueError("r must belong to [0, 2].")

    # -------------------------------------------------------
    # Initialization: deliberately use the same NumPy RNG as
    # the reference implementation, then transfer to TensorFlow.
    # -------------------------------------------------------
    rng = np.random.default_rng(random_state)

    if W_init is None:
        if n_components is None:
            raise ValueError("Provide either n_components or W_init.")

        K = int(n_components)

        if K < 1:
            raise ValueError("n_components must be positive.")

        W_np = rng.random((F, K)) + eps

    else:
        W_np = np.asarray(W_init, dtype=np.float64).copy()

        if W_np.ndim != 2 or W_np.shape[0] != F:
            raise ValueError("W_init has an incompatible shape.")

        K = W_np.shape[1]

        if n_components is not None and n_components != K:
            raise ValueError("n_components does not match W_init.")

        if np.any(W_np < 0) or not np.all(np.isfinite(W_np)):
            raise ValueError("W_init must be finite and nonnegative.")

    if H_init is None:
        H_np = None
    else:
        H_np = np.asarray(H_init, dtype=np.float64).copy()

        if H_np.shape != (K, T):
            raise ValueError(f"H_init must have shape ({K}, {T}).")

        if np.any(H_np < 0) or not np.all(np.isfinite(H_np)):
            raise ValueError("H_init must be finite and nonnegative.")

    # Initial W normalization has the same semantics as the NumPy version.
    if normalize_W:
        scales = np.maximum(np.linalg.norm(W_np, axis=0), eps)
        W_np /= scales[None, :]

        if H_np is not None:
            H_np *= scales[:, None]

    if H_np is None:
        H_np = rng.random((K, T)) + eps

    # -------------------------------------------------------
    # Validate regularization matrices and retain them as NumPy
    # arrays until conversion to float64 TensorFlow tensors.
    # -------------------------------------------------------
    C_np = None

    if mu2 > 0:
        if cross_weights is None:
            raise ValueError(
                "cross_weights must be provided when mu2 > 0."
            )

        C_np = np.asarray(cross_weights, dtype=np.float64).copy()

        if C_np.shape != (K, K):
            raise ValueError(
                f"cross_weights must have shape ({K}, {K})."
            )

        if not np.all(np.isfinite(C_np)) or np.any(C_np < 0):
            raise ValueError(
                "cross_weights must be finite and nonnegative."
            )

        if not np.allclose(C_np, C_np.T, atol=1e-8):
            raise ValueError("cross_weights must be symmetric.")

        C_np = 0.5 * (C_np + C_np.T)
        np.fill_diagonal(C_np, 0.0)

    V_np = None

    if mu3 > 0:
        if temporal_weights is None:
            raise ValueError(
                "temporal_weights must be provided when mu3 > 0."
            )

        V_np = np.asarray(temporal_weights, dtype=np.float64).copy()

        if not np.all(np.isfinite(V_np)) or np.any(V_np < 0):
            raise ValueError(
                "temporal_weights must be finite and nonnegative."
            )

        if V_np.ndim == 1:
            V_np[0] = 0.0

        elif V_np.ndim == 2:
            if V_np.shape != (T, T):
                raise ValueError(
                    f"2D temporal_weights must have shape ({T}, {T})."
                )

            if not np.allclose(V_np, V_np.T, atol=1e-8):
                raise ValueError(
                    "A dense temporal weighting matrix must be symmetric."
                )

            V_np = 0.5 * (V_np + V_np.T)
            np.fill_diagonal(V_np, 0.0)

        else:
            raise ValueError("temporal_weights must be 1D or 2D.")

    # -------------------------------------------------------
    # Select device and move all calculation arrays to TF.
    # Explicit placement uses the GPU if TensorFlow detects one.
    # -------------------------------------------------------
    device = "/GPU:0" if tf.config.list_physical_devices("GPU") else "/CPU:0"

    with tf.device(device):
        tf_dtype = tf.float64
        eps_tf = tf.constant(eps, dtype=tf_dtype)

        X_tf = tf.convert_to_tensor(X_np, dtype=tf_dtype)
        W_tf = tf.convert_to_tensor(W_np, dtype=tf_dtype)
        H_tf = tf.convert_to_tensor(H_np, dtype=tf_dtype)

        C_tf = (
            tf.convert_to_tensor(C_np, dtype=tf_dtype)
            if C_np is not None
            else None
        )
        V_tf = (
            tf.convert_to_tensor(V_np, dtype=tf_dtype)
            if V_np is not None
            else None
        )

        def calculate_objective(W, H):
            Y = tf.maximum(tf.matmul(W, H), eps_tf)
            loss = _tf_beta_divergence(X_tf, Y, r, eps_tf)

            if mu1 > 0:
                loss = loss + mu1 * tf.reduce_sum(tf.pow(H, p))

            if mu2 > 0:
                HHt = tf.matmul(H, H, transpose_b=True)
                loss = loss + mu2 * tf.reduce_sum(C_tf * HHt)

            if mu3 > 0:
                HV = _tf_temporal_product(H, V_tf)
                beta3 = -mu3 * tf.reduce_sum(H * HV)

                if temporal_exponential:
                    temporal_term = tf.exp(
                        tf.clip_by_value(beta3, -50.0, 50.0)
                    )
                else:
                    temporal_term = beta3

                loss = loss + temporal_term

            return loss

        # Compile one complete iteration as a TensorFlow graph. This avoids
        # Python dispatch for every matrix operation in every iteration.
        @tf.function(autograph=False, reduce_retracing=True)
        def optimization_step(W, H):
            # ===============================================
            # Update W
            # ===============================================
            if update in ("both", "w"):
                Y = tf.maximum(tf.matmul(W, H), eps_tf)

                X_weighted = X_tf * tf.pow(Y, -r)
                Y_weighted = tf.pow(Y, 1.0 - r)

                numerator_W = tf.matmul(
                    X_weighted, H, transpose_b=True
                )
                denominator_W = tf.matmul(
                    Y_weighted, H, transpose_b=True
                )

                W = W * (
                    tf.maximum(numerator_W, eps_tf)
                    / tf.maximum(denominator_W, eps_tf)
                )

                if normalize_W:
                    scales = tf.maximum(
                        tf.linalg.norm(W, axis=0), eps_tf
                    )
                    W = W / scales[tf.newaxis, :]
                    H = H * scales[:, tf.newaxis]

            # ===============================================
            # Update H
            # ===============================================
            if update in ("both", "h"):
                Y = tf.maximum(tf.matmul(W, H), eps_tf)

                X_weighted = X_tf * tf.pow(Y, -r)
                Y_weighted = tf.pow(Y, 1.0 - r)

                numerator_H = tf.matmul(
                    W, X_weighted, transpose_a=True
                )
                denominator_H = tf.matmul(
                    W, Y_weighted, transpose_a=True
                )

                # 1. Sparsity regularization
                if mu1 > 0:
                    sparsity_gradient = (
                        mu1 * p * tf.pow(tf.maximum(H, eps_tf), p - 1.0)
                    )
                    denominator_H = denominator_H + sparsity_gradient

                # 2. Cross-correlation regularization
                if mu2 > 0:
                    cross_gradient = (
                        2.0 * mu2 * tf.matmul(C_tf, H)
                    )
                    denominator_H = denominator_H + cross_gradient

                # 3. Temporal regularization
                if mu3 > 0:
                    HV = _tf_temporal_product(H, V_tf)
                    beta3 = -mu3 * tf.reduce_sum(H * HV)

                    if temporal_exponential:
                        temporal_scale = tf.exp(
                            tf.clip_by_value(beta3, -50.0, 50.0)
                        )
                    else:
                        temporal_scale = tf.constant(1.0, dtype=tf_dtype)

                    numerator_H = numerator_H + (
                        2.0 * mu3 * temporal_scale * HV
                    )

                H = H * (
                    tf.maximum(numerator_H, eps_tf)
                    / tf.maximum(denominator_H, eps_tf)
                )

            current_loss = calculate_objective(W, H)
            return W, H, current_loss

        history = []
        previous_loss = None

        for iteration in range(max_iter):
            W_tf, H_tf, current_loss_tf = optimization_step(W_tf, H_tf)
            current_loss = float(current_loss_tf.numpy())
            history.append(current_loss)

            if previous_loss is not None and tol > 0:
                relative_change = (
                    abs(previous_loss - current_loss)
                    / max(abs(previous_loss), eps)
                )

                if relative_change < tol:
                    break

            previous_loss = current_loss

        W_out = W_tf.numpy()
        H_out = H_tf.numpy()

    if return_history:
        return W_out, H_out, np.asarray(history)

    return W_out, H_out

def build_hnma_mask(
    n_bins,
    n_components=88,
    fmin=27.5,
    bins_per_octave=60,
    midi_min=21,
    n_harmonics=10,
    tolerance_bins=1,
    sigma_bins=0.75,
    normalize_columns=False,
):
    """
    Construct a Gaussian-weighted harmonic initialization matrix.

    Each harmonic is represented by a Gaussian neighborhood centered
    at its expected CQT bin. Values outside the specified neighborhood
    are zero.

    Parameters
    ----------
    n_bins : int
        Number of CQT frequency bins.

    n_components : int
        Number of pitch components.

    fmin : float
        Minimum CQT frequency in Hz.

    bins_per_octave : int
        Number of CQT bins per octave (12 * K).

    midi_min : int
        MIDI pitch corresponding to the first component.

    n_harmonics : int
        Number of harmonics to include.

    tolerance_bins : int
        Number of bins on either side of each harmonic.
        0 = exact-bin initialization.
        1 = +/- 1 bin.
        2 = +/- 2 bins.

    sigma_bins : float
        Gaussian standard deviation, measured in CQT bins.

    normalize_columns : bool
        If True, normalize each column to unit L1 norm.

    Returns
    -------
    W_init : ndarray, shape (n_bins, n_components)
        Nonnegative Gaussian-weighted harmonic initialization.
    """

    if n_bins < 1 or n_components < 1:
        raise ValueError("n_bins and n_components must be positive.")

    if fmin <= 0 or bins_per_octave <= 0:
        raise ValueError("fmin and bins_per_octave must be positive.")

    if n_harmonics < 1:
        raise ValueError("n_harmonics must be positive.")

    if tolerance_bins < 0:
        raise ValueError("tolerance_bins must be nonnegative.")

    if sigma_bins <= 0:
        raise ValueError("sigma_bins must be positive.")

    W_init = np.zeros(
        (n_bins, n_components),
        dtype=np.float32
    )

    midi_notes = np.arange(
        midi_min,
        midi_min + n_components
    )

    offsets = np.arange(
        -tolerance_bins,
        tolerance_bins + 1
    )

    gaussian = np.exp(
        -0.5 * (offsets / sigma_bins) ** 2
    )

    for k, midi in enumerate(midi_notes):

        f0 = 440.0 * 2.0 ** ((midi - 69) / 12.0)

        for h in range(1, n_harmonics + 1):

            freq = h * f0

            if freq < fmin:
                continue

            center = int(np.rint(
                bins_per_octave * np.log2(freq / fmin)
            ))

            indices = center + offsets

            valid = (
                (indices >= 0) &
                (indices < n_bins)
            )

            indices = indices[valid]
            weights = gaussian[valid]

            # Combine contributions if harmonic neighborhoods overlap.
            W_init[indices, k] = np.maximum(
                W_init[indices, k],
                weights
            )

    if normalize_columns:
        norms = np.sum(W_init, axis=0, keepdims=True)
        W_init /= np.maximum(norms, 1e-12)

    return W_init

def evaluate_results(H_et,H):
  #H_et - reference transcription of the piece
  #H - estimated transcription of the piece
  assert H_et.shape == H.shape
  P = 0
  R = 0
  F1 = 0
  TP = 0
  FP = 0
  FN = 0
  for i in range(H_et.shape[1]):
    TP += sum(1 for t, p in zip(H_et[:,i], H[:,i]) if t == 1 and p == 1)
    FP += sum(1 for t, p in zip(H_et[:,i], H[:,i]) if t == 0 and p == 1)
    FN += sum(1 for t, p in zip(H_et[:,i], H[:,i]) if t == 1 and p == 0)
  P = TP / (TP + FP + 1e-10)
  R = TP / (TP + FN + 1e-10)
  F1 = 2 * P * R / (P + R + 1e-10)
  return (P,R,F1)

def read_wav_as_float(file_path):

    # Read audio directly as float32
    x, sr = sf.read(
        file_path,
        dtype="float32",
        always_2d=True
    )

    n_frames, n_channels = x.shape

    print(
        f"Channels: {n_channels}, "
        f"Sample Rate: {sr}, "
        f"Frames: {n_frames}"
    )

    # Convert stereo/multichannel audio to mono
    x = np.mean(x, axis=1, dtype=np.float32)

    return sr, np.ascontiguousarray(x)

def get_files(extension):
    return sorted(
        str(file)
        for file in Path.cwd().rglob(f"*.{extension}")
    )

def midi_to_cqt_labels(
    midi_input,
    n_frames,
    sr,
    hop_length,
    pitch_range=(21, 108),
    mode="binary"
):
    """
    Generate MIDI ground-truth labels at CQT frame centers.

    Parameters
    ----------
    midi_input : str or pretty_midi.PrettyMIDI
        MIDI file path or loaded MIDI object.
    n_frames : int
        Number of CQT frames.
    sr : int
        Sampling rate.
    hop_length : int
        CQT hop length.
    pitch_range : tuple
        Minimum and maximum MIDI pitches, inclusive.
    mode : str
        "binary"     -> values {0, 1}
        "normalized" -> values {0, 1/128, ..., 1}

    Returns
    -------
    B : ndarray, shape (n_pitches, n_frames)
        Piano roll.
    """

    if mode not in ("binary", "normalized"):
        raise ValueError(
            "mode must be either 'binary' or 'normalized'"
        )

    if isinstance(midi_input, str):
        midi = pretty_midi.PrettyMIDI(midi_input)
    else:
        midi = midi_input

    dt = hop_length / sr

    # CQT frame center timestamps
    times = np.arange(n_frames) * dt

    pitches = np.arange(
        pitch_range[0],
        pitch_range[1] + 1
    )

    dtype = np.uint8 if mode == "binary" else np.float32

    B = np.zeros(
        (len(pitches), n_frames),
        dtype=dtype
    )

    for instrument in midi.instruments:

        for note in instrument.notes:

            if note.pitch not in pitches:
                continue

            pitch_idx = note.pitch - pitch_range[0]

            active = (
                (times >= note.start) &
                (times < note.end)
            )

            if mode == "binary":
                B[pitch_idx, active] = 1

            else:
                velocity = note.velocity / 128.0

                B[pitch_idx, active] = np.maximum(
                    B[pitch_idx, active],
                    velocity
                )

    return B

def make_weighted_bce(pos_weight=5.0):

    def loss(y_true, y_pred):

        eps = tf.keras.backend.epsilon()

        y_pred = tf.clip_by_value(
            y_pred,
            eps,
            1.0 - eps
        )

        bce = -(
            pos_weight * y_true * tf.math.log(y_pred)
            +
            (1.0 - y_true) * tf.math.log(1.0 - y_pred)
        )

        return tf.reduce_mean(bce)

    return loss

def build_convnet(
    n_pitches=88,
    target_mode="binary",
    learning_rate=1e-3,
    pos_weight=5.0
):
    """
    CNN-based NMF activation postprocessing.

    Input:
        NMF context: (context_frames, n_pitches, 1)

    Output:
        Masked center-frame activations: (n_pitches,)

        Y_hat = H_center * CNN(H_context)
    """

    inputs = tf.keras.Input(
        shape=(1, n_pitches, 1),
        name="nmf_input"
    )
    
    x = tf.keras.layers.Conv2D(
        filters=32,
        kernel_size=(3, 3),
        padding="same",
        activation="relu",
        name="conv1"
    )(inputs)
    
    x = tf.keras.layers.Conv2D(
        filters=32,
        kernel_size=(3, 3),
        padding="same",
        activation="relu",
        name="conv2"
    )(x)
    
    x = tf.keras.layers.BatchNormalization(
        name="batch_norm1"
    )(x)
    
    x = tf.keras.layers.Dropout(
        0.25,
        name="dropout1"
    )(x)
    
    # Second convolutional block
    x = tf.keras.layers.Conv2D(
        filters=32,
        kernel_size=(1, 3),
        padding="same",
        activation="relu",
        name="conv3"
    )(x)
    
    x = tf.keras.layers.BatchNormalization(
        name="batch_norm2"
    )(x)
    
    # Second convolutional block
    x = tf.keras.layers.Conv2D(
        filters=32,
        kernel_size=(1, 3),
        padding="same",
        activation="relu",
        name="conv4"
    )(x)
    
    x = tf.keras.layers.BatchNormalization(
        name="batch_norm3"
    )(x)
    
    x = tf.keras.layers.Dropout(
        0.25,
        name="dropout2"
    )(x)
    
    # Second convolutional block
    x = tf.keras.layers.Conv2D(
        filters=64,
        kernel_size=(1, 25),
        padding="same",
        activation="relu",
        name="conv5"
    )(x)
    
    x = tf.keras.layers.BatchNormalization(
        name="batch_norm4"
    )(x)
    
    # Second convolutional block
    x = tf.keras.layers.Conv2D(
        filters=128,
        kernel_size=(1, 25),
        padding="same",
        activation="relu",
        name="conv6"
    )(x)
    
    x = tf.keras.layers.BatchNormalization(
        name="batch_norm5"
    )(x)
    
    x = tf.keras.layers.Dropout(
        0.5,
        name="dropout3"
    )(x)
    
    # Second convolutional block
    x = tf.keras.layers.Conv2D(
        filters=88,
        kernel_size=(1, 1),
        padding="same",
        activation="relu",
        name="conv7"
    )(x)
    
    x = tf.keras.layers.BatchNormalization(
        name="batch_norm6"
    )(x)
    
    x = tf.keras.layers.Conv2D(
        filters=1,
        kernel_size=(1, 1),
        padding="same",
        activation="sigmoid",
        name="pitch_probabilities"
    )(x)
    
    outputs = tf.keras.layers.Reshape(
        (n_pitches,),
        name="piano_roll_output"
    )(x)
    
    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="NMF_Masked_ConvNet"
    )
    
    print("Model input:", model.input_shape)
    print("Model output:", model.output_shape)
    # Compile
    if target_mode == "binary":

        metrics = [
            tf.keras.metrics.BinaryAccuracy(
                name="binary_accuracy"
            ),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(
                curve="PR",
                multi_label=True,
                num_labels=n_pitches,
                name="pr_auc"
            )
        ]

    elif target_mode == "continuous":

        metrics = [
            tf.keras.metrics.MeanAbsoluteError(name="mae"),
            tf.keras.metrics.MeanSquaredError(name="mse")
        ]

    else:
        raise ValueError(
            "target_mode must be 'binary' or 'continuous'"
        )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
	loss=make_weighted_bce(pos_weight=pos_weight),
        metrics=metrics
    )

    return model

def train_convnet(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    batch_size=128,
    epochs=50,
    checkpoint_path="best_convnet.keras",
    output_path="convnet.keras",
    target_mode="binary"
):
    """
    Train the CNN and save the best model.

    Returns
    -------
    history : tf.keras.callbacks.History
    """

    def prepare_X(X):

        X = np.asarray(X, dtype=np.float32)

        if X.ndim == 3:
            X = X[..., np.newaxis]

        expected_shape = tuple(model.input_shape[1:])

        if X.shape[1:] != expected_shape:
            raise ValueError(
                f"Expected input shape {expected_shape}, "
                f"received {X.shape[1:]}"
            )

        if not np.all(np.isfinite(X)):
            raise ValueError("Input contains NaN or infinity.")

        return X

    def prepare_y(y):

        y = np.asarray(y, dtype=np.float32)

        if y.ndim != 2:
            raise ValueError(
                "Targets must have shape (n_samples, n_pitches)."
            )

        if y.shape[1] != model.output_shape[-1]:
            print(y.shape, model.output_shape)
            raise ValueError("Incorrect number of target pitches.")

        if not np.all(np.isfinite(y)):
            raise ValueError("Targets contain NaN or infinity.")

        return y

    X_train = prepare_X(X_train)
    X_val = prepare_X(X_val)

    y_train = prepare_y(y_train)
    y_val = prepare_y(y_val)

    if len(X_train) != len(y_train):
        raise ValueError("Training input/target counts do not match.")

    if len(X_val) != len(y_val):
        raise ValueError("Validation input/target counts do not match.")

    if target_mode == "binary":
        monitor = "val_pr_auc"
        mode = "max"
    else:
        monitor = "val_loss"
        mode = "min"

    callbacks = [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor=monitor,
            mode=mode,
            save_best_only=True,
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor=monitor,
            mode=mode,
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        batch_size=batch_size,
        epochs=epochs,
        shuffle=True,
        callbacks=callbacks,
        verbose=1
    )

    model.save(output_path)

    return history


def make_context_dataset(
    spectrogram,
    piano_roll,
    context_frames=0
):
    """
    Generate CNN training examples from one recording.

    Parameters
    ----------
    spectrogram : ndarray, shape (T, n_bins)
        Time-major spectrogram.

    piano_roll : ndarray, shape (T, n_pitches)
        Time-major ground-truth piano roll.

    context_frames : int
        Number of input frames.
        0 = single-frame input.
        Positive odd number = temporal context.

    Returns
    -------
    X :
        context_frames == 0:
            (T, n_bins)

        context_frames > 0:
            (T, context_frames, n_bins)

    y : ndarray, shape (T, n_pitches)
    """

    spectrogram = np.asarray(
        spectrogram,
        dtype=np.float32
    )

    piano_roll = np.asarray(
        piano_roll,
        dtype=np.float32
    )

    if spectrogram.ndim != 2:
        raise ValueError(
            "spectrogram must have shape (T, n_bins)"
        )

    if piano_roll.ndim != 2:
        raise ValueError(
            "piano_roll must have shape (T, n_pitches)"
        )

    if spectrogram.shape[0] != piano_roll.shape[0]:
        raise ValueError(
            "Spectrogram and piano_roll must have "
            "the same number of frames."
        )

    if context_frames < 0:
        raise ValueError(
            "context_frames cannot be negative."
        )

    # Single-frame training
    if context_frames == 0:
        X = spectrogram

    else:

        if context_frames % 2 == 0:
            raise ValueError(
                "context_frames must be odd."
            )

        n_frames = spectrogram.shape[0]

        left = context_frames // 2
        right = context_frames // 2

        # Replicate boundary frames
        padded = np.pad(
            spectrogram,
            ((left, right), (0, 0)),
            mode="edge"
        )

        # Construct temporal windows
        X = np.stack(
            [
                padded[i:i + context_frames]
                for i in range(n_frames)
            ],
            axis=0
        )

    return X, piano_roll


def tracks_to_dataset(
    tracks,
):
    """
    Convert multiple tracks into a single training dataset.

    Parameters
    ----------
    tracks : list of tuples
        Each tuple contains:
            (spectrogram, piano_roll)

        Both must be time-major.

    Returns
    -------
    X : (total_frames, context_frames, n_bins)
    y : (total_frames, 88)
    """

    X_list = []
    y_list = []

    for spectrogram, piano_roll in tracks:

        X, y = make_context_dataset(
            spectrogram,
            piano_roll
        )

        X_list.append(X)
        y_list.append(y)

    if not X_list:
        raise ValueError("No training tracks supplied.")

    return (
        np.concatenate(X_list, axis=0),
        np.concatenate(y_list, axis=0)
    )


def make_features(H):
    H = np.asarray(H, dtype=np.float32)

    onset = np.maximum(
        H - np.roll(H, 1, axis=1),
        0.0
    )

    offset = np.maximum(
        np.roll(H, 1, axis=1) - H,
        0.0
    )

    onset[:, 0] = 0.0
    offset[:, 0] = 0.0

    return np.stack(
        [H, onset, offset],
        axis=-1
    )

def extract_binary_data():
  midi_notes = np.arange(21, 109)

  C_pitch = make_pitch_cross_weights_v2(
        midi_notes,
        close_weight=0.15,
        close_range=4,
        close_decay=2.0,
        interval_weights={
            0: 0.25,
            4: 0.10,
            7: 0.10,
        }
    )

  C = np.zeros((89, 89), dtype=np.float64)
  C[:88, :88] = C_pitch

  V = exponential_temporal_weights(
        radius=2,
        decay=1.0,
        normalize=True
    )
  dir_path = os.path.dirname(os.path.realpath(__file__))
  l = get_files("wav")
  l.remove(dir_path+"/"+validation_track)
  r = get_files("mid")
  for m in l.copy():
    if(not m[:-3]+"mid" in r):
      l.remove(m)
  data = []
  for file_name_string_audio in l:
    f_s, x = read_wav_as_float(file_name_string_audio)
    spectrogram = np.abs(librosa.cqt(x,sr=f_s, fmin=librosa.note_to_hz('A0'), bins_per_octave=12 * K, n_bins=88 * K+L, hop_length=HOP, sparsity=0.05))
    #spectrogram = norm_log(spectrogram, g)
    #spectrogram = librosa.util.normalize(spectrogram, norm = 2, axis = 0, threshold = 0.05)
    mask = build_hnma_mask(
        n_bins=88 * K,
        n_components=88,
        fmin=27.5,
        bins_per_octave=12 * K,
        tolerance_bins=0,
        midi_min=21,
        n_harmonics=10
    )
    mask = np.hstack((mask, np.ones((mask.shape[0], 1))))
    W, H = regularized_nmf_tf(
        spectrogram,
        W_init=mask,
        mu1=1e-5,
        p=1.0,
        mu2=0.0001,
        cross_weights=C,
        mu3=0.0001,
        temporal_weights=V,
        temporal_exponential=True,
        divergence="kl",
        update="both",
        normalize_W=False,
        max_iter=500,
        tol=1e-6,
        random_state=RANDOM_SEED
    )
    (W, H) = normalize_NMF(W,H)
    B = midi_to_cqt_labels(
      file_name_string_audio[:-3]+"mid",
      n_frames=H.shape[1],
      sr=f_s,
      hop_length=HOP,
      mode="binary"
    )
    data.append((H[0:88,:],B))
    del x, spectrogram
    del W, H, B
  return data

def detect_onsets_nmf(
    H,
    smooth_size=3,
    min_peak_distance=3,
    merge_frames=2,
    rel_threshold=0.15,
    prominence=0.05,
    min_activation=0.0
):
    """
    Detect global onset frames from pitch-wise NMF activations.

    Parameters
    ----------
    H : ndarray, shape (n_pitches, n_frames)
        Nonnegative NMF activation matrix.

    smooth_size : int
        Median-filter size along the time axis.

    min_peak_distance : int
        Minimum distance between peaks of the same pitch.

    merge_frames : int
        Merge detections from different pitches within this
        number of frames.

    rel_threshold : float
        Minimum peak height relative to the 95th percentile
        of positive onset novelty for each pitch.

    prominence : float
        Minimum normalized peak prominence.

    min_activation : float
        Minimum activation at the detected frame.

    Returns
    -------
    list
        Sorted list of global onset frame indices.
    """

    H = np.asarray(H, dtype=np.float32)

    if H.ndim != 2:
        raise ValueError("H must have shape (n_pitches, n_frames).")

    if np.any(H < 0) or not np.all(np.isfinite(H)):
        raise ValueError("H must contain finite, nonnegative values.")

    # Slight temporal smoothing.
    H_smooth = median_filter(
        H,
        size=(1, smooth_size)
    )

    # Logarithmic compression.
    L = np.log1p(H_smooth)

    # Positive temporal differences.
    novelty = np.maximum(
        np.diff(L, axis=1, prepend=np.zeros((H.shape[0], 1))),
        0.0
    )

    candidates = []

    for pitch in range(H.shape[0]):

        flux = novelty[pitch]

        positive = flux[flux > 0]

        if len(positive) == 0:
            continue

        # Normalize novelty independently for each pitch.
        scale = np.percentile(positive, 95)

        if scale <= 1e-10:
            continue

        normalized = flux / scale

        peaks, properties = find_peaks(
            normalized,
            height=rel_threshold,
            prominence=prominence,
            distance=min_peak_distance
        )

        # Handle an onset at frame zero.
        if (
            len(normalized) > 1
            and normalized[0] >= rel_threshold
            and normalized[0] >= normalized[1]
        ):
            peaks = np.append(peaks, 0)

        for frame in peaks:

            if H_smooth[pitch, frame] < min_activation:
                continue

            candidates.append(
                (int(frame), float(normalized[frame]))
            )

    if not candidates:
        return []

    # Strongest candidates first.
    candidates.sort(key=lambda x: x[1], reverse=True)

    # Merge detections belonging to approximately simultaneous
    # attacks of different pitches.
    selected = []

    for frame, score in candidates:

        if all(
            abs(frame - selected_frame) > merge_frames
            for selected_frame, _ in selected
        ):
            selected.append((frame, score))

    return sorted(frame for frame, _ in selected)

def find_true_pitches(
    piano_roll,
    onset,
    K,
    min_active_frames=2,
    min_consecutive_frames=2,
):
    """
    Identify plausible pitches around one candidate onset.

    A pitch is selected if:
      1. It has at least min_active_frames active frames
         in the neighborhood.
      2. It has a consecutive active run of at least
         min_consecutive_frames.

    Returns
    -------
    pitches : ndarray
        Indices of selected pitches.
    """
    roll = np.asarray(piano_roll, dtype=bool)

    n_pitches, n_frames = roll.shape

    left = max(0, onset - K)
    right = min(n_frames, onset + K + 1)

    neighborhood = roll[:, left:right]

    # Criterion 1: total active frames.
    activity = np.sum(neighborhood, axis=1)

    # Criterion 2: longest consecutive active run.
    longest_run = np.zeros(n_pitches, dtype=int)
    current_run = np.zeros(n_pitches, dtype=int)

    for t in range(neighborhood.shape[1]):
        current_run = np.where(
            neighborhood[:, t],
            current_run + 1,
            0
        )
        longest_run = np.maximum(longest_run, current_run)

    selected = (
        (activity >= min_active_frames)
        & (longest_run >= min_consecutive_frames)
    )

    return np.flatnonzero(selected)
def filter_piano_roll_by_onsets(piano_roll, onsets, K):
    """
    For each onset t_i:
      1. Find all pitches active in [t_i-K, t_i+K].
      2. Keep only those pitches in [t_i, t_{i+1}-1].
      3. Mask all other pitches in that interval.

    Parameters
    ----------
    piano_roll : ndarray, shape (n_pitches, n_frames)
        Binary piano roll.
    onsets : iterable of int
        Sorted or unsorted global onset frame indices.
    K : int
        Neighborhood radius around each onset.

    Returns
    -------
    filtered_roll : ndarray
        Filtered binary piano roll.
    """
    roll = np.asarray(piano_roll, dtype=bool)

    if roll.ndim != 2:
        raise ValueError("piano_roll must be 2D.")
    if K < 0:
        raise ValueError("K must be nonnegative.")

    n_pitches, n_frames = roll.shape

    onsets = sorted(set(
        int(t) for t in onsets
        if 0 <= int(t) < n_frames
    ))

    filtered_roll = roll.copy()

    for i, onset in enumerate(onsets):

        # End of the current inter-onset interval.
        end = (
            onsets[i + 1]
            if i + 1 < len(onsets)
            else n_frames
        )

        # Determine allowed pitches from the ORIGINAL piano roll.
        allowed_pitches = np.zeros(n_pitches, dtype=bool)

        allowed_pitches[
            find_true_pitches(
                roll,
                onset,
                K,
                min_active_frames=2,
                min_consecutive_frames=2
            )
        ] = True
        # Exclude all other pitches throughout this interval.
        filtered_roll[~allowed_pitches, onset:end] = False

    return filtered_roll
