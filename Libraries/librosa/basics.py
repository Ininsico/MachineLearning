"""Audio loading and spectrogram demo with librosa.

Loads a WAV file and displays its log-frequency spectrogram; the waveform
plot is kept as commented-out code for comparison.
"""

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
audiopath = 'test.wav'
y, sr = librosa.load(audiopath, sr=None)

# plt.figure(figsize=(14, 5))
# librosa.display.waveshow(y, sr=sr)
# plt.title('Audio Waveform')
# plt.xlabel('Time (s)')
# plt.ylabel('Amplitude')
# plt.show()

# Short-time Fourier transform magnitude in dB, normalised to the loudest bin.
D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
plt.figure(figsize=(14,5))
librosa.display.specshow(D, y_axis='log',x_axis='time')
plt.colorbar(format='%+2.0f dB')
plt.title('Spectrograph')
plt.show()