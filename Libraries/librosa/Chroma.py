"""Chroma feature demo.

Computes the chroma STFT (energy per pitch class) of a WAV file and shows
it as a time/pitch-class heat map.
"""

import librosa
import matplotlib.pyplot as plt
import numpy as np

wavepath = 'test.wav'
y, sr = librosa.load(wavepath,sr=None)
# Fold the spectrum into 12 pitch classes (one octave).
chorma = librosa.feature.chroma_stft(y=y,sr=sr)
plt.figure(figsize=(14,5))
librosa.display.specshow(chorma, y_axis='chroma',x_axis='time')
plt.colorbar()
plt.title('Somethin Chorma')
plt.show()
