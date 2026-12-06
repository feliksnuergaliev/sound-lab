import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import soundPico as pico

# Запуск из корня репозитория:  python3 sound/scripts/soundMeasure.py air1
name = sys.argv[1]          # air1, breath1, ...
dataPath = "sound/data/"
threshold = 20              # порог запуска, коды АЦП от фона
os.makedirs(dataPath, exist_ok=True)

pico.initPico()
try:
    mic0, mic1 = pico.capture(threshold)
finally:
    pico.deinitPico()

np.savetxt(dataPath + name + "_0.txt", mic0, fmt="%d")
np.savetxt(dataPath + name + "_1.txt", mic1, fmt="%d")

plt.plot(mic0, label="микрофон 0")
plt.plot(mic1, label="микрофон 1")
plt.xlabel("Отсчёт")
plt.ylabel("Код АЦП")
plt.legend()
plt.grid()
plt.show()

plt.savefig(dataPath + name + "_plot")