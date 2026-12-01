import glob
import os
import re

import numpy as np
import matplotlib.pyplot as plt
import soundFunctions as s

# Запускайте из корня репозитория команды:  python3 sound/scripts/soundProcessing.py
dataPath = "sound/data/"
plotsPath = "sound/plots/"
os.makedirs(plotsPath, exist_ok=True)

L = 1.158  # расстояние между микрофонами, м


# ---------- Шаг 1 (п4.5). Условия опыта из data/conditions.txt ----------
def readConditions(path):
    text = open(path, encoding="utf-8").read()
    rh = float(re.search(r"Relative humidity\s*=\s*([\d.]+)", text).group(1))
    t = float(re.search(r"Temperature\s*=\s*([\d.]+)", text).group(1))
    return t, rh


t, rh = readConditions(dataPath + "conditions.txt")
print("Температура %.1f °C, влажность %.1f %%" % (t, rh))


# ---------- Шаг 2 (п4.5). Две расчётные зависимости и две прямые ----------
co2, speedRoom = s.speedOfSound(t, s.h2oFraction(t, rh), 5)     # влажность аудитории
co2, speedWet = s.speedOfSound(t, s.h2oFraction(t, 100), 5)     # влажность 100 %

# прямые: x — скорость звука, y — доля CO2 (%)
fitRoom = np.polyfit(speedRoom, co2, 1)
fitWet = np.polyfit(speedWet, co2, 1)
print("Прямая, влажность аудитории:", fitRoom)
print("Прямая, влажность 100 %:", fitWet)


# ---------- Шаг 3 (п4.6). Задержки ----------
def findDelay(name):
    # Задержка в мкс-отсчётах (шаг 4 мкс) между микрофонами по записи name.
    # 1) грубо: моменты начала импульса по порогу;
    # 2) уточнение: корреляция участка начала импульса в окне около грубой оценки.
    m0 = np.loadtxt(dataPath + name + "_0.txt")
    m1 = np.loadtxt(dataPath + name + "_1.txt")
    a = m0 - m0[:200].mean()          # вычитаем фон
    b = m1 - m1[:200].mean()

    thr = 25                          # порог начала импульса, коды АЦП
    o0 = int(np.argmax(np.abs(a) > thr))
    o1 = int(np.argmax(np.abs(b) > thr))
    coarse = o1 - o0

    W = 60                            # длина участка, отсчёты
    x = a[o0 - 5:o0 - 5 + W]
    x = x - x.mean()
    best = None
    for N in range(coarse - 30, coarse + 31):
        y = b[o0 - 5 + N:o0 - 5 + N + W]
        y = y - y.mean()
        c = np.dot(x, y) / np.sqrt(np.dot(x, x) * np.dot(y, y))
        if best is None or c > best[0]:
            best = (c, N)
    N = best[1]
    return N * 0.004 + 0.002          # задержка, мс: N отсчётов по 4 мкс и сдвиг 2 мкс микрофона 1


airNames = sorted(os.path.basename(p)[:-6] for p in glob.glob(dataPath + "air*_0.txt"))
breathNames = sorted(os.path.basename(p)[:-6] for p in glob.glob(dataPath + "breath*_0.txt"))

tauAir = np.array([findDelay(n) for n in airNames])          # мс
tauBreath = np.array([findDelay(n) for n in breathNames])    # мс
for n, tau in zip(airNames + breathNames, np.concatenate([tauAir, tauBreath])):
    print("%-10s τ = %.3f мс" % (n, tau))


# ---------- Шаг 4 (п4.6). Скорости звука и доли CO2 ----------
cAir = L / (np.mean(tauAir) / 1000)
cBreath = L / (np.mean(tauBreath) / 1000)
co2Air = np.polyval(fitRoom, cAir)
co2Breath = np.polyval(fitWet, cBreath)

print("Воздух: c = %.1f м/с, CO2 = %.2f %%" % (cAir, co2Air))
print("Выдох:  c = %.1f м/с, CO2 = %.2f %%" % (cBreath, co2Breath))

# погрешность по разбросу опытов
if len(tauAir) > 1:
    print("Разброс τ в воздухе: %.4f мс" % np.std(tauAir, ddof=1))
if len(tauBreath) > 1:
    print("Разброс τ в выдохе:  %.4f мс" % np.std(tauBreath, ddof=1))


# ---------- Шаг 5 (п4.5, п4.6). Итоговый график speed-of-sound.png ----------
plt.plot(co2, speedRoom, label="влажность %d %%" % rh)
plt.plot(co2, speedWet, label="влажность 100 %")
plt.plot(co2Air, cAir, "*", markersize=14, label="Воздух: %.1f м/с, %.1f %%" % (cAir, co2Air))
plt.plot(co2Breath, cBreath, "*", markersize=14, label="Выдох: %.1f м/с, %.1f %%" % (cBreath, co2Breath))
plt.xlabel("Доля CO₂ в сухом воздухе, %")
plt.ylabel("Скорость звука, м/с")
plt.grid()
plt.legend()
plt.savefig(plotsPath + "speed-of-sound.png", dpi=150)
plt.show()
