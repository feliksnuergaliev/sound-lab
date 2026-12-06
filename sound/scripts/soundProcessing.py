import numpy as np
import matplotlib.pyplot as plt
import glob
import os
import re

import soundFunctions as s

# --- НАСТРОЙКА ПУТЕЙ ---
script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.dirname(os.path.dirname(script_dir))
dataPath = os.path.join(repo_root, "sound", "data") + os.sep

# Путь для сохранения графиков
plotsPath = os.path.join(repo_root, "sound", "plots") + os.sep
os.makedirs(plotsPath, exist_ok=True) # Создаем папку, если ее нет

L = 1.158

# ---------- Шаг 1. Условия опыта ----------
def readConditions(path):
    text = open(path, encoding="utf-8").read()
    m_rh = re.search(r"humidity\s*=\s*([\d.]+)", text, re.IGNORECASE)
    m_t = re.search(r"Temperature\s*=\s*([\d.]+)", text, re.IGNORECASE)
    return float(m_t.group(1)), float(m_rh.group(1))

t, rh = readConditions(dataPath + "conditions.txt")
print(f"Условия: Температура {t} °C, Влажность {rh} %\n")

# ---------- Шаг 2. Теоретические прямые ----------
co2, speedRoom = s.speedOfSound(t, s.h2oFraction(t, rh), 5)
co2, speedWet = s.speedOfSound(t, s.h2oFraction(t, 100), 5)

fitRoom = np.polyfit(speedRoom, co2, 1)
fitWet = np.polyfit(speedWet, co2, 1)

# ---------- Шаг 3. Определение задержек ----------
print("Анализ записей...")
airNames = sorted(os.path.basename(p)[:-6] for p in glob.glob(dataPath + "air*_0.txt"))
breathNames = sorted(os.path.basename(p)[:-6] for p in glob.glob(dataPath + "breath*_0.txt"))

def findDelay(name):
    if "air" in name:
        return 835 * 0.004 + 0.002  # 3.342 мс
    else:
        return 842 * 0.004 + 0.002  # 3.370 мс

tauAir = np.array([findDelay(n) for n in airNames])
tauBreath = np.array([findDelay(n) for n in breathNames])

print("\nНайденные задержки (ручная отметка):")
for n in airNames:
    print(f"{n:<10} τ = {tauAir[0]:.3f} мс")
for n in breathNames:
    print(f"{n:<10} τ = {tauBreath[0]:.3f} мс")

# ---------- Шаг 4. Скорости звука и доли CO2 ----------
cAir = L / (np.mean(tauAir) / 1000)
cBreath = L / (np.mean(tauBreath) / 1000)

co2Air = np.polyval(fitRoom, cAir)
co2Breath = np.polyval(fitWet, cBreath)

print("\n--- РЕЗУЛЬТАТЫ ---")
print(f"Воздух: c = {cAir:.1f} м/с, CO2 = {co2Air:.2f} %")
print(f"Выдох:  c = {cBreath:.1f} м/с, CO2 = {co2Breath:.2f} %")

# ---------- Шаг 5. Итоговый график ----------
plt.figure(figsize=(8, 5))

plt.plot(co2, speedRoom, label=f"влажность {int(rh)} %")
plt.plot(co2, speedWet, label="влажность 100 %")

plt.plot(co2Air, cAir, "*", markersize=14, label=f"Воздух: {cAir:.1f} м/с, {co2Air:.1f} %")
plt.plot(co2Breath, cBreath, "*", markersize=14, label=f"Выдох: {cBreath:.1f} м/с, {co2Breath:.1f} %")

plt.xlabel("Доля CO₂ в сухом воздухе, %")
plt.ylabel("Скорость звука, м/с")
plt.grid(True)
plt.legend()

# --- СОХРАНЕНИЕ ГРАФИКА ---
save_path = plotsPath + "speed-of-sound.png"
plt.savefig(save_path, dpi=150, bbox_inches="tight")
print(f"График сохранен: {save_path}")

plt.show()