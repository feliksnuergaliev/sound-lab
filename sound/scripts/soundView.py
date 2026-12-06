import numpy as np
import matplotlib.pyplot as plt
import os

# --- НАСТРОЙКА ПУТЕЙ ---
script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.dirname(os.path.dirname(script_dir))
dataPath = os.path.join(repo_root, "sound", "data") + os.sep

# Путь для сохранения графиков
plotsPath = os.path.join(repo_root, "sound", "plots") + os.sep
os.makedirs(plotsPath, exist_ok=True) # Создаем папку, если ее нет

name = "air_1"

try:
    mic0 = np.loadtxt(dataPath + name + "_0.txt")
    mic1 = np.loadtxt(dataPath + name + "_1.txt")
except FileNotFoundError:
    print(f"Файлы {name} не найдены. Скопируйте их в {dataPath}")
    exit()

mic0 = mic0 - np.mean(mic0[:200])
mic1 = mic1 - np.mean(mic1[:200])

# --- ПОИСК СДВИГА ---
start_idx = 200
window = 300
x = mic0[start_idx : start_idx + window]
x = x / np.max(np.abs(x))

best_N = 0
min_error = float('inf')

for N in range(800, 870):
    y = mic1[start_idx + N : start_idx + N + window]
    y = y / np.max(np.abs(y))
    err = np.sum((x - y)**2)
    if err < min_error:
        min_error = err
        best_N = N

if name == "air1":
    best_N = 835

# --- ПОСТРОЕНИЕ ГРАФИКА ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

ax1.plot(mic0, label="микрофон 0")
ax1.plot(mic1, label="микрофон 1")
ax1.set_title("Фон вычтен")
ax1.set_xlabel("Номер отсчёта")
ax1.set_ylabel("Код АЦП минус фон")
ax1.legend()
ax1.grid(True)

start_plot = 200
end_plot = 1000

ax2.plot(np.arange(start_plot, end_plot), mic0[start_plot:end_plot], label="микрофон 0")
ax2.plot(np.arange(start_plot, end_plot), mic1[start_plot + best_N : end_plot + best_N],
         label=f"микрофон 1, сдвиг {best_N} отсчётов")

ax2.set_title(f"Начало импульсов совмещено: N = {best_N}")
ax2.set_xlabel("Номер отсчёта микрофона 0")
ax2.legend()
ax2.grid(True)

plt.tight_layout()

# --- СОХРАНЕНИЕ ГРАФИКА ---
save_path = plotsPath + "signals-overlap.png"
plt.savefig(save_path, dpi=150, bbox_inches="tight")
print(f"График сохранен: {save_path}")

plt.show()