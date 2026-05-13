# ============================================================
# PROYECTO: Red Neuronal con Capturas Automáticas
# CREADORES: James Naranjo Tobar --- Jorge A. Zambrano R
# ============================================================

import os
import sys
import io
import textwrap
from datetime import datetime

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Input
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, Callback

# ============================================================
# CARPETA DE SALIDA
# ============================================================

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = f"capturas_{TIMESTAMP}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

captura_num = [0]

def guardar_captura(fig, nombre):
    captura_num[0] += 1
    ruta = os.path.join(OUTPUT_DIR, f"{captura_num[0]:02d}_{nombre}.png")
    fig.savefig(ruta, dpi=150, bbox_inches="tight", facecolor="#0f0f0f")
    plt.close(fig)
    print(f"  [✓] Captura guardada: {ruta}")
    return ruta

# ============================================================
# FUNCIÓN PARA RENDERIZAR TEXTO COMO CAPTURA DE TERMINAL
# ============================================================

def captura_terminal(titulo, lineas, nombre_archivo):
    n = len(lineas)
    alto = max(2.5, 0.28 * n + 1.2)
    fig, ax = plt.subplots(figsize=(12, alto))
    fig.patch.set_facecolor("#0f0f0f")
    ax.set_facecolor("#0f0f0f")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Barra superior tipo terminal
    ax.add_patch(mpatches.FancyBboxPatch(
        (0, 0.92), 1, 0.08,
        boxstyle="square,pad=0",
        facecolor="#1e1e1e", edgecolor="none",
        transform=ax.transAxes, clip_on=False
    ))

    # Puntos de la barra
    for xi, color in zip([0.02, 0.045, 0.07], ["#ff5f57", "#febc2e", "#28c840"]):
        ax.plot(xi, 0.96, "o", color=color, markersize=7, transform=ax.transAxes)

    ax.text(0.5, 0.96, titulo, color="#cccccc", fontsize=9,
            fontfamily="monospace", ha="center", va="center",
            transform=ax.transAxes)

    # Líneas de texto
    espacio = 0.88 / max(n, 1)
    for i, linea in enumerate(lineas):
        y_pos = 0.88 - i * espacio
        color = "#00ff88" if linea.startswith("✓") or "[✓]" in linea else \
                "#ff6b6b" if "Error" in linea or "error" in linea else \
                "#ffd700" if linea.startswith("=") or linea.startswith("-") else \
                "#4fc3f7" if "Versión" in linea or "version" in linea.lower() else \
                "#e0e0e0"
        linea_wrap = textwrap.shorten(linea, width=100, placeholder="...")
        ax.text(0.01, y_pos, linea_wrap, color=color, fontsize=8,
                fontfamily="monospace", va="top", transform=ax.transAxes)

    guardar_captura(fig, nombre_archivo)

# ============================================================
# CAPTURA 1 — INFORMACIÓN DEL SISTEMA
# ============================================================

info_lines = [
    "=" * 42,
    f"{'MODELO RED NEURONAL':^42}",
    "=" * 42,
    "",
    f"  Versión de Python : 3.12",
    f"  TensorFlow        : {tf.__version__}",
    f"  Numpy             : {np.__version__}",
    f"  Fecha de ejecución: {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}",
    f"  Directorio salida : {OUTPUT_DIR}/",
    "",
    "=" * 42,
]

print("\n" + "\n".join(info_lines))
captura_terminal("terminal — información del sistema", info_lines, "info_sistema")

# ============================================================
# CONFIGURACIÓN
# ============================================================

tf.keras.utils.set_random_seed(42)

VOCAB_SIZE    = 20
MAX_LEN       = 8
EMBEDDING_DIM = 16

config_lines = [
    "--- CONFIGURACIÓN DEL MODELO ---",
    "",
    f"  VOCAB_SIZE    = {VOCAB_SIZE}",
    f"  MAX_LEN       = {MAX_LEN}",
    f"  EMBEDDING_DIM = {EMBEDDING_DIM}",
    f"  Semilla aleatoria fijada en: 42",
    "",
    "  [✓] Configuración lista",
]
print("\n".join(config_lines))
captura_terminal("terminal — configuración", config_lines, "configuracion")

# ============================================================
# DATOS (LLENADO AUTOMÁTICO)
# ============================================================

print("\n--- GENERANDO DATOS AUTOMÁTICAMENTE ---")

np.random.seed(42)
N_MUESTRAS = 32

X_raw = [list(np.random.randint(1, VOCAB_SIZE, size=np.random.randint(3, MAX_LEN + 1)))
         for _ in range(N_MUESTRAS)]
y_raw = np.random.randint(0, 2, size=N_MUESTRAS)

datos_lines = [
    "--- DATOS GENERADOS AUTOMÁTICAMENTE ---",
    "",
    f"  Total de muestras  : {N_MUESTRAS}",
    f"  Clase 1 (positivos): {int(y_raw.sum())}",
    f"  Clase 0 (negativos): {int((1 - y_raw).sum())}",
    f"  Longitud máx. seq. : {MAX_LEN}",
    "",
]
for i, (seq, label) in enumerate(zip(X_raw[:8], y_raw[:8])):
    datos_lines.append(f"  [{i+1:02d}] seq={seq}  label={label}")
datos_lines += ["  ...", f"  (mostrando 8 de {N_MUESTRAS})", "", "  [✓] Datos cargados"]

print("\n".join(datos_lines))
captura_terminal("terminal — carga de datos", datos_lines, "datos")

# ============================================================
# CAPTURA VISUAL: DISTRIBUCIÓN DE CLASES
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.patch.set_facecolor("#0f0f0f")

for ax in axes:
    ax.set_facecolor("#1a1a1a")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")

conteos = [int((1 - y_raw).sum()), int(y_raw.sum())]
colores  = ["#ff6b6b", "#00ff88"]
etiquetas = ["Clase 0\n(negativo)", "Clase 1\n(positivo)"]

bars = axes[0].bar(etiquetas, conteos, color=colores, width=0.5, zorder=3)
axes[0].set_title("Distribución de clases", color="white", fontsize=11, pad=10)
axes[0].tick_params(colors="white")
axes[0].set_facecolor("#1a1a1a")
axes[0].yaxis.grid(True, color="#333", linewidth=0.5, zorder=0)
for bar, val in zip(bars, conteos):
    axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.3,
                 str(val), ha="center", color="white", fontsize=12, fontweight="bold")

longitudes = [len(s) for s in X_raw]
axes[1].hist(longitudes, bins=range(2, MAX_LEN + 2), color="#4fc3f7",
             edgecolor="#0f0f0f", linewidth=0.8, zorder=3)
axes[1].set_title("Longitud de secuencias", color="white", fontsize=11, pad=10)
axes[1].tick_params(colors="white")
axes[1].yaxis.grid(True, color="#333", linewidth=0.5, zorder=0)
axes[1].set_xlabel("Tokens", color="#aaa", fontsize=9)
axes[1].set_ylabel("Frecuencia", color="#aaa", fontsize=9)

plt.tight_layout(pad=2)
guardar_captura(fig, "distribucion_datos")

# ============================================================
# PREPROCESAMIENTO
# ============================================================

X_padded = pad_sequences(X_raw, maxlen=MAX_LEN, padding="post", truncating="post")

split_idx  = int(len(X_padded) * 0.8)
X_train, X_test = X_padded[:split_idx], X_padded[split_idx:]
y_train, y_test = y_raw[:split_idx], y_raw[split_idx:]

pre_lines = [
    "--- PREPROCESAMIENTO ---",
    "",
    f"  Padding aplicado  : post (largo fijo = {MAX_LEN})",
    f"  División 80 / 20  :",
    f"    Train : {len(X_train)} muestras",
    f"    Test  : {len(X_test)} muestras",
    "",
    "  Ejemplo de secuencia con padding:",
    f"    Antes : {X_raw[0]}",
    f"    Después: {list(X_padded[0])}",
    "",
    "  [✓] Preprocesamiento completo",
]
print("\n".join(pre_lines))
captura_terminal("terminal — preprocesamiento", pre_lines, "preprocesamiento")

# ============================================================
# MODELO
# ============================================================

model = Sequential([
    Input(shape=(MAX_LEN,)),
    Embedding(input_dim=VOCAB_SIZE, output_dim=EMBEDDING_DIM),
    LSTM(64, return_sequences=True),
    Dropout(0.3),
    LSTM(32),
    Dropout(0.2),
    Dense(16, activation="relu"),
    Dense(1,  activation="sigmoid")
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

resumen_buf = io.StringIO()
model.summary(print_fn=lambda x: resumen_buf.write(x + "\n"))
resumen_texto = resumen_buf.getvalue().splitlines()

captura_terminal("terminal — arquitectura del modelo", resumen_texto, "arquitectura_modelo")

# ============================================================
# CALLBACK PARA CAPTURAR ÉPOCAS EN TIEMPO REAL
# ============================================================

class RegistroEpocas(Callback):
    def __init__(self):
        super().__init__()
        self.registros = []

    def on_epoch_end(self, epoch, logs=None):
        self.registros.append({
            "epoch": epoch + 1,
            "loss":     logs.get("loss",     0),
            "val_loss": logs.get("val_loss", 0),
            "acc":      logs.get("accuracy", 0),
            "val_acc":  logs.get("val_accuracy", 0),
        })

registro = RegistroEpocas()
early_stopping = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

print("\n--- ENTRENANDO ---")
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=50,
    batch_size=4,
    callbacks=[early_stopping, registro],
    verbose=1
)

# Captura resumen de épocas
epoch_lines = ["--- RESUMEN DE ÉPOCAS ---", ""]
for r in registro.registros:
    epoch_lines.append(
        f"  Época {r['epoch']:02d} | "
        f"loss {r['loss']:.4f} | val_loss {r['val_loss']:.4f} | "
        f"acc {r['acc']:.2%} | val_acc {r['val_acc']:.2%}"
    )
epoch_lines += ["", f"  Total épocas ejecutadas: {len(registro.registros)}", "  [✓] Entrenamiento finalizado"]
captura_terminal("terminal — historial de entrenamiento", epoch_lines, "historial_epocas")

# ============================================================
# CAPTURA VISUAL: CURVAS DE ENTRENAMIENTO
# ============================================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
fig.patch.set_facecolor("#0f0f0f")
fig.suptitle("Curvas de entrenamiento", color="white", fontsize=13, y=1.01)

epocas = [r["epoch"] for r in registro.registros]

for ax in [ax1, ax2]:
    ax.set_facecolor("#1a1a1a")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")
    ax.tick_params(colors="#aaa")
    ax.yaxis.grid(True, color="#333", linewidth=0.5, zorder=0)
    ax.set_xlabel("Época", color="#aaa", fontsize=9)

ax1.plot(epocas, [r["acc"]     for r in registro.registros],
         color="#00ff88", linewidth=2, label="Train", zorder=3)
ax1.plot(epocas, [r["val_acc"] for r in registro.registros],
         color="#ffd700", linewidth=2, linestyle="--", label="Validación", zorder=3)
ax1.set_title("Precisión", color="white", fontsize=11, pad=8)
ax1.set_ylabel("Accuracy", color="#aaa", fontsize=9)
ax1.legend(facecolor="#1a1a1a", labelcolor="white", fontsize=9)

ax2.plot(epocas, [r["loss"]     for r in registro.registros],
         color="#ff6b6b", linewidth=2, label="Train", zorder=3)
ax2.plot(epocas, [r["val_loss"] for r in registro.registros],
         color="#4fc3f7", linewidth=2, linestyle="--", label="Validación", zorder=3)
ax2.set_title("Pérdida (Loss)", color="white", fontsize=11, pad=8)
ax2.set_ylabel("Loss", color="#aaa", fontsize=9)
ax2.legend(facecolor="#1a1a1a", labelcolor="white", fontsize=9)

plt.tight_layout()
guardar_captura(fig, "curvas_entrenamiento")

# ============================================================
# EVALUACIÓN Y PREDICCIONES
# ============================================================

loss, acc = model.evaluate(X_test, y_test, verbose=0)
predicciones = model.predict(X_test, verbose=0)

eval_lines = [
    "--- EVALUACIÓN FINAL ---",
    "",
    f"  Pérdida final  : {loss:.4f}",
    f"  Precisión final: {acc:.2%}",
    "",
    "--- PREDICCIONES ---",
    "",
]
for i, p in enumerate(predicciones):
    clase = 1 if p[0] >= 0.5 else 0
    real  = y_test[i]
    ok    = "✓" if clase == real else "✗"
    eval_lines.append(
        f"  [{ok}] Muestra {i+1:02d}: prob={p[0]:.2%}  pred={clase}  real={real}"
    )
eval_lines += ["", "  [✓] Evaluación completa"]

print("\n".join(eval_lines))
captura_terminal("terminal — evaluación y predicciones", eval_lines, "evaluacion")

# ============================================================
# CAPTURA VISUAL: PREDICCIONES vs REAL
# ============================================================

fig, ax = plt.subplots(figsize=(10, 4))
fig.patch.set_facecolor("#0f0f0f")
ax.set_facecolor("#1a1a1a")
for spine in ax.spines.values():
    spine.set_edgecolor("#333")

probs  = [float(p[0]) for p in predicciones]
x_pos  = range(len(probs))
colores_barra = ["#00ff88" if (1 if p >= 0.5 else 0) == int(y_test[i]) else "#ff6b6b"
                 for i, p in enumerate(probs)]

ax.bar(x_pos, probs, color=colores_barra, width=0.6, zorder=3)
ax.axhline(0.5, color="#ffd700", linewidth=1.2, linestyle="--", label="Umbral 0.5")
ax.set_xticks(list(x_pos))
ax.set_xticklabels([f"M{i+1}" for i in x_pos], color="#aaa", fontsize=8)
ax.tick_params(colors="#aaa")
ax.set_ylabel("Probabilidad", color="#aaa", fontsize=9)
ax.set_title("Probabilidades predichas por muestra", color="white", fontsize=11, pad=8)
ax.yaxis.grid(True, color="#333", linewidth=0.5, zorder=0)

parche_ok  = mpatches.Patch(color="#00ff88", label="Predicción correcta")
parche_err = mpatches.Patch(color="#ff6b6b", label="Predicción incorrecta")
ax.legend(handles=[parche_ok, parche_err], facecolor="#1a1a1a",
          labelcolor="white", fontsize=9, loc="upper right")

plt.tight_layout()
guardar_captura(fig, "predicciones")

# ============================================================
# GUARDADO DEL MODELO
# ============================================================

ruta_modelo = os.path.join(OUTPUT_DIR, "modelo_py312.keras")
model.save(ruta_modelo)

save_lines = [
    "--- MODELO GUARDADO ---",
    "",
    f"  Ruta    : {ruta_modelo}",
    f"  Formato : .keras (estándar TF 2.16+)",
    "",
    "  [✓] Modelo guardado correctamente",
]
print("\n".join(save_lines))
captura_terminal("terminal — guardado del modelo", save_lines, "modelo_guardado")

# ============================================================
# RESUMEN FINAL
# ============================================================

total_capturas = captura_num[0]
resumen_lines = [
    "=" * 46,
    f"{'PROCESO FINALIZADO':^46}",
    "=" * 46,
    "",
    f"  Capturas generadas : {total_capturas}",
    f"  Carpeta de salida  : {OUTPUT_DIR}/",
    f"  Modelo guardado en : {ruta_modelo}",
    f"  Precisión final    : {acc:.2%}",
    "",
    "=" * 46,
]
print("\n".join(resumen_lines))
captura_terminal("terminal — resumen final", resumen_lines, "resumen_final")

print(f"\n✓ Todas las capturas están en: ./{OUTPUT_DIR}/")
