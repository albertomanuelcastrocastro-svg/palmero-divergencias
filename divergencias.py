"""
PALMERO - Servicio de Divergencias
====================================
Servicio independiente que calcula divergencias precio/volumen,
precio/MACD y estado del RSI, por timeframe, para XRPUSDT y SOLUSDT.

No depende de los servicios existentes (superb-growth, sincere-gentleness).
Expone un endpoint JSON que Claude puede consultar bajo demanda.

Despliegue: Railway, como servicio nuevo independiente.
"""

import os
import time
import requests
import numpy as np
from datetime import datetime, timezone
from flask import Flask, jsonify

app = Flask(__name__)

# Configuracion
SYMBOLS = ["XRPUSDT", "SOLUSDT"]
TIMEFRAMES = {
    "1m": "1m",
    "5m": "5m",
    "15m": "15m",
    "1h": "1h",
    "4h": "4h",
}
BINANCE_BASE = "https://data-api.binance.vision/api/v3/klines"
NUM_VELAS = 60  # ventana para buscar maximos/minimos recientes

# Cache simple en memoria (evita golpear Binance en cada request)
_cache = {}
_cache_ttl = 30  # segundos


def fetch_klines(symbol, interval, limit=NUM_VELAS):
    """Descarga velas OHLCV de Binance publico."""
    key = (symbol, interval)
    now = time.time()
    if key in _cache and now - _cache[key]["ts"] < _cache_ttl:
        return _cache[key]["data"]

    url = f"{BINANCE_BASE}?symbol={symbol}&interval={interval}&limit={limit}"
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    raw = resp.json()

    # Cada vela: [open_time, open, high, low, close, volume, close_time, ...]
    closes = np.array([float(k[4]) for k in raw])
    highs = np.array([float(k[2]) for k in raw])
    lows = np.array([float(k[3]) for k in raw])
    volumes = np.array([float(k[5]) for k in raw])

    data = {"closes": closes, "highs": highs, "lows": lows, "volumes": volumes}
    _cache[key] = {"ts": now, "data": data}
    return data


def ema(values, period):
    """EMA simple."""
    alpha = 2 / (period + 1)
    result = np.zeros_like(values)
    result[0] = values[0]
    for i in range(1, len(values)):
        result[i] = alpha * values[i] + (1 - alpha) * result[i - 1]
    return result


def macd(closes, fast=12, slow=26, signal=9):
    """Devuelve (macd_line, signal_line, histogram)."""
    ema_fast = ema(closes, fast)
    ema_slow = ema(closes, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def rsi(closes, period=14):
    """RSI clasico."""
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)

    avg_gain = np.zeros_like(closes)
    avg_loss = np.zeros_like(closes)

    avg_gain[period] = gains[:period].mean()
    avg_loss[period] = losses[:period].mean()

    for i in range(period + 1, len(closes)):
        avg_gain[i] = (avg_gain[i - 1] * (period - 1) + gains[i - 1]) / period
        avg_loss[i] = (avg_loss[i - 1] * (period - 1) + losses[i - 1]) / period

    rs = np.divide(avg_gain, avg_loss, out=np.full_like(avg_gain, np.nan), where=avg_loss != 0)
    rsi_vals = 100 - (100 / (1 + rs))
    rsi_vals[:period] = np.nan
    return rsi_vals


def find_recent_extremes(values, window=20):
    """Encuentra el indice del maximo y minimo en la ventana mas reciente."""
    recent = values[-window:]
    offset = len(values) - window
    idx_max = offset + int(np.argmax(recent))
    idx_min = offset + int(np.argmin(recent))
    return idx_max, idx_min


def detectar_divergencia(precio, indicador, window=20):
    """
    Compara los dos ultimos pivotes de precio con el indicador
    en esos mismos puntos. Devuelve 'alcista', 'bajista' o 'ninguna'.

    Logica simplificada:
    - Si precio hace minimo mas bajo que el minimo anterior, pero el
      indicador hace minimo mas alto -> divergencia alcista.
    - Si precio hace maximo mas alto que el maximo anterior, pero el
      indicador hace maximo mas bajo -> divergencia bajista.
    """
    if len(precio) < window * 2:
        return "datos_insuficientes"

    # Dividir en dos mitades para comparar pivotes
    primera_mitad_precio = precio[-window * 2:-window]
    segunda_mitad_precio = precio[-window:]
    primera_mitad_ind = indicador[-window * 2:-window]
    segunda_mitad_ind = indicador[-window:]

    min_precio_1 = np.min(primera_mitad_precio)
    min_precio_2 = np.min(segunda_mitad_precio)
    max_precio_1 = np.max(primera_mitad_precio)
    max_precio_2 = np.max(segunda_mitad_precio)

    min_ind_1 = np.nanmin(primera_mitad_ind)
    min_ind_2 = np.nanmin(segunda_mitad_ind)
    max_ind_1 = np.nanmax(primera_mitad_ind)
    max_ind_2 = np.nanmax(segunda_mitad_ind)

    # Divergencia alcista: precio hace minimo mas bajo, indicador minimo mas alto
    if min_precio_2 < min_precio_1 and min_ind_2 > min_ind_1:
        return "alcista"

    # Divergencia bajista: precio hace maximo mas alto, indicador maximo mas bajo
    if max_precio_2 > max_precio_1 and max_ind_2 < max_ind_1:
        return "bajista"

    return "ninguna"


def divergencia_volumen(closes, volumes, window=20):
    """
    Divergencia precio/volumen:
    - Si el precio sube (tramo reciente) con volumen decreciente -> 'subida_sin_volumen'
    - Si el precio baja con volumen decreciente -> 'bajada_sin_volumen'
    - Si el precio sube con volumen creciente -> 'subida_con_volumen'
    - Si el precio baja con volumen creciente -> 'bajada_con_volumen'
    """
    if len(closes) < window * 2:
        return "datos_insuficientes"

    precio_inicio = closes[-window * 2]
    precio_fin = closes[-1]
    vol_primera_mitad = volumes[-window * 2:-window].mean()
    vol_segunda_mitad = volumes[-window:].mean()

    precio_subio = precio_fin > precio_inicio
    volumen_creciente = vol_segunda_mitad > vol_primera_mitad

    if precio_subio and not volumen_creciente:
        return "subida_sin_volumen"
    if precio_subio and volumen_creciente:
        return "subida_con_volumen"
    if not precio_subio and not volumen_creciente:
        return "bajada_sin_volumen"
    return "bajada_con_volumen"


def calcular_indicadores(symbol, tf_label, interval):
    data = fetch_klines(symbol, interval)
    closes = data["closes"]

    macd_line, signal_line, hist = macd(closes)
    rsi_vals = rsi(closes)

    precio_actual = float(closes[-1])
    rsi_actual = float(rsi_vals[-1]) if not np.isnan(rsi_vals[-1]) else None

    div_macd = detectar_divergencia(closes, hist)
    div_rsi = detectar_divergencia(closes, rsi_vals)
    div_vol = divergencia_volumen(closes, data["volumes"])

    rsi_zona = "neutral"
    if rsi_actual is not None:
        if rsi_actual >= 70:
            rsi_zona = "sobrecompra"
        elif rsi_actual <= 30:
            rsi_zona = "sobreventa"

    return {
        "tf": tf_label,
        "precio": precio_actual,
        "macd_hist": round(float(hist[-1]), 5),
        "macd_hist_anterior": round(float(hist[-2]), 5),
        "rsi": round(rsi_actual, 2) if rsi_actual is not None else None,
        "rsi_zona": rsi_zona,
        "divergencia_macd": div_macd,
        "divergencia_rsi": div_rsi,
        "divergencia_volumen": div_vol,
    }


@app.route("/divergencias/<symbol>")
def divergencias_symbol(symbol):
    symbol = symbol.upper()
    if symbol not in SYMBOLS:
        return jsonify({"error": f"simbolo no soportado: {symbol}"}), 400

    resultado = {
        "simbolo": symbol,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "timeframes": {},
    }
    for label, interval in TIMEFRAMES.items():
        try:
            resultado["timeframes"][label] = calcular_indicadores(symbol, label, interval)
        except Exception as e:
            resultado["timeframes"][label] = {"error": str(e)}

    return jsonify(resultado)


@app.route("/divergencias")
def divergencias_todos():
    resultado = {"timestamp_utc": datetime.now(timezone.utc).isoformat()}
    for symbol in SYMBOLS:
        resultado[symbol] = {}
        for label, interval in TIMEFRAMES.items():
            try:
                resultado[symbol][label] = calcular_indicadores(symbol, label, interval)
            except Exception as e:
                resultado[symbol][label] = {"error": str(e)}
    return jsonify(resultado)
@app.route("/divergencias/t/<bust>")
def divergencias_nocache(bust):
    return divergencias_todos()

@app.route("/")
def home():
    return jsonify({
        "servicio": "PALMERO - Divergencias",
        "endpoints": [
            "/divergencias - todos los simbolos y timeframes",
            "/divergencias/<symbol> - ej. /divergencias/XRPUSDT",
        ],
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)
