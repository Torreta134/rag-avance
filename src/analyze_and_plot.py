import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

RUNS_CSV = Path("results/runs.csv")
METRICS_CSV = Path("results/metrics_by_model.csv")
MODELS_YAML = Path("config/models.yaml")
FIG_DIR = Path("results/figures")
DECISION_CSV = Path("results/decision_matrix.csv")

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

MODEL_ORDER = ["llama3.2:1b", "gemma3:4b", "qwen2.5:3b"]
COLORS = {"llama3.2:1b": "#4C72B0", "gemma3:4b": "#DD8452", "qwen2.5:3b": "#55A868"}


def plot_quality(metrics: pd.DataFrame) -> None:
    cols = [
        ("em_overall", "EM global"),
        ("f1_overall", "F1 global"),
        ("unanswerable_abstention_rate", "Abstención\n(no resp.)"),
        ("cited_in_context_rate", "Cita en\ncontexto"),
        ("format_ok_rate", "Formato OK"),
    ]
    x = np.arange(len(cols))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, m in enumerate(MODEL_ORDER):
        row = metrics.loc[metrics["model_tag"] == m].iloc[0]
        vals = [float(row[c]) * 100 for c, _ in cols]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=m, color=COLORS[m])
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 1.5,
                f"{b.get_height():.0f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in cols])
    ax.set_ylim(0, 115)
    ax.set_ylabel("Porcentaje (%)")
    ax.set_title("Comparación de calidad, abstención y respaldo documental (split dev)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_quality_metrics.png")
    plt.close(fig)


def plot_latency(metrics: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    x = np.arange(len(MODEL_ORDER))
    width = 0.32

    p50 = [float(metrics.loc[metrics["model_tag"] == m, "eval_s_p50_warm"].iloc[0]) for m in MODEL_ORDER]
    p95 = [float(metrics.loc[metrics["model_tag"] == m, "eval_s_p95_warm"].iloc[0]) for m in MODEL_ORDER]
    tps = [float(metrics.loc[metrics["model_tag"] == m, "tok_per_s_p50_warm"].iloc[0]) for m in MODEL_ORDER]

    b1 = ax1.bar(x - width / 2, p50, width, label="Mediana (p50)", color="#4C72B0")
    b2 = ax1.bar(x + width / 2, p95, width, label="Percentil 95 (p95)", color="#C44E52")
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"{b.get_height():.2f}s", ha="center", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(MODEL_ORDER)
    ax1.set_ylabel("Segundos (sin 1ª carga)")
    ax1.set_ylim(0, max(p95) * 1.2)
    ax1.set_title("Latencia de generación en caliente (eval_s)")
    ax1.legend(frameon=False)

    b3 = ax2.bar(x, tps, width=0.45, color=[COLORS[m] for m in MODEL_ORDER])
    for b in b3:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.25, f"{b.get_height():.1f}", ha="center", fontsize=9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(MODEL_ORDER)
    ax2.set_ylabel("Tokens / segundo (mediana)")
    ax2.set_ylim(0, max(tps) * 1.2)
    ax2.set_title("Velocidad de generación (tok/s)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_latency_p50_p95.png")
    plt.close(fig)


def plot_load_vs_inference(runs: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    x = np.arange(len(MODEL_ORDER))
    width = 0.24

    load_1st, prompt_warm, eval_warm = [], [], []
    for m in MODEL_ORDER:
        sub = runs[runs["model_tag"] == m].reset_index(drop=True)
        load_1st.append(float(sub.loc[0, "load_s"]))
        warm = sub.iloc[1:]
        prompt_warm.append(float(warm["prompt_eval_s"].median()))
        eval_warm.append(float(warm["eval_s"].median()))

    b1 = ax.bar(x - width, load_1st, width, label="Carga inicial (1ª llamada, load_s)", color="#8172B3")
    b2 = ax.bar(x, prompt_warm, width, label="Eval. prompt p50 (en caliente)", color="#CCB974")
    b3 = ax.bar(x + width, eval_warm, width, label="Generación p50 (eval_s, en caliente)", color="#55A868")
    for b in list(b1) + list(b2) + list(b3):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"{b.get_height():.2f}s", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_ORDER)
    ax.set_ylabel("Segundos")
    ax.set_ylim(0, max(load_1st) * 1.2)
    ax.set_title("Separación de tiempo de carga inicial vs inferencia en caliente")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_load_vs_inference.png")
    plt.close(fig)


def plot_error_breakdown(runs: pd.DataFrame) -> None:
    r1 = runs[runs["run_idx"] == 1].copy()
    labels = [
        "correcto_exacto",
        "abstencion_correcta",
        "span_largo_o_formato",
        "gold_ruidoso_squad",
        "error_extraccion_contexto",
        "fallo_abstencion",
    ]
    pretty = {
        "correcto_exacto": "Exact Match correcto",
        "abstencion_correcta": "Abstención correcta",
        "span_largo_o_formato": "Span largo / formato",
        "gold_ruidoso_squad": "Gold ruidoso SQuAD",
        "error_extraccion_contexto": "Error de extracción",
        "fallo_abstencion": "Fallo de abstención",
    }
    palette = ["#55A868", "#64B5CD", "#CCB974", "#8172B3", "#DD8452", "#C44E52"]

    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    bottom = np.zeros(len(MODEL_ORDER))
    for lbl, col in zip(labels, palette):
        counts = [int(((r1["model_tag"] == m) & (r1["human_label"] == lbl)).sum()) for m in MODEL_ORDER]
        bars = ax.bar(MODEL_ORDER, counts, bottom=bottom, label=pretty[lbl], color=col, width=0.48)
        for idx, c in enumerate(counts):
            if c > 0:
                ax.text(idx, bottom[idx] + c / 2, str(c), ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        bottom += np.array(counts)

    ax.set_ylabel("Preguntas (de 20 en dev)")
    ax.set_ylim(0, 22)
    ax.set_title("Desglose de revisión manual por modelo (20 preguntas dev, R1=R2)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_human_error_breakdown.png")
    plt.close(fig)


def build_decision_matrix(metrics: pd.DataFrame) -> pd.DataFrame:
    cfg = yaml.safe_load(MODELS_YAML.read_text(encoding="utf-8"))
    size_gb = {m["tag"]: float(m["size_on_disk"].split()[0]) for m in cfg["models"]}

    # Pesos de decisión (suman 1.00)
    weights = {
        "calidad_em_f1": 0.30,
        "respaldo_documental": 0.20,
        "abstencion": 0.20,
        "latencia_inferencia": 0.15,
        "recursos_ram_disco": 0.10,
        "licencia": 0.05,
    }
    # Puntajes en escala 1-5 basados en las métricas observadas y ficha técnica
    rows = []
    for m in MODEL_ORDER:
        row = metrics.loc[metrics["model_tag"] == m].iloc[0]
        # Calidad: promedio EM global y F1 global escalado a 1-5
        qual_raw = 0.5 * float(row["em_overall"]) + 0.5 * float(row["f1_overall"])
        s_qual = round(1.0 + 4.0 * min(qual_raw / 0.70, 1.0), 2)
        # Respaldo documental: cita en contexto (ponderando cumplimiento de formato)
        s_cite = round(1.0 + 4.0 * float(row["cited_in_context_rate"]), 2)
        # Abstención: 1 si 0%, hasta 5 si 100% sin sobre-abstención
        abst_net = max(0.0, float(row["unanswerable_abstention_rate"]) - float(row["over_abstention_rate"]))
        s_abst = round(1.0 + 4.0 * abst_net, 2)
        # Latencia en caliente (eval_s_p50_warm): <=1s -> 5.0, ~4.3s -> 3.0
        p50 = float(row["eval_s_p50_warm"])
        s_lat = round(max(1.0, min(5.0, 5.5 - 0.55 * p50)), 2)
        # Recursos (tamaño en disco respecto a 8 GB RAM): 1.3GB -> 4.8, 1.9GB -> 4.2, 3.4GB -> 2.7
        gb = size_gb[m]
        s_res = round(max(1.0, min(5.0, 6.1 - gb)), 2)
        # Licencia: todas abiertas con términos de uso/investigación (Llama Community / Gemma / Qwen Research)
        s_lic = 4.0

        total = round(
            weights["calidad_em_f1"] * s_qual
            + weights["respaldo_documental"] * s_cite
            + weights["abstencion"] * s_abst
            + weights["latencia_inferencia"] * s_lat
            + weights["recursos_ram_disco"] * s_res
            + weights["licencia"] * s_lic,
            3,
        )
        rows.append({
            "model_tag": m,
            "calidad_em_f1_w0.30": s_qual,
            "respaldo_documental_w0.20": s_cite,
            "abstencion_w0.20": s_abst,
            "latencia_inferencia_w0.15": s_lat,
            "recursos_ram_disco_w0.10": s_res,
            "licencia_w0.05": s_lic,
            "puntaje_ponderado_5": total,
        })

    df = pd.DataFrame(rows).sort_values("puntaje_ponderado_5", ascending=False).reset_index(drop=True)
    df["ranking"] = df.index + 1
    df.to_csv(DECISION_CSV, index=False, encoding="utf-8-sig")
    return df


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(RUNS_CSV)
    metrics = pd.read_csv(METRICS_CSV)

    plot_quality(metrics)
    plot_latency(metrics)
    plot_load_vs_inference(runs)
    plot_error_breakdown(runs)
    decision = build_decision_matrix(metrics)

    print("Figuras generadas:", sorted(p.name for p in FIG_DIR.glob("*.png")))
    print("\n=== MATRIZ DE DECISION PONDERADA ===")
    print(decision.to_string(index=False))


if __name__ == "__main__":
    main()
