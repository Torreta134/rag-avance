from pathlib import Path

import rutas  # noqa: F401  (fija la raíz del proyecto)
import matplotlib

matplotlib.use("Agg")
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
    "figure.dpi": 200,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

SENS_CSV = Path("results/sensitivity.csv")

# Pesos de la matriz (suman 1.00)
WEIGHTS = {"calidad": 0.30, "respaldo": 0.20, "abstencion": 0.20, "latencia": 0.15, "recursos": 0.10, "licencia": 0.05}
# Mismo orden que WEIGHTS
SCENARIOS = {
    "Pesos del informe": list(WEIGHTS.values()),
    "Pesos iguales": [1 / 6] * 6,
    "Prioriza calidad": [0.50, 0.20, 0.15, 0.05, 0.05, 0.05],
    "Prioriza velocidad y recursos": [0.20, 0.10, 0.10, 0.30, 0.25, 0.05],
}
MODEL_ORDER = ["llama3.2:1b", "gemma3:4b", "qwen2.5:3b"]
COLORS = {"llama3.2:1b": "#4C72B0", "gemma3:4b": "#DD8452", "qwen2.5:3b": "#55A868"}


def plot_quality(metrics: pd.DataFrame) -> None:
    cols = [
        ("em_answerable", "EM\n(respondibles)"),
        ("f1_answerable", "F1\n(respondibles)"),
        ("cited_in_context_rate", "Cita literal"),
        ("evidence_supported_rate", "Cita literal\ny pertinente"),
        ("unanswerable_abstention_rate", "Abstención\n(no respond.)"),
        ("format_ok_rate", "Formato\ncorrecto"),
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
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_quality_metrics.png")
    plt.close(fig)


def bar_labels(ax, bars, fmt="{:.2f} s") -> None:
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(b.get_height()), ha="center", va="bottom", fontsize=8)


def plot_latency(metrics: pd.DataFrame) -> None:
    mt = metrics.set_index("model_tag").loc[MODEL_ORDER]
    x = np.arange(len(MODEL_ORDER))
    w = 0.25
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.7, 1]})
    bar_labels(ax1, ax1.bar(x - w, mt["prompt_s_p50_nocache"], w, label="Leer el prompt", color="#CCB974"))
    bar_labels(ax1, ax1.bar(x, mt["eval_s_p50_warm"], w, label="Generar la respuesta", color="#4C72B0"))
    bar_labels(ax1, ax1.bar(x + w, mt["infer_s_p50_nocache"], w, label="Inferencia total sin caché", color="#C44E52"))
    ax1.set_xticks(x, MODEL_ORDER)
    ax1.set_ylabel("Segundos (mediana)")
    ax1.set_title("Tiempo de inferencia, sin carga")
    ax1.legend(frameon=False, loc="upper left", fontsize=8)
    ax1.set_ylim(0, mt["infer_s_p50_nocache"].max() * 1.35)
    bar_labels(ax2, ax2.bar(x, mt["tok_per_s_p50_warm"], 0.5, color=[COLORS[m] for m in MODEL_ORDER]), "{:.1f}")
    ax2.set_xticks(x, MODEL_ORDER)
    ax2.set_title("Tokens generados por segundo")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_latency_p50_p95.png")
    plt.close(fig)


def plot_load_vs_inference(metrics: pd.DataFrame) -> None:
    mt = metrics.set_index("model_tag").loc[MODEL_ORDER]
    x = np.arange(len(MODEL_ORDER))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    bar_labels(ax, ax.bar(x - w, mt["load_s_first_call"], w, label="Carga del modelo (1ª llamada)", color="#8172B3"))
    bar_labels(ax, ax.bar(x, mt["prompt_s_p50_nocache"], w, label="Leer el prompt, documento nuevo", color="#CCB974"))
    bar_labels(ax, ax.bar(x + w, mt["prompt_s_p50_run2"], w, label="Leer el prompt, corrida 2 (caché)", color="#64B5CD"))
    ax.set_xticks(x, MODEL_ORDER)
    ax.set_ylabel("Segundos")
    ax.set_ylim(0, mt["load_s_first_call"].max() * 1.15)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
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
        "revisar",
    ]
    pretty = {
        "correcto_exacto": "Exact Match correcto",
        "abstencion_correcta": "Abstención correcta",
        "span_largo_o_formato": "Span largo / formato",
        "gold_ruidoso_squad": "Gold ruidoso SQuAD",
        "error_extraccion_contexto": "Error de extracción",
        "fallo_abstencion": "Fallo de abstención",
        "revisar": "Pendiente de revisión",
    }
    palette = ["#55A868", "#64B5CD", "#CCB974", "#8172B3", "#DD8452", "#C44E52", "#999999"]

    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    bottom = np.zeros(len(MODEL_ORDER))
    for lbl, col in zip(labels, palette):
        counts = [int(((r1["model_tag"] == m) & (r1["human_label"] == lbl)).sum()) for m in MODEL_ORDER]
        if not any(counts):
            continue
        ax.bar(MODEL_ORDER, counts, bottom=bottom, label=pretty[lbl], color=col, width=0.48)
        for idx, c in enumerate(counts):
            if c > 0:
                ax.text(idx, bottom[idx] + c / 2, str(c), ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        bottom += np.array(counts)

    ax.set_ylabel("Preguntas (de 20 en dev)")
    ax.set_ylim(0, 22)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_human_error_breakdown.png")
    plt.close(fig)


def build_decision_matrix(metrics: pd.DataFrame) -> pd.DataFrame:
    cfg = yaml.safe_load(MODELS_YAML.read_text(encoding="utf-8"))
    size_gb = {m["tag"]: float(m["size_on_disk"].split()[0]) for m in cfg["models"]}

    lic = {m["tag"]: float(m["license_score"]) for m in cfg["models"]}
    mt = metrics.set_index("model_tag").loc[MODEL_ORDER]
    best_lat = mt["infer_s_p50_nocache"].min()
    best_gb = min(size_gb.values())

    # Puntaje 1-5. Proporciones: 1 + 4p. Tiempo y tamaño: 1 + 4 * (mejor / valor).
    # Calidad usa solo las respondibles para no contar la abstención dos veces.
    scores = pd.DataFrame({
        "calidad": 1 + 4 * (mt["em_answerable"] + mt["f1_answerable"]) / 2,
        "respaldo": 1 + 4 * mt["evidence_supported_rate"],
        "abstencion": 1 + 4 * (mt["unanswerable_abstention_rate"] - mt["over_abstention_rate"]).clip(lower=0),
        "latencia": 1 + 4 * best_lat / mt["infer_s_p50_nocache"],
        "recursos": 1 + 4 * best_gb / pd.Series(size_gb),
        "licencia": pd.Series(lic),
    }).loc[MODEL_ORDER]

    df = scores.round(2)
    df["total"] = (scores * pd.Series(WEIGHTS)).sum(axis=1).round(2)
    df = df.sort_values("total", ascending=False)
    df["ranking"] = range(1, len(df) + 1)
    df.to_csv(DECISION_CSV, index_label="model_tag", encoding="utf-8-sig")

    sens = pd.DataFrame({n: (scores * pd.Series(dict(zip(WEIGHTS, w)))).sum(axis=1).round(2)
                         for n, w in SCENARIOS.items()}).T
    sens.to_csv(SENS_CSV, index_label="escenario", encoding="utf-8-sig")
    print("\n=== SENSIBILIDAD ===\n" + sens.to_string())
    return df.reset_index()


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(RUNS_CSV)
    metrics = pd.read_csv(METRICS_CSV)

    plot_quality(metrics)
    plot_latency(metrics)
    plot_load_vs_inference(metrics)
    plot_error_breakdown(runs)
    decision = build_decision_matrix(metrics)

    print("Figuras generadas:", sorted(p.name for p in FIG_DIR.glob("*.png")))
    print("\n=== MATRIZ DE DECISION PONDERADA ===")
    print(decision.to_string(index=False))


if __name__ == "__main__":
    main()
