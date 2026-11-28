import sys
import textwrap
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import cohen_kappa_score

sns.set_theme(style="whitegrid")

BASE_DIR     = Path(__file__).resolve().parent
CSV_PADRAO   = BASE_DIR.parent / "03_avaliacao" / "resultados" / "avaliacoes.csv"
SAIDA_PADRAO = BASE_DIR / "resultados" / "quality_report.pdf"

CRITERIA_COLS = [
    "correcao_tecnica",
    "alinhamento_material",
    "clareza_enunciado",
    "qualidade_alternativas",
    "adequacao_pedagogica",
]

RATING_ORDER = ["Inadequado", "Parcial", "Adequado"]
RATING_PALETTE = {"Adequado": "#4C7A63", "Parcial": "#D9A441", "Inadequado": "#B5533C"}


def load_and_clean_data(csv_path: str, rater_col: str = "avaliador_id",
                         expected_raters: int = 2):
    """Load the CSV, standardize text fields, and automatically keep only
    the raters who evaluated the FULL question set (guards against
    test/incomplete raters without hardcoding IDs)."""
    df = pd.read_csv(csv_path)

    str_cols = df.select_dtypes(include="object").columns
    for col in str_cols:
        df[col] = df[col].astype(str).str.strip()
        df.loc[df[col].isin(["nan", "None", ""]), col] = np.nan

    counts_per_rater = df.groupby(rater_col)["numero_global"].nunique()
    full_raters = counts_per_rater[counts_per_rater == counts_per_rater.max()].index.tolist()
    if len(full_raters) != expected_raters:
        print(f"Warning: expected {expected_raters} full raters, found {len(full_raters)}: {full_raters}")
    df = df[df[rater_col].isin(full_raters)].copy()

    valid_criteria = [c for c in CRITERIA_COLS if c in df.columns and df[c].notna().any()]

    return df, valid_criteria, full_raters


def calculate_approval_distribution(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    dist = (
        df.groupby([group_col, "decisao_final"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["Aprovar", "Rejeitar"], fill_value=0)
    )
    dist["total"] = dist.sum(axis=1)
    dist["pct_aprovado"] = (dist["Aprovar"] / dist["total"] * 100).round(1)
    return dist.sort_values("pct_aprovado", ascending=False)


def plot_approval_distribution(dist: pd.DataFrame, group_label: str, ax=None):
    ax = ax or plt.gca()
    dist[["Aprovar", "Rejeitar"]].plot(
        kind="bar", stacked=True, ax=ax,
        color=["#4C7A63", "#B5533C"], edgecolor="white", linewidth=0.8,
    )
    ax.set_title(f"Approved vs. Rejected Questions by {group_label}", fontsize=12, weight="bold")
    ax.set_xlabel(group_label)
    ax.set_ylabel("Number of Evaluations")
    ax.legend(title="Decision")
    ax.tick_params(axis="x", rotation=25)
    for i, (total, pct) in enumerate(zip(dist["total"], dist["pct_aprovado"])):
        ax.text(i, total + 0.5, f"{pct}%", ha="center", fontsize=9, weight="bold")
    return ax


def calculate_criteria_adequacy(df: pd.DataFrame, criteria: list) -> pd.DataFrame:
    """Count of Adequado/Parcial/Inadequado marks per criterion, across all
    rater evaluations."""
    counts = pd.DataFrame({
        c: df[c].value_counts().reindex(RATING_ORDER, fill_value=0) for c in criteria
    }).T
    return counts[RATING_ORDER]


def classify_questions_by_worst_rating(df: pd.DataFrame, criteria: list,
                                        question_col: str = "numero_global") -> pd.Series:
    """For each of the 45 questions, look at BOTH raters' marks across ALL
    criteria and classify by the worst rating found (Inadequado > Parcial >
    Adequado)."""
    severity = {"Inadequado": 2, "Parcial": 1, "Adequado": 0}
    reverse_severity = {v: k for k, v in severity.items()}

    def worst_status(group):
        values = group[criteria].values.ravel()
        values = values[pd.notna(values)]
        if len(values) == 0:
            return np.nan
        worst_score = max(severity.get(v, 0) for v in values)
        return reverse_severity[worst_score]

    per_question = df.groupby(question_col).apply(worst_status)
    return per_question.value_counts().reindex(["Adequado", "Parcial", "Inadequado"], fill_value=0)


def plot_criteria_adequacy(counts: pd.DataFrame, ax=None):
    ax = ax or plt.gca()
    counts.plot(kind="bar", stacked=True, ax=ax,
                color=[RATING_PALETTE[c] for c in counts.columns],
                edgecolor="white", linewidth=0.8)
    ax.set_title("Rating Distribution per Evaluation Criterion", fontsize=12, weight="bold")
    ax.set_xlabel("Criterion")
    ax.set_ylabel("Number of Ratings")
    ax.legend(title="Rating")
    ax.tick_params(axis="x", rotation=20)
    return ax


def plot_question_classification(question_counts: pd.Series, ax=None):
    ax = ax or plt.gca()
    colors = [RATING_PALETTE[i] for i in question_counts.index]
    bars = ax.bar(question_counts.index, question_counts.values, color=colors, edgecolor="white")
    ax.set_title("Overall Question Status\n(Worst Rating Across All Criteria & Raters)", fontsize=12, weight="bold")
    ax.set_xlabel("Status")
    ax.set_ylabel("Number of Questions (out of 45)")
    ax.bar_label(bars, padding=3, fontsize=10, weight="bold")
    return ax


def calculate_cohen_kappa(df: pd.DataFrame, criteria: list, raters: list,
                           question_col: str = "numero_global",
                           rater_col: str = "avaliador_id") -> pd.DataFrame:
    """Cohen's Kappa between the two raters for the final decision and for
    each evaluation criterion, aligned by question."""
    if len(raters) != 2:
        raise ValueError(f"Cohen's Kappa requires exactly 2 raters, found {len(raters)}: {raters}")
    r1, r2 = raters

    def kappa_for_column(col):
        pivot = df.pivot_table(index=question_col, columns=rater_col, values=col, aggfunc="first")
        pivot = pivot.dropna(subset=[r1, r2])
        if pivot.empty:
            return np.nan, np.nan, 0
        agreement_pct = (pivot[r1] == pivot[r2]).mean() * 100
        try:
            kappa = cohen_kappa_score(pivot[r1], pivot[r2])
        except ValueError:
            kappa = np.nan
        return kappa, agreement_pct, len(pivot)

    results = []
    kappa, agreement, n = kappa_for_column("decisao_final")
    results.append({"item": "Final Decision (Approve/Reject)", "kappa": kappa, "agreement_pct": agreement, "n": n})
    for c in criteria:
        kappa, agreement, n = kappa_for_column(c)
        results.append({"item": c, "kappa": kappa, "agreement_pct": agreement, "n": n})

    result_df = pd.DataFrame(results)
    result_df["interpretation"] = result_df["kappa"].apply(interpret_kappa)
    return result_df


def interpret_kappa(k: float) -> str:
    """Landis & Koch (1977) benchmark scale."""
    if pd.isna(k):
        return "N/A (insufficient variance)"
    if k < 0:
        return "No agreement"
    if k < 0.20:
        return "Slight"
    if k < 0.40:
        return "Fair"
    if k < 0.60:
        return "Moderate"
    if k < 0.80:
        return "Substantial"
    return "Almost perfect"


def plot_kappa(kappa_df: pd.DataFrame, ax=None):
    ax = ax or plt.gca()
    kvals = kappa_df["kappa"].fillna(0)
    colors = ["#B5533C" if k < 0.4 else "#D9A441" if k < 0.6 else "#4C7A63" for k in kvals]
    bars = ax.barh(kappa_df["item"], kvals, color=colors, edgecolor="white")
    ax.axvline(0.4, color="grey", linestyle="--", linewidth=0.8, label="Fair/Moderate threshold")
    ax.set_title("Inter-Rater Reliability — Cohen's Kappa", fontsize=12, weight="bold")
    ax.set_xlabel("Kappa Coefficient")
    ax.set_xlim(min(-0.1, kvals.min() - 0.05), 1.0)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.legend(fontsize=8)
    return ax


def calculate_rater_divergence_by_model(df: pd.DataFrame, criteria: list, raters: list,
                                         model_col: str = "modelo_llm",
                                         question_col: str = "numero_global") -> pd.Series:
    """For each model, % of (question, criterion) pairs where the 2 raters
    disagreed. Higher = that model's outputs were more ambiguous/inconsistent
    to judge."""
    r1, r2 = raters
    long_df = df.melt(id_vars=[question_col, model_col, "avaliador_id"],
                       value_vars=criteria, var_name="criterion", value_name="rating")
    pivot = long_df.pivot_table(index=[question_col, model_col, "criterion"],
                                 columns="avaliador_id", values="rating", aggfunc="first")
    pivot = pivot.dropna(subset=[r1, r2])
    pivot["disagree"] = pivot[r1] != pivot[r2]
    divergence = pivot.groupby(model_col)["disagree"].mean() * 100
    return divergence.sort_values(ascending=False).round(1)


def calculate_best_prompt_for_adequacy(df: pd.DataFrame, criteria: list,
                                        prompt_col: str = "persona") -> pd.Series:
    """% of 'Adequado' ratings per prompt/persona, across all criteria."""
    def pct_adequate(group):
        values = group[criteria].values.ravel()
        values = values[pd.notna(values)]
        return (values == "Adequado").mean() * 100 if len(values) else np.nan

    result = df.groupby(prompt_col).apply(pct_adequate).round(1)
    return result.sort_values(ascending=False)


def plot_advanced_insights(divergence: pd.Series, best_prompt: pd.Series, axes=None):
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ax1, ax2 = axes

    bars1 = ax1.bar(divergence.index, divergence.values, color="#B5533C", edgecolor="white")
    ax1.set_title("Rater Divergence Rate by Model", fontsize=11, weight="bold")
    ax1.set_ylabel("% of Criteria with Rater Disagreement")
    ax1.bar_label(bars1, fmt="%.1f%%", padding=3, fontsize=9)
    ax1.tick_params(axis="x", rotation=15)

    bars2 = ax2.bar(best_prompt.index, best_prompt.values, color="#4C7A63", edgecolor="white")
    ax2.set_title('"Adequado" Rate by Prompt/Persona', fontsize=11, weight="bold")
    ax2.set_ylabel("% of Ratings marked Adequado")
    ax2.bar_label(bars2, fmt="%.1f%%", padding=3, fontsize=9)
    ax2.tick_params(axis="x", rotation=15)

    return axes


def generate_key_insights(df: pd.DataFrame, approval_by_model: pd.DataFrame,
                           approval_by_prompt: pd.DataFrame, kappa_df: pd.DataFrame,
                           divergence: pd.Series, best_prompt: pd.Series,
                           question_status: pd.Series) -> list:
    """Builds a list of plain-language bullet strings entirely from the
    already-computed metrics — no hardcoded numbers, no formatting/PDF logic."""
    n_questions = df["numero_global"].nunique()
    best_model = approval_by_model["pct_aprovado"].idxmax()
    worst_model = approval_by_model["pct_aprovado"].idxmin()

    decision_kappa_row = kappa_df.loc[kappa_df["item"] == "Final Decision (Approve/Reject)"].iloc[0]
    criteria_kappa = kappa_df[kappa_df["item"] != "Final Decision (Approve/Reject)"]
    weakest_criterion = criteria_kappa.loc[criteria_kappa["kappa"].idxmin()]
    strongest_criterion = criteria_kappa.loc[criteria_kappa["kappa"].idxmax()]

    most_divergent_model = divergence.idxmax()
    least_divergent_model = divergence.idxmin()
    best_prompt_name = best_prompt.idxmax()

    fully_adequate = int(question_status.get("Adequado", 0))
    any_inadequate = int(question_status.get("Inadequado", 0))

    return [
        f"{best_model} has the highest approval rate ({approval_by_model.loc[best_model, 'pct_aprovado']:.1f}%), "
        f"while {worst_model} has the lowest ({approval_by_model.loc[worst_model, 'pct_aprovado']:.1f}%).",

        f"Inter-rater agreement on the final Approve/Reject decision is {decision_kappa_row['interpretation'].lower()} "
        f"(Kappa = {decision_kappa_row['kappa']:.2f}, {decision_kappa_row['agreement_pct']:.1f}% raw agreement) — "
        f"raters converge more on individual criteria than on the final call.",

        f"'{weakest_criterion['item']}' has the weakest rater agreement of all criteria "
        f"(Kappa = {weakest_criterion['kappa']:.2f}, {weakest_criterion['interpretation'].lower()}), suggesting its "
        f"rubric may need clearer definitions.",

        f"'{strongest_criterion['item']}' has the strongest rater agreement "
        f"(Kappa = {strongest_criterion['kappa']:.2f}, {strongest_criterion['interpretation'].lower()}).",

        f"{most_divergent_model} shows the highest rater divergence ({divergence[most_divergent_model]:.1f}% of "
        f"criteria disagreed on), while {least_divergent_model} shows the lowest ({divergence[least_divergent_model]:.1f}%) "
        f"— low approval does not necessarily mean raters agreed on why.",

        f"The '{best_prompt_name}' prompt/persona yields the highest rate of 'Adequado' ratings "
        f"({best_prompt[best_prompt_name]:.1f}% of all criteria marks).",

        f"Only {fully_adequate} of {n_questions} questions ({fully_adequate / n_questions * 100:.1f}%) were rated "
        f"fully 'Adequado' by both raters on every criterion; {any_inadequate} ({any_inadequate / n_questions * 100:.1f}%) "
        f"had at least one 'Inadequado' mark from either rater.",
    ]


class PDFReportBuilder:
    """Monta o relatório PDF: capa, páginas de texto, tabelas e gráficos."""

    PAGE_SIZE = (11, 8.5)
    HEADER_COLOR = "#2F3E46"
    ALT_ROW_COLOR = "#F2F2F2"

    def __init__(self, output_path: str):
        self.output_path = output_path
        self._pdf = PdfPages(output_path)

    def add_title_page(self, title: str, meta_lines: list):
        fig = plt.figure(figsize=self.PAGE_SIZE)
        fig.text(0.5, 0.62, title, ha="center", va="center", fontsize=22, weight="bold")
        y = 0.48
        for line in meta_lines:
            fig.text(0.5, y, line, ha="center", va="center", fontsize=11, color="#333333")
            y -= 0.035
        self._save_and_close(fig)

    def add_text_page(self, heading: str, bullet_lines: list):
        fig = plt.figure(figsize=self.PAGE_SIZE)
        fig.text(0.07, 0.93, heading, fontsize=16, weight="bold")
        y = 0.83
        for line in bullet_lines:
            wrapped = self._wrap_text(line, width=100)
            for j, sub_line in enumerate(wrapped):
                prefix = "•  " if j == 0 else "    "
                fig.text(0.09, y, f"{prefix}{sub_line}", fontsize=10.5, va="top")
                y -= 0.038
            y -= 0.015
        self._save_and_close(fig)

    def add_figure(self, fig, section_title: str = None, footnote: str = None):
        if section_title:
            fig.suptitle(section_title, fontsize=14, weight="bold", y=0.99)
        if footnote:
            fig.text(0.5, 0.005, footnote, ha="center", fontsize=8, color="#666666")
        fig.tight_layout(rect=[0, 0.02, 1, 0.95] if section_title else None)
        self._save_and_close(fig)

    def add_dataframe_table(self, df: pd.DataFrame, title: str, note: str = None):
        n_rows = len(df) + 1
        fig_height = min(self.PAGE_SIZE[1], max(2.5, 0.4 * n_rows + 1.8))
        fig, ax = plt.subplots(figsize=(self.PAGE_SIZE[0], fig_height))
        ax.axis("off")
        ax.set_title(title, fontsize=13, weight="bold", loc="left", pad=15)

        table = ax.table(
            cellText=df.values,
            colLabels=df.columns,
            cellLoc="center",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9.5)
        table.scale(1, 1.7)
        table.auto_set_column_width(col=list(range(len(df.columns))))

        for (row, _col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor(self.HEADER_COLOR)
                cell.set_text_props(color="white", weight="bold")
            elif row % 2 == 0:
                cell.set_facecolor(self.ALT_ROW_COLOR)

        if note:
            fig.text(0.05, 0.02, note, fontsize=8, color="#555555")
        self._save_and_close(fig)

    def close(self):
        self._pdf.close()
        print(f"PDF report saved to: {self.output_path}")

    def _save_and_close(self, fig):
        self._pdf.savefig(fig)
        plt.close(fig)

    @staticmethod
    def _wrap_text(text: str, width: int) -> list:
        return textwrap.wrap(text, width=width) or [""]


def build_report(csv_path: str, output_pdf: str = str(SAIDA_PADRAO)):
    df, criteria, raters = load_and_clean_data(csv_path)

    approval_by_model = calculate_approval_distribution(df, "modelo_llm")
    approval_by_prompt = calculate_approval_distribution(df, "persona")

    criteria_counts = calculate_criteria_adequacy(df, criteria)
    question_status = classify_questions_by_worst_rating(df, criteria)

    kappa_df = calculate_cohen_kappa(df, criteria, raters)

    divergence = calculate_rater_divergence_by_model(df, criteria, raters)
    best_prompt = calculate_best_prompt_for_adequacy(df, criteria)

    insights = generate_key_insights(
        df, approval_by_model, approval_by_prompt, kappa_df, divergence, best_prompt, question_status
    )

    print(f"Loaded {len(df)} evaluation rows | {df['numero_global'].nunique()} unique questions | raters: {raters}")
    print(f"Criteria analyzed: {criteria}")
    for line in insights:
        print(f"- {line}")

    builder = PDFReportBuilder(output_pdf)

    builder.add_title_page(
        "LLM-Generated Question Evaluation — Quality Report",
        [
            f"Generated on {datetime.now():%Y-%m-%d %H:%M}",
            f"{df['numero_global'].nunique()} questions · {len(df)} total evaluations · "
            f"raters: {', '.join(str(r) for r in raters)}",
            f"Criteria analyzed: {', '.join(criteria)}",
        ],
    )

    builder.add_text_page("Executive Summary — Key Insights", insights)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    plot_approval_distribution(approval_by_model, "Model", ax=axes[0])
    plot_approval_distribution(approval_by_prompt, "Prompt/Persona", ax=axes[1])
    builder.add_figure(fig, section_title="1. Approval / Rejection Distribution")
    builder.add_dataframe_table(
        approval_by_model.rename_axis("Model").reset_index(),
        "Approval Counts by Model",
    )
    builder.add_dataframe_table(
        approval_by_prompt.rename_axis("Prompt/Persona").reset_index(),
        "Approval Counts by Prompt/Persona",
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    plot_criteria_adequacy(criteria_counts, ax=axes[0])
    plot_question_classification(question_status, ax=axes[1])
    builder.add_figure(fig, section_title="2. Criteria Adequacy (Out of 45 Questions)")
    builder.add_dataframe_table(
        criteria_counts.rename_axis("Criterion").reset_index(),
        "Rating Counts per Criterion",
    )
    builder.add_dataframe_table(
        question_status.rename_axis("Status").reset_index(name="Number of Questions"),
        "Question Status Summary (out of 45)",
        note="Status reflects the worst rating found across both raters and all criteria for each question.",
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    plot_kappa(kappa_df, ax=ax)
    builder.add_figure(fig, section_title="3. Inter-Rater Reliability (Cohen's Kappa)")
    kappa_display = kappa_df.copy()
    kappa_display["kappa"] = kappa_display["kappa"].round(3)
    kappa_display["agreement_pct"] = kappa_display["agreement_pct"].round(1).astype(str) + "%"
    kappa_display.columns = ["Item", "Kappa", "Agreement", "N", "Interpretation"]
    builder.add_dataframe_table(
        kappa_display, "Cohen's Kappa — Full Results",
        note="Interpretation follows the Landis & Koch (1977) benchmark scale.",
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    plot_advanced_insights(divergence, best_prompt, axes=axes)
    builder.add_figure(fig, section_title="4. Advanced Insights")
    builder.add_dataframe_table(
        divergence.rename_axis("Model").reset_index(name="Rater Divergence (%)"),
        "Rater Divergence Rate by Model",
        note="Share of (question, criterion) pairs where the two raters disagreed.",
    )
    builder.add_dataframe_table(
        best_prompt.rename_axis("Prompt/Persona").reset_index(name="Adequacy Rate (%)"),
        "Adequacy Rate by Prompt/Persona",
        note="Share of all criterion ratings marked 'Adequado' for that prompt/persona.",
    )

    builder.close()


if __name__ == "__main__":
    csv_file = sys.argv[1] if len(sys.argv) > 1 else str(CSV_PADRAO)
    out_file = sys.argv[2] if len(sys.argv) > 2 else str(SAIDA_PADRAO)
    build_report(csv_file, out_file)