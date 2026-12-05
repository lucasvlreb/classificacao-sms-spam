"""Treinamento e avaliação de classificadores de SMS spam.

Executar na raiz do projeto:
    python -m src.train
"""
from __future__ import annotations

import argparse
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
DATA_FILE = DATA_DIR / "SMSSpamCollection"
RANDOM_STATE = 42


def download_dataset() -> Path:
    """Baixa a base oficial da UCI se o arquivo ainda não existir."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DATA_FILE.exists():
        return DATA_FILE

    print("Baixando a SMS Spam Collection da UCI...")
    request = urllib.request.Request(
        DATA_URL, headers={"User-Agent": "Mozilla/5.0"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        archive_bytes = response.read()

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        member = next(
            (name for name in archive.namelist()
             if name.split("/")[-1] == "SMSSpamCollection"),
            None
        )
        if member is None:
            raise FileNotFoundError("O arquivo SMSSpamCollection não foi encontrado no ZIP.")
        DATA_FILE.write_bytes(archive.read(member))

    print(f"Base salva em: {DATA_FILE}")
    return DATA_FILE


def load_dataset(path: Path) -> pd.DataFrame:
    """Lê os rótulos ham/spam e o texto das mensagens."""
    df = pd.read_csv(
        path, sep="\t", header=None, names=["label", "text"],
        encoding="utf-8", quoting=3
    )
    df = df.dropna(subset=["label", "text"])
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["label"].isin(["ham", "spam"])]
    df = df[df["text"].str.len() > 0]
    return df.drop_duplicates(subset=["text"]).reset_index(drop=True)


def build_models() -> dict:
    """Cria a linha de base e dois modelos de aprendizagem de máquina."""
    # A vetorização TF-IDF fica dentro do Pipeline para ser ajustada
    # somente com os textos do conjunto de treinamento.
    return {
        "Linha de base (classe majoritária)": DummyClassifier(
            strategy="most_frequent"
        ),
        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(
                lowercase=True, strip_accents="unicode",
                ngram_range=(1, 2), min_df=2, sublinear_tf=True
            )),
            ("classifier", MultinomialNB(alpha=0.5))
        ]),
        "Árvore de decisão": Pipeline([
            ("tfidf", TfidfVectorizer(
                lowercase=True, strip_accents="unicode",
                ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                max_features=10000
            )),
            ("classifier", DecisionTreeClassifier(
                max_depth=30, min_samples_leaf=2,
                class_weight="balanced", random_state=RANDOM_STATE
            ))
        ]),
    }


def evaluate(y_true, y_pred) -> dict:
    """Métricas da classe positiva 'spam'."""
    return {
        "acuracia": accuracy_score(y_true, y_pred),
        "precisao_spam": precision_score(y_true, y_pred, pos_label="spam", zero_division=0),
        "recall_spam": recall_score(y_true, y_pred, pos_label="spam", zero_division=0),
        "f1_spam": f1_score(y_true, y_pred, pos_label="spam", zero_division=0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Classificador de SMS spam")
    parser.add_argument("--data", type=Path, default=None,
                        help="Caminho opcional para SMSSpamCollection")
    args = parser.parse_args()

    data_path = args.data if args.data else download_dataset()
    df = load_dataset(data_path)
    if df.empty:
        raise ValueError("A base está vazia ou não contém rótulos ham/spam válidos.")

    print("\n=== RESUMO DA BASE ===")
    print(f"Mensagens após limpeza: {len(df)}")
    print(df["label"].value_counts().to_string())

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"],
        test_size=0.20, random_state=RANDOM_STATE, stratify=df["label"]
    )

    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    models = build_models()
    rows = []
    reports = {}

    for name, model in models.items():
        print(f"\nTreinando: {name}")
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metrics = evaluate(y_test, predictions)
        rows.append({"modelo": name, **metrics})
        reports[name] = classification_report(
            y_test, predictions, labels=["ham", "spam"],
            target_names=["legítima (ham)", "spam"], zero_division=0,
            output_dict=True
        )

        matrix = confusion_matrix(y_test, predictions, labels=["ham", "spam"])
        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=["Legítima", "Spam"]
        )
        fig, ax = plt.subplots(figsize=(5, 4))
        display.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"Matriz de confusão — {name}")
        fig.tight_layout()
        safe_name = (
            name.lower().replace(" ", "_")
            .replace("(", "").replace(")", "")
            .replace("ã", "a").replace("í", "i")
        )
        fig.savefig(FIGURES_DIR / f"matriz_{safe_name}.png", dpi=160)
        plt.close(fig)

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "metricas.csv", index=False, encoding="utf-8-sig")
    (RESULTS_DIR / "relatorios_classificacao.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Gráfico comparativo das métricas.
    metric_cols = ["acuracia", "precisao_spam", "recall_spam", "f1_spam"]
    ax = results.set_index("modelo")[metric_cols].plot(
        kind="bar", figsize=(11, 6), ylim=(0, 1), rot=12
    )
    ax.set_title("Comparação dos modelos no conjunto de teste")
    ax.set_ylabel("Pontuação")
    ax.set_xlabel("")
    ax.legend(["Acurácia", "Precisão (spam)", "Recall (spam)", "F1 (spam)"])
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "comparacao_metricas.png", dpi=160)
    plt.close()

    print("\n=== RESULTADOS NO CONJUNTO DE TESTE ===")
    print(results.to_string(index=False, formatters={
        col: "{:.4f}".format for col in metric_cols
    }))
    print("\nArquivos gerados nas pastas results/ e figures/.")
    print("Atenção: interprete as métricas considerando que a base contém mensagens em inglês.")


if __name__ == "__main__":
    main()
