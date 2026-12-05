
"""Testa uma mensagem digitada usando um modelo Naive Bayes treinado."""

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from src.train import download_dataset, load_dataset


def main():
    df = load_dataset(download_dataset())

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )),
        ("classifier", MultinomialNB(alpha=0.5))
    ])

    # Treina utilizando toda a base disponível
    model.fit(df["text"], df["label"])

    print("Classificador demonstrativo de SMS (base em inglês).")

    message = input("Digite uma mensagem: ").strip()

    if not message:
        print("Nenhuma mensagem foi digitada.")
        return

    prediction = model.predict([message])[0]
    probabilities = model.predict_proba([message])[0]

    classes = model.named_steps["classifier"].classes_
    probability = probabilities[list(classes).index(prediction)]

    print(f"Classificação: {'SPAM' if prediction == 'spam' else 'LEGÍTIMA'}")
    print(f"Probabilidade estimada: {probability:.1%}")


if __name__ == "__main__":
    main()
