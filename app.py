import streamlit as st
import pandas as pd
import re
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from collections import Counter
import ufal.udpipe
from sklearn.feature_extraction.text import CountVectorizer
import numpy as np
from PIL import Image

mask_paths = {
    "Kruh": "masks/circle.png",
    "Hviezda": "masks/star.png",
    "Srdce": "masks/heart.png",
    "Oblak": "masks/cloud.png"
}


MODEL_PATH = "slovak-snk-ud-2.5-191206.udpipe"

@st.cache_resource
def load_udpipe_model():
    loaded_model = ufal.udpipe.Model.load(MODEL_PATH)
    return loaded_model

model = load_udpipe_model()

if not model:
    st.error("Nepodarilo sa načítať UDPipe model! Skontroluj cestu a súbor v repozitári.")
    st.stop()

def lemmatize_sentences_udpipe(text):
    """
    Vstup: text jedného abstraktu
    Výstup: zoznam skupín lematizovaných slov,
    pričom sa zachovávajú hranice viet a interpunkcie.
    """
    pipeline = ufal.udpipe.Pipeline(
        model,
        "tokenize",
        ufal.udpipe.Pipeline.DEFAULT,
        ufal.udpipe.Pipeline.NONE,
        "conllu"
)

    processed = pipeline.process(text)

    sequences = []
    current_sequence = []

    for line in processed.split("\n"):

        if line.strip() == "":
            if current_sequence:
                sequences.append(current_sequence)
                current_sequence = []
            continue

        if line.startswith("#"):
            continue

        parts = line.split("\t")

        if len(parts) < 4:
            continue

        token_id = parts[0]
        upos = parts[3]

        # Preskočenie viacslovných a pomocných tokenov
        if "-" in token_id or "." in token_id:
            continue

        # Interpunkcia ukončí aktuálnu skupinu slov
        if upos == "PUNCT":
            if current_sequence:
                sequences.append(current_sequence)
                current_sequence = []
            continue

        lemma = parts[2].lower()
        current_sequence.append(lemma)

    if current_sequence:
        sequences.append(current_sequence)

    return sequences
    
    lemmas = []
    for line in processed.split("\n"):
        if line.startswith("#") or line.strip() == "":
            continue
        parts = line.split("\t")
        if len(parts) >= 4:
            lemma = parts[2]
            lemmas.append(lemma.lower())
    return lemmas
    
with st.sidebar:
    st.title("Nastavenia")
    input_mode = st.radio(
    "Spôsob tvorby tagcloudu",
    [
        "Tradičné spracovanie textu",
        "Generatívny výstup (pojmy a váhy)"
    ]
)
    st.subheader("NLP")
    ngram_type = st.selectbox(
        "Typ výrazov",
        ["Jednoslovné", "Bigramy", "Trigramy"]
    )
    stopwords_input = st.text_area(
        "Vlastné stop slová (oddelené čiarkou)",
        "bakalársky,cieľ,práca,analýza,časť,praktický,teória,teoretický,jednotlivý,prirodzený,uvedený,preskúmať,vhodný,následne,možnosť,zaoberať,venovať,slúžiť,oblasť"
    )
    min_freq = st.slider(
        "Minimálna frekvencia",
        1, 20, 2
    )
    st.subheader("Vizualizácia")
    n_words = st.slider(
        "Počet slov",
        10, 200, 50
    )
    colormap = st.selectbox(
        "Farebná schéma",
        ["viridis", "plasma", "magma", "cividis"]
    )
    bg_color = st.selectbox(
        "Pozadie",
        ["white", "black"]
    )
    mask_type = st.selectbox(
        "Tvar tagcloudu",
        ["Žiadny", "Kruh", "Hviezda", "Srdce", "Oblak"]
)
st.title("Tagcloud systém pre abstrakty záverečných prác")
if input_mode == "Tradičné spracovanie textu":
    uploaded_file = st.file_uploader(
        "Nahraj CSV súbor s abstraktmi",
        type="csv",
        key="traditional"
    )
else:
    uploaded_file = st.file_uploader(
        "Nahraj CSV súbor s pojmami a váhami",
        type="csv",
        key="generative"
    )

slovak_stopwords = [
    "a", "aby", "aj", "ale", "ani", "ako", "ani", "sa", "som", "si", "sú", "je",
    "že", "zo", "za", "na", "v", "do", "po", "pre", "od", "k", "so", "bez", "o",
    "alebo", "tak", "ten", "tá", "to", "s", "sa", "sú", "sa", "už", "do", "pri",
    "sa", "ako", "pretože", "keď", "ktorý", "ktorá", "ktoré", "ale", "teda", "táto",
    "podľa", "napriek", "byť", "zároveň", "vrátane", "mnohý", "určený", "toto", "ona", "on",
    "(", ")", ",", ".", "jeho", "jej", "viacero", "pričom", "ich", "mať", "sem", "dva", "tri", "najmä", "aký", "medzi", "tento"
]


if uploaded_file and input_mode == "Tradičné spracovanie textu":

    df = pd.read_csv(
        uploaded_file,
        encoding="utf-8-sig",
        sep=None,
        engine="python"
)

    df.columns = [
        str(c).replace("\ufeff", "").strip().lower()
        for c in df.columns
]

    if "abstrakt" not in df.columns:
        st.error("CSV súbor musí obsahovať stĺpec 'abstrakt'.")
        st.write("Načítané stĺpce:", list(df.columns))
        st.stop()

    abstracts = (
        df["abstrakt"]
        .dropna()
        .astype(str)
        .str.strip()
)

    abstracts = abstracts[abstracts != ""]

    if abstracts.empty:
        st.error("CSV súbor neobsahuje žiadne neprázdne abstrakty.")
        st.stop()

    sequences = []

    for abstract in abstracts:
        sequences.extend(lemmatize_sentences_udpipe(abstract))

    # Zoznam všetkých lem pre štatistiky
    lemmas = [
        word
        for sequence in sequences
        for word in sequence
    ]

    text = " ".join(abstracts)

    # Štatistiky datasetu
    st.subheader("Štatistiky datasetu")

    num_tokens = len(lemmas)
    num_unique_lemmas = len(set(lemmas))

    col1, col2, col3 = st.columns(3)
    col1.metric("Abstrakty", len(abstracts))
    col2.metric("Počet tokenov", num_tokens)
    col3.metric("Unikátne lemy", num_unique_lemmas)


    # STOP SLOVÁ
    custom_stopwords = [
        w.strip().lower()
        for w in stopwords_input.split(",")
        if w.strip()
    ]

    all_stopwords = set(slovak_stopwords + custom_stopwords)

    # FILTROVANIE A TVORBA VÝRAZOV
    if ngram_type == "Jednoslovné":

        filtered_lemmas = [
            word
            for word in lemmas
            if word not in all_stopwords and len(word) > 1
        ]

        words_counter = Counter(filtered_lemmas)

    elif ngram_type == "Bigramy":

        words_counter = Counter()

        for sequence in sequences:
            for i in range(len(sequence) - 1):

                phrase = sequence[i:i + 2]

                if all(
                    word not in all_stopwords and len(word) > 1
                    for word in phrase
                ):
                    words_counter[" ".join(phrase)] += 1

    else:  # Trigramy

        words_counter = Counter()

        for sequence in sequences:
            for i in range(len(sequence) - 2):

                phrase = sequence[i:i + 3]

                if all(
                    word not in all_stopwords and len(word) > 1
                    for word in phrase
                ):
                    words_counter[" ".join(phrase)] += 1

    # Filter minimálnej frekvencie
    words_counter = Counter(
        {w: c for w, c in words_counter.items() if c >= min_freq}
    )

    # Výber najčastejších výrazov
    words_counter = Counter(
        dict(words_counter.most_common(n_words))
    )

    # MASKA
    mask = None

    if mask_type != "Žiadny":
        img = Image.open(mask_paths[mask_type]).convert("L")
        mask = 255 - np.array(img)

    # WORDCLOUD
    if not words_counter:
        st.warning("Pre zvolené nastavenia sa nenašli žiadne výrazy.")
        st.stop()

    wc = WordCloud(
        width=800,
        height=400,
        background_color=bg_color,
        colormap=colormap,
        max_words=n_words,
        mask=mask,
        relative_scaling=1.0,
        contour_width=1,
        contour_color="white",
        random_state=42
    ).generate_from_frequencies(words_counter)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")

    st.pyplot(fig)

    import io

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    buf.seek(0)

    # Tabuľka frekvencií
    top_df = pd.DataFrame(
        words_counter.most_common(n_words),
        columns=["Slovo", "Frekvencia"]
    )

    st.subheader("Frekvencie slov")
    st.dataframe(top_df)

    csv = top_df.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        label="Stiahnuť frekvencie slov (CSV)",
        data=csv,
        file_name="frekvencie_slov.csv",
        mime="text/csv"
    )

    st.download_button(
        label="Stiahnuť tagcloud ako PNG",
        data=buf,
        file_name="tagcloud.png",
        mime="image/png"
    )

    
elif uploaded_file and input_mode == "Generatívny výstup (pojmy a váhy)":

    df_ai = pd.read_csv(uploaded_file, encoding="utf-8-sig", sep=None, engine="python")

    df_ai.columns = [
        str(c).replace("\ufeff", "").strip().lower()
        for c in df_ai.columns
    ]

    df_ai = df_ai.rename(columns={"váha": "vaha"})

    if not {"pojem", "vaha"}.issubset(df_ai.columns):
        st.error("CSV musí obsahovať stĺpce 'pojem' a 'vaha'.")
        st.write("Načítané stĺpce:", list(df_ai.columns))
        st.stop()
    df_ai["pojem"] = df_ai["pojem"].astype(str).str.strip()
    df_ai["vaha"] = pd.to_numeric(df_ai["vaha"], errors="coerce")

    df_ai = df_ai.dropna(subset=["vaha"])
    df_ai = df_ai[df_ai["pojem"] != ""]

    if not df_ai["vaha"].isin([1, 2, 3]).all():
        st.error("Váhy musia byť v rozsahu 1 až 3.")
        st.stop()

    ai_weights = (
        df_ai.groupby("pojem", sort=False)["vaha"]
        .mean()
        .to_dict()
)

    words_counter = {
        word: weight ** 2
        for word, weight in ai_weights.items()
}
    
    # Vizualizácia
    if not words_counter:
        st.warning("Pre zvolené nastavenia sa nenašli žiadne pojmy.")
        st.stop()

    mask = None
    if mask_type != "Žiadny":
        img = Image.open(mask_paths[mask_type]).convert("L")
        mask = 255 - np.array(img)

    wc = WordCloud(
        width=800,
        height=400,
        background_color=bg_color,
        colormap=colormap,
        max_words=n_words,
        mask=mask,
        contour_width=1,
        contour_color="white",
        random_state=42
    ).generate_from_frequencies(words_counter)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)

    import io
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    buf.seek(0)

    # Tabuľka pojmov a váh
    top_df = pd.DataFrame(
        ai_weights.items(),
        columns=["Pojem", "Váha"]
).sort_values("Váha", ascending=False)

    st.subheader("Pojmy a ich váhy")
    st.dataframe(top_df)

    csv = top_df.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        label="Stiahnuť pojmy a váhy (CSV)",
        data=csv,
        file_name="ai_pojmy_a_vahy.csv",
        mime="text/csv"
    )

    st.download_button(
        label="Stiahnuť tagcloud ako PNG",
        data=buf,
        file_name="tagcloud_ai.png",
        mime="image/png"
    )
    


