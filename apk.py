import streamlit as st
import os
import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

factory = StemmerFactory()
stemmer = factory.create_stemmer()

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = stemmer.stem(text)
    return text

docs = []
doc_names = []

folder = "dokumen"
for file in os.listdir(folder):
    if file.endswith(".txt"):
        with open(os.path.join(folder, file), encoding="utf-8") as f:
            docs.append(preprocess(f.read()))
            doc_names.append(file)

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(docs)

st.set_page_config(page_title="Search Kos Bandung", layout="centered")

st.markdown("<h1 style='text-align: center;'>Search Kos Bandung</h1>", unsafe_allow_html=True)

query = st.text_input("Cari kos (contoh: kos murah dekat itenas)")

if st.button("Search"):
    if query.strip() != "":
        query_clean = preprocess(query)
        query_vec = vectorizer.transform([query_clean])
        similarity = cosine_similarity(query_vec, tfidf_matrix)[0]

        results = sorted(
            enumerate(similarity),
            key=lambda x: x[1],
            reverse=True
        )

        st.subheader("Hasil Pencarian:")

        found = False
        for idx, score in results:
            if score > 0:
                found = True
                st.markdown(f"""
                **{doc_names[idx]}**  
                Skor Relevansi: `{score:.4f}`
                """)
                st.write("---")

        if not found:
            st.info("Tidak ditemukan dokumen yang relevan.")
    else:
        st.warning("Masukkan kata kunci pencarian.")
