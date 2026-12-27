
import streamlit as st
import pandas as pd
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Synthetic Data Generator",
    page_icon="🧬",
    layout="wide"
)

st.title("🧬 Synthetic Data Generator")
st.caption("Generazione e analisi di dati sintetici tramite VAE e LLM")

st.sidebar.header("Controllo sistema")
st.sidebar.success("Backend FastAPI configurato")
st.sidebar.info("LLM locale: Qwen 3 via Ollama")

# Cronologia AI
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# TABS
tab1, tab2, tab3, tab4 = st.tabs([
    "📁 Dataset",
    "🧠 Training VAE",
    "📊 Dati sintetici",
    "💬 AI Analyst"
])

# TAB 1 - UPLOAD
with tab1:
    st.header("Caricamento dataset")

    uploaded_file = st.file_uploader(
        "Carica un dataset CSV",
        type=["csv"]
    )

    if uploaded_file is not None:
        if st.button("Carica dataset sul backend"):
            try:
                response = requests.post(
                    f"{API_URL}/upload",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "text/csv"
                        )
                    },
                    timeout=60
                )
                response.raise_for_status()
                result = response.json()

                st.success(result["message"])
                st.write("Righe:", result["rows"])
                st.write("Colonne:", result["columns"])
                st.dataframe(pd.DataFrame(result["preview"]))

            except requests.exceptions.RequestException as e:
                st.error(f"Errore API: {e}")

# TAB 2 - TRAINING
with tab2:
    st.header("Addestramento VAE")

    st.write(
        "Il modello viene addestrato sul dataset Pima "
        "preprocessato attualmente configurato nel backend."
    )

    if st.button("Avvia Training", type="primary"):
        with st.spinner("Addestramento in corso..."):
            try:
                response = requests.post(
                    f"{API_URL}/train",
                    timeout=600
                )
                response.raise_for_status()
                st.success(response.json()["message"])

            except requests.exceptions.RequestException as e:
                st.error(f"Errore durante il training: {e}")

# TAB 3 - GENERATION
with tab3:
    st.header("Generazione dati sintetici")

    num_samples = st.number_input(
        "Numero di record da generare",
        min_value=1,
        max_value=10000,
        value=768
    )

    if st.button("Genera dati sintetici", type="primary"):
        with st.spinner("Generazione in corso..."):
            try:
                response = requests.post(
                    f"{API_URL}/generate",
                    params={"num_samples": int(num_samples)},
                    timeout=120
                )
                response.raise_for_status()
                result = response.json()

                st.success(result["message"])

                df = pd.DataFrame(result["preview"])
                st.write("Record generati:", result["rows"])
                st.dataframe(df)

                download_response = requests.get(
                    f"{API_URL}/download",
                    timeout=60
                )
                download_response.raise_for_status()

                st.download_button(
                    label="📥 Scarica dataset sintetico completo",
                    data=download_response.content,
                    file_name="pima_synthetic.csv",
                    mime="text/csv"
                )

            except requests.exceptions.RequestException as e:
                st.error(f"Errore durante la generazione o il download: {e}")

    st.divider()
    st.subheader("Confronto distribuzioni")

    try:
        st.image(
            "data/synthetic/distribution_comparison.png",
            caption="Distribuzione dati reali vs sintetici",
            use_container_width=True
        )
    except Exception:
        st.warning(
            "Grafico non ancora disponibile. "
            "Esegui prima la validazione."
        )

# TAB 4 - AI ANALYST
with tab4:
    st.header("💬 AI Analyst")
    st.write(
        "Interroga in linguaggio naturale il dataset sintetico "
        "utilizzando il modello Qwen 3 locale."
    )

    st.info(
        "Esempi: Qual è la media del glucosio? "
        "Mostrami le statistiche dell'età. "
        "Quali sono le correlazioni tra le variabili?"
    )

    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.write(item["content"])

    question = st.chat_input(
        "Scrivi una domanda sul dataset sintetico..."
    )

    if question:
        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Qwen sta analizzando i dati..."):
                try:
                    response = requests.post(
                        f"{API_URL}/ask",
                        json={"question": question},
                        timeout=180
                    )
                    response.raise_for_status()
                    result = response.json()

                    operation = result.get("operation")
                    column = result.get("column")
                    data = result.get("result")

                    st.write(f"**Operazione:** {operation}")

                    if column:
                        st.write(f"**Variabile:** {column}")

                    if operation == "mean":
                        value = data.get("mean")
                        st.metric(
                            label=f"Media di {column}",
                            value=f"{value:.2f}"
                        )

                    elif operation in ["describe", "correlation"]:
                        st.dataframe(pd.DataFrame(data))

                    answer = (
                        f"Operazione: {operation}\n"
                        f"Variabile: {column}\n"
                        f"Risultato: {data}"
                    )

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer
                    })

                except requests.exceptions.RequestException as e:
                    error_message = f"Errore di comunicazione con FastAPI: {e}"
                    st.error(error_message)

                except Exception as e:
                    error_message = f"Errore durante l'analisi: {e}"
                    st.error(error_message)

    if st.button("🗑️ Cancella conversazione"):
        st.session_state.chat_history = []
        st.rerun()
