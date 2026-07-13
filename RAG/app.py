import os
import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
from chunking_embedding import initialize_vector_store, get_available_corpora
from rag_graph import create_graph

load_dotenv()

# --- STREAMLIT UI ---

st.title("🦙 Local RAG with LangGraph & Llama 3.1")

# Sidebar for corpus settings
st.sidebar.header("Knowledge Base Settings")

# Hardcode to corpus_50 only
selected_corpus = "corpus_50"
st.sidebar.info(f"Using corpus: {selected_corpus}")

# Display corpus info
corpus_path = f"./data/corpora/{selected_corpus}"
if os.path.exists(corpus_path):
    file_count = len([
        f for f in os.listdir(corpus_path)
        if os.path.isfile(os.path.join(corpus_path, f))
    ])
    st.sidebar.info(f"Files in corpus: {file_count}")
else:
    st.sidebar.error("Corpus not found")
    selected_corpus = None

# Evaluation Mode Checkbox
st.sidebar.header("Evaluation Settings")
evaluation_mode = st.sidebar.checkbox(
    "Enable Evaluation Mode",
    value=False,
    help="Enable LLM-as-Judge evaluation using llama-maverick"
)

# Full Corpus Evaluation Button
st.sidebar.subheader("Corpus Evaluation")
if st.sidebar.button("Run Full Corpus Evaluation", type="primary"):
    with st.spinner("Running full corpus evaluation..."):
        try:
            from batch_evaluator import run_full_experiment

            summary_df = run_full_experiment()

            if not summary_df.empty:
                st.success("✓ Corpus evaluation completed successfully!")
                st.subheader("📊 Evaluation Results")

                # REMOVE AVG LATENCY COLUMN
                if "avg_latency" in summary_df.columns:
                    summary_df = summary_df.drop(columns=["avg_latency"])

                st.dataframe(summary_df)

                # Display degradation plots if available
                try:
                    from plot_results import load_summary_results, create_plots

                    summary_path = "results/summary_results.csv"
                    if os.path.exists(summary_path):
                        with st.spinner("Generating plots..."):
                            df = load_summary_results()

                            # Remove latency column before plotting display
                            if "avg_latency" in df.columns:
                                df = df.drop(columns=["avg_latency"])

                            create_plots(df)

                            plots_dir = "results/plots"
                            if os.path.exists(plots_dir):
                                plot_files = [
                                    f for f in os.listdir(plots_dir)
                                    if f.endswith('.png') and 'avg_latency' not in f
                                ]

                                if plot_files:
                                    st.subheader("📈 Performance Plots")
                                    for plot_file in plot_files:
                                        plot_path = os.path.join(plots_dir, plot_file)
                                        st.image(
                                            plot_path,
                                            caption=plot_file.replace('.png', '')
                                                             .replace('_', ' ')
                                                             .title()
                                        )

                except Exception as e:
                    st.error(f"Error generating plots: {str(e)}")
            else:
                st.error("✗ Corpus evaluation failed")

        except Exception as e:
            st.error(f"Error: {str(e)}")


# ===============================
# MAIN INTERFACE
# ===============================

if evaluation_mode:
    st.header("📊 Evaluation Mode")
    st.info(
        "Evaluation mode is enabled. Chat interface is hidden. "
        "Use 'Run Full Corpus Evaluation' in the sidebar to run batch evaluation."
    )

    summary_path = "results/summary_results.csv"
    if os.path.exists(summary_path):
        st.subheader("📈 Previous Evaluation Results")
        try:
            from plot_results import load_summary_results

            with st.spinner("Loading previous results..."):
                df = load_summary_results()

                # REMOVE AVG LATENCY COLUMN
                if "avg_latency" in df.columns:
                    df = df.drop(columns=["avg_latency"])

                st.dataframe(df)

                plots_dir = "results/plots"
                if os.path.exists(plots_dir):
                    plot_files = [
                        f for f in os.listdir(plots_dir)
                        if f.endswith('.png') and 'avg_latency' not in f
                    ]

                    if plot_files:
                        st.subheader("📈 Performance Plots")
                        for plot_file in plot_files:
                            plot_path = os.path.join(plots_dir, plot_file)
                            st.image(
                                plot_path,
                                caption=plot_file.replace('.png', '')
                                                 .replace('_', ' ')
                                                 .title()
                            )

        except Exception as e:
            st.error(f"Error loading previous results: {str(e)}")
    else:
        st.warning(
            "No previous evaluation results found. "
            "Run 'Full Corpus Evaluation' to generate results."
        )

else:
    # Normal Chat Interface

    if selected_corpus:
        with st.spinner(f"Loading knowledge base from {selected_corpus}..."):
            vs, docs = initialize_vector_store(selected_corpus)
            if vs:
                st.success(f"Knowledge Base Loaded from {selected_corpus}")
            else:
                st.error(f"Failed to load {selected_corpus}")
                st.stop()
    else:
        st.warning("Corpus not found. Please check data/corpora/corpus_50 directory.")
        st.stop()

    if "thread_id" not in st.session_state:
        import uuid
        st.session_state.thread_id = str(uuid.uuid4())

    if "selected_corpus" not in st.session_state:
        st.session_state.selected_corpus = selected_corpus

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask about your PDF documents..."):

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        config = {"configurable": {"thread_id": st.session_state.thread_id}}

        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            graph = create_graph()

            events = graph.stream(
                {
                    "messages": [HumanMessage(content=prompt)],
                    "corpus_name": st.session_state.selected_corpus,
                    "query": prompt,
                    "evaluation_mode": evaluation_mode,
                    "ground_truth": None
                },
                config,
                stream_mode="values"
            )

            final_response = ""
            for event in events:
                if "messages" in event:
                    last_msg = event["messages"][-1]
                    if isinstance(last_msg, AIMessage):
                        final_response = last_msg.content
                        message_placeholder.markdown(final_response)

        st.session_state.messages.append(
            {"role": "assistant", "content": final_response}
        )