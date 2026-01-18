import streamlit as st
import json
import os
from pathlib import Path
import hashlib
from eda import ArticlesAnalyzer
from pmc_parser import get_articles

from dotenv import load_dotenv
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer, CrossEncoder
from openai import OpenAI

from deepeval import evaluate as deepeval_evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (

    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
)

from collections import defaultdict

load_dotenv()

@st.cache_resource
def init_clients():
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    emb_model = SentenceTransformer("pritamdeka/S-PubMedBert-MS-MARCO")
    cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return client, emb_model, cross_encoder

@st.cache_resource
def load_and_index_data(_emb_model, chunks_path):
    chunks = []
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f.readlines():
            chunks.append(json.loads(line))
    
    chunks_hash = hashlib.md5(
        json.dumps([c["text"] for c in chunks], sort_keys=True).encode()
    ).hexdigest()
    
    cache_dir = Path("embedding_cache")
    cache_dir.mkdir(exist_ok=True)
    
    cache_file = cache_dir / f"embeddings_{chunks_hash}.json"
    index_file = cache_dir / f"index_{chunks_hash}.bin"
    
    if cache_file.exists() and index_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                cached_data = json.load(f)
                embeddings = np.array(cached_data["embeddings"]).astype(np.float32)
            
            index = faiss.read_index(str(index_file))
            
            return index, chunks
            
        except Exception as e:
            pass
    
    texts = [c["text"] for c in chunks]
    embeddings = _emb_model.encode(texts, convert_to_numpy=True).astype(np.float32)
    
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    
    try:
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump({
                "embeddings": embeddings.tolist(),
                "num_embeddings": len(embeddings),
                "dimension": dim,
                "model": "pritamdeka/S-PubMedBert-MS-MARCO",
                "chunks_hash": chunks_hash,
                "chunks_count": len(chunks)
            }, f, indent=2)
        
        faiss.write_index(index, str(index_file))
        
    except Exception as e:
        pass
    
    return index, chunks

def retrieve(query: str, index, chunks: list[dict], emb_model, cross_encoder, top_k: int = 3) -> list[dict]:
   
    q_emb = emb_model.encode([query], convert_to_numpy=True).astype(np.float32)
    distances, indices = index.search(q_emb, top_k * 10) 
    
    candidates = []
    for distance, idx in zip(distances[0], indices[0]):
        if idx < len(chunks): 
            chunk = chunks[idx].copy()
            chunk["distance"] = distance
            candidates.append(chunk)
    
    if len(candidates) <= top_k:
        return candidates[:top_k]
    
    pairs = [(query, chunk["text"]) for chunk in candidates]
    
    rerank_scores = cross_encoder.predict(pairs)
    
    for i, (chunk, score) in enumerate(zip(candidates, rerank_scores)):
        chunk["rerank_score"] = float(score)
    
    candidates.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
    
    final_results = []
    seen_content = set()
    
    for chunk in candidates:
        content_key = chunk["text"][:200].lower().replace("\n", " ").strip()
    
        is_duplicate = False
        for seen in seen_content:
            if content_key in seen or seen in content_key:
                is_duplicate = True
                break
        
        if not is_duplicate:
            seen_content.add(content_key)
            final_results.append(chunk)
        
        if len(final_results) >= top_k:
            break
    
    return final_results[:top_k]

def query_llm(query, context_chunks, client):
    source_mapping = {}
    citation_numbers = {}
    
    for i, chunk in enumerate(context_chunks):
        doc_id = chunk["doc_id"]
        if doc_id not in source_mapping:
            source_mapping[doc_id] = {
                "citation_number": len(source_mapping) + 1,
                "title": chunk["title"]
            }
        citation_numbers[i] = source_mapping[doc_id]["citation_number"]
    
    context_parts = []
    for i, chunk in enumerate(context_chunks):
        citation_num = citation_numbers[i]
        context_parts.append(
            f"[{citation_num}] ({chunk['title']} | {chunk['doc_id']}) {chunk['text']}"
        )
    
    context = "\n\n".join(context_parts)
    
    sources_list = []
    for doc_id, info in source_mapping.items():
        sources_list.append(f"{info['citation_number']}. {info['title']} | {doc_id}")
    
    sources = "\n".join(sources_list)

    prompt = f"""
You are a biomedical research assistant. Answer the question using ONLY the information from the provided context.

CONTEXT:
{context}

QUESTION: {query}

INSTRUCTIONS:
1. Base your answer STRICTLY on the context above
2. Be specific and factual
3. If the context doesn't contain enough information, say  "I'm sorry, I do not currently have that information. You can increase the number of chunks."
4. For lists or classifications, present them exactly as in the context

ANSWER:
"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        #max_tokens=2000, #добавить если ошибка  Could not parse response content as the length limit was reached
        
    )

    return response.choices[0].message.content, sources

def run_deepeval_evaluation(rows):
    test_cases = [
        LLMTestCase(
            input=r["question"],
            actual_output=r["answer"],
            expected_output=r["ground_truth"],
            retrieval_context=r["contexts"],
        )
        for r in rows
    ]

    metrics = [
        AnswerRelevancyMetric(model="gpt-3.5-turbo", include_reason=True),
        FaithfulnessMetric(model="gpt-3.5-turbo", include_reason=True),
        ContextualPrecisionMetric(model="gpt-3.5-turbo", include_reason=True),
        ContextualRecallMetric(model="gpt-3.5-turbo", include_reason=True),
        ContextualRelevancyMetric(model="gpt-3.5-turbo", include_reason=True),
    ]

    return deepeval_evaluate(test_cases=test_cases, metrics=metrics)

def main():
    st.set_page_config(
        page_title="RAG System - Alzheimer's Research",
        page_icon="Rag-agent Alzheimer's Research",
        layout="wide"
    )
    st.title(" RAG System for Alzheimer's Disease Research")
    st.markdown("---")
    
    client, emb_model, cross_encoder = init_clients()

    with st.spinner("Загрузка документов с PubMed Central..."):
        theme = "Alzheimer drug targets"
        get_articles(parsing_theme=theme)

    vis_path = Path("./analysis_results/visualizations")
    general_wc_path = vis_path / "general_wordcloud.png"
    top_words_path = vis_path / "top_words.png"    
    chunks_path = "./prepared_data/rag_chunks.jsonl"

    with st.spinner("Подготовка данных..."):
        if (not vis_path.exists() or 
        not general_wc_path.exists() or 
        not top_words_path.exists() or
        not os.path.exists(chunks_path) or 
        os.path.getsize(chunks_path) == 0):
            data = ArticlesAnalyzer("articles/Alzheimer drug targets")
            df = data.load()
            if df.empty:
                st.error(f"Папка с данными не найдена")
                st.info("Убедитесь, что файл существует по пути articles/Alzheimer drug targets.")
                return
            data.eda()
            data.export_rag_chunks()
    
    index, chunks = load_and_index_data(emb_model, chunks_path)
    
    st.sidebar.header("Настройки системы")
    top_k = st.sidebar.slider(
        "Количество релевантных отрывков (чанков)",
        min_value=1,
        max_value=10,
        value=3,
        help="Сколько релевантных фрагментов текста возвращать для генерации ответа"
    )
    
    st.sidebar.markdown("---")
    
    mode = st.radio(
        "Выберите режим работы:",
        ["Задать вопрос", "Оценить систему", "Эксплотаторный анализ"],
        horizontal=True
    )
    
    if mode == "Задать вопрос":
        st.header("Задайте вопрос о болезни Альцгеймера")
        

        query = st.text_input(
            "Ваш вопрос:",
            placeholder="Например: What is the multi-target-directed ligands strategy for Alzheimer's disease treatment?",
            help="Введите вопрос на английском языке для получения ответа на основе загруженных документов"
        )
        
        if st.button("Получить ответ", type="primary") and query:
            with st.spinner("Поиск информации и генерация ответа..."):
                context_chunks = retrieve(query, index, chunks, emb_model, cross_encoder, top_k=top_k)
                
                with st.expander("Показать найденные релевантные фрагменты"):
                    for i, chunk in enumerate(context_chunks):
                        st.markdown(f"**Фрагмент {i+1}** (ID: {chunk['doc_id']})")
                        st.caption(f"Заголовок: {chunk['title']}")
                        st.info(chunk['text'][:300] + ("..." if len(chunk['text']) > 300 else ""))
                        st.divider()
                
                answer, sources = query_llm(query, context_chunks, client)
                
                st.subheader("Ответ системы:")
                st.markdown(answer)
                
                with st.expander("Показать источники"):
                    st.markdown(sources)
    
    elif mode=="Оценить систему": 
        st.header("Оценка качества RAG-системы с помощью метрик")
        
        test_questions = [
        "What is the multi-target-directed ligands (MTDLs) strategy for Alzheimer's disease treatment?",
        "What main types of NPs exist?",
        "What is the blood–brain barrier (BBB)?",
        "What are the three main cellular components of the blood–brain barrier (BBB)?",
        "What are potential targets for Alzheimer's disease treatment?"
        ]
        
        test_ground_truths = [
        "The multi-target-directed ligands strategy involves developing a single molecule that can simultaneously affect several key targets/pathways in the Alzheimer's disease network.",
        "The main types include lipid-based nanoparticles, polymeric nanoparticles, and inorganic nanoparticles, each offering unique properties for drug delivery and targeting in Alzheimer's disease treatment.",
        "The blood-brain barrier (BBB) is a highly selective and protective interface that regulates the exchange of substances between the bloodstream and the central nervous system (CNS). It serves as a gatekeeper of the brain, maintaining the chemical composition of the neuronal environment for proper performance of neuronal circuits and synaptic transmission.",
        "The three main cellular components of the blood-brain barrier (BBB) are the brain's capillary endothelial cells, the end-feet of surrounding astrocytes, and pericytes.Together, these components form a highly selective physical and metabolic barrier that protects the central nervous system.",
        "Potential targets for Alzheimer’s treatment include amyloid-β (amyloid-beta) and tau pathways, cholinergic and NMDA receptors, neuroinflammation, oxidative stress/mitochondria, metal ions, MAOs, and other receptors such as 5-HT, H3, and PDEs."
        ]
        
        st.markdown("### Тестовые вопросы для оценки:")
        for i, (q, gt) in enumerate(zip(test_questions, test_ground_truths), 1):
            st.markdown(f"**Q{i}:** {q}")
            st.caption(f"Эталонный ответ: {gt}")
        
        if st.button("Запустить оценку модели", type="primary"):
            with st.spinner("Выполняется оценка системы..."):
                rows = []
                for question, ground_truth in zip(test_questions, test_ground_truths):
                    ctx = retrieve(question, index, chunks, emb_model, cross_encoder, top_k=top_k)
                    answer, _ = query_llm(question, ctx, client)
                    
                    rows.append({
                        "question": question,
                        "contexts": [c["text"] for c in ctx],
                        "answer": answer,
                        "ground_truth": ground_truth,
                    })
                
                try:
                    results = run_deepeval_evaluation(rows)
                    
                    metric_scores_sum = defaultdict(float)
                    metric_counts = defaultdict(int)
                    
                    for tr in results.test_results:
                        for md in tr.metrics_data:
                            metric_scores_sum[md.name] += md.score
                            metric_counts[md.name] += 1
                    
                    avg_scores = {}
                    for metric_name in metric_scores_sum:
                        if metric_counts[metric_name] > 0:
                            avg_scores[metric_name] = metric_scores_sum[metric_name] / metric_counts[metric_name]
                        else:
                            avg_scores[metric_name] = 0
                    
                    st.success("Оценка завершена!")
                    
                    tabs = st.tabs([
                        "Answer Relevancy",
                        "Faithfulness",
                        "Contextual Precision",
                        "Contextual Recall",
                        "Contextual Relevancy"
                    ])

                    metric_names = [
                        "Answer Relevancy",
                        "Faithfulness",
                        "Contextual Precision",
                        "Contextual Recall",
                        "Contextual Relevancy",
                    ]

                    for tab, metric_name in zip(tabs, metric_names):
                        with tab:
                            st.markdown(f"### {metric_name}")

                            for i, tr in enumerate(results.test_results, 1):
                                md = next((m for m in tr.metrics_data if m.name == metric_name), None)
                                if md is None:
                                    st.warning(f"Test #{i}: нет данных для метрики '{metric_name}'")
                                    continue

                                icon = ":)" if md.success else ":("
                                st.markdown(f"**Test #{i}: {tr.input}**")
                                st.write(f"{icon} Score: **{md.score:.2f}** | Threshold: **{md.threshold:.2f}**")

                                reason = getattr(md, "reason", "")
                                if reason:
                                    st.caption(reason)

                                with st.expander(f"Показать детали теста #{i}"):
                                    st.markdown("**Actual output:**")
                                    st.write(tr.actual_output)
                                    st.markdown("**Expected output:**")
                                    st.write(tr.expected_output)
                                    st.markdown("**Retrieval context:**")
                                    st.write(tr.retrieval_context)

                                st.divider()
        
                    st.markdown("---")
                    st.subheader("Итоговые результаты")
                    
                    col1, col2, col3, col4, col5 = st.columns(5)
                    with col1: 
                        st.metric("Answer Relevancy", f"{avg_scores.get('Answer Relevancy', 0):.1%}",
                                  help=f"Средний score: {avg_scores.get('Answer Relevancy', 0):.2f}")
                    with col2: 
                        st.metric("Faithfulness", f"{avg_scores.get('Faithfulness', 0):.1%}",
                                  help=f"Средний score: {avg_scores.get('Faithfulness', 0):.2f}")
                    with col3: 
                        st.metric("Contextual Precision", f"{avg_scores.get('Contextual Precision', 0):.1%}",
                                  help=f"Средний score: {avg_scores.get('Contextual Precision', 0):.2f}")
                    with col4: 
                        st.metric("Contextual Recall", f"{avg_scores.get('Contextual Recall', 0):.1%}",
                                  help=f"Средний score: {avg_scores.get('Contextual Recall', 0):.2f}")
                    with col5: 
                        st.metric("Contextual Relevancy", f"{avg_scores.get('Contextual Relevancy', 0):.1%}",
                                  help=f"Средний score: {avg_scores.get('Contextual Relevancy', 0):.2f}")
                    
                except Exception as e:
                    st.error(f"Ошибка при выполнении оценки: {e}")
                    st.info("Убедитесь, что у Вас установлены все зависимости и правильно настроен API ключ OpenAI.\nПовторите попытку.")
        
        st.markdown("---")
        with st.expander("Метрики DeepEval"):
            st.markdown("""
            **Метрики оценки:**
            1. **Answer Relevancy** -  метрика, определяющая насколько ответ RAG генератора релевантен вопросу.
            2. **Faithfulness** -  метрика, которая измеряет, насколько ответ соответствует контексту.
            3. **Contextual Precision** -  метрика, характеризующая точность выбора релевантного контекста.
            4. **Contextual Recall** -  метрика,показывающая насколько хорошо контекст извлечения инкапсулирует информацию в ожидаемый результат.
            5. **Contextual Relevancy** -  метрика, которая определяет, насколько хорошо RAG ранжирует контекст отрезков (чанков) на основе релевантности.
            """)
    else:  

        st.header("Эксплораторный анализ данных (EDA)")
        st.markdown("---")
        st.markdown("Источник данных: PubMed Central (PMC)")
        st.markdown("Тема: Alzheimer's Disease Drug Targets")
        
        st.markdown("---")
        
        if not general_wc_path.exists():
            st.warning(f":( Файл не найден: {general_wc_path}")
            st.info("Убедитесь, что файл существует по указанному пути.")
        else:
            st.subheader("Облако слов по всем документам")
            st.image(str(general_wc_path), width="stretch")
            st.caption("Облако слов показывает наиболее частотные термины в корпусе документов. Размер слова соответствует его частоте.")
        
        st.markdown("---")
        
        if not top_words_path.exists():
            st.warning(f":( Файл не найден: {top_words_path}")
            st.info("Убедитесь, что файл существует по указанному пути.")
        else:
            st.subheader("Топ-слов по частоте")
            st.image(str(top_words_path), )
            st.caption("Гистограмма показывает самые частотные слова в документах после обработки.")
        
        st.markdown("---")
        
        st.subheader("Информация о наборе данных")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Всего отрывков (чанков)", len(chunks))
        with col2:
            unique_sources = len(set(chunk["doc_id"] for chunk in chunks))
            st.metric("Уникальных источников", unique_sources)
        with col3:
            avg_chunk_len = int(np.mean([len(chunk["text"]) for chunk in chunks]))
            st.metric("Средняя длина отрывка (чанка)", f"{avg_chunk_len} символов")
        
if __name__ == "__main__":
    main()