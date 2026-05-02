"""
Movie Information Retrieval System - Gradio Interface
"""

import json
import math
import re
from collections import defaultdict
import gradio as gr

# ─────────────────────────────────────────
#  STOP WORDS
# ─────────────────────────────────────────
STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "was", "are", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can", "need", "dare",
    "ought", "used", "it", "its", "this", "that", "these", "those", "i",
    "me", "my", "we", "our", "you", "your", "he", "him", "his", "she",
    "her", "they", "them", "their", "who", "which", "what", "when",
    "where", "how", "not", "no", "nor", "so", "yet", "both", "either",
    "each", "few", "more", "most", "other", "some", "such", "than",
    "too", "very", "just", "as", "into", "about", "up", "out", "if",
    "then", "because", "while", "although", "after", "before"
}


# ─────────────────────────────────────────
#  SIMPLE STEMMER
# ─────────────────────────────────────────
def stem(word: str) -> str:
    if len(word) <= 3:
        return word
    if word.endswith('ing') and len(word) > 4:
        return word[:-3]
    if word.endswith('ed') and len(word) > 3:
        return word[:-2]
    if word.endswith('s') and len(word) > 2 and not word.endswith('ss'):
        return word[:-1]
    if word.endswith('er'):
        return word[:-2]
    if word.endswith('en'):
        return word[:-2]
    return word


# ─────────────────────────────────────────
#  PREPROCESSING
# ─────────────────────────────────────────
def preprocess(text: str) -> list[str]:
    if not text or not isinstance(text, str):
        return []
    
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    tokens = [stem(t) for t in tokens]
    return tokens


# ─────────────────────────────────────────
#  LOAD DATA
# ─────────────────────────────────────────
with open("movies_data.json", "r", encoding="utf-8") as f:
    MOVIES = json.load(f)

print(f"[INFO] Loaded {len(MOVIES)} movies")

# ─────────────────────────────────────────
#  BUILD INVERTED INDEX
# ─────────────────────────────────────────
INDEX = defaultdict(lambda: defaultdict(int))

for idx, movie in enumerate(MOVIES):
    # Build searchable text from all fields
    title = movie.get("title", "")
    description = movie.get("description", "")
    genres = " ".join(movie.get("genre", []))
    director = movie.get("director", "")
    cast = " ".join(movie.get("cast", []))
    
    full_text = f"{title} {description} {genres} {director} {cast}"
    tokens = preprocess(full_text)
    
    for token in tokens:
        INDEX[token][idx] += 1

# Convert to regular dict
INDEX = {term: dict(postings) for term, postings in INDEX.items()}
N = len(MOVIES)
DF = {term: len(postings) for term, postings in INDEX.items()}

print(f"[INFO] Built index with {len(INDEX)} unique terms")
print(f"[INFO] Sample terms: {list(INDEX.keys())[:10]}")


# ─────────────────────────────────────────
#  TF-IDF SCORING
# ─────────────────────────────────────────
def compute_tfidf_scores(query_tokens: list[str]) -> dict:
    scores = defaultdict(float)
    for token in query_tokens:
        if token not in INDEX:
            continue
        postings = INDEX[token]
        df = DF[token]
        idf = math.log((N + 1) / (df + 1)) + 1
        for doc_id, tf in postings.items():
            tf_weight = 1 + math.log(tf) if tf > 0 else 0
            scores[doc_id] += tf_weight * idf
    return scores


# ─────────────────────────────────────────
#  SEARCH FUNCTION
# ─────────────────────────────────────────
def search(query: str, top_k: int = 10) -> list:
    """Search movies and return results with relevance scores"""
    if not query or not query.strip():
        return []
    
    query_tokens = preprocess(query)
    if not query_tokens:
        return []
    
    scores = compute_tfidf_scores(query_tokens)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    
    results = []
    for doc_id, score in ranked:
        movie = MOVIES[doc_id]
        results.append({
            "id": doc_id + 1,  # 1-indexed for display
            "title": movie.get("title", ""),
            "year": movie.get("year", ""),
            "genres": ", ".join(movie.get("genre", [])),
            "director": movie.get("director", ""),
            "cast": ", ".join(movie.get("cast", [])[:3]),
            "description": movie.get("description", ""),
            "score": round(score, 4)
        })
    
    return results


# ─────────────────────────────────────────
#  PREPROCESS DEMO
# ─────────────────────────────────────────
def preprocess_demo(text: str):
    """Show each step of the preprocessing pipeline"""
    if not text or not text.strip():
        return ["", "", "", "", ""]
    
    original = text
    
    # Step 1: Normalize
    normalized = text.lower()
    normalized = re.sub(r"[^a-z\s]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    
    # Step 2: Tokenize
    tokenized = normalized.split()
    
    # Step 3: Remove stop words
    no_stop = [t for t in tokenized if t not in STOP_WORDS and len(t) > 1]
    
    # Step 4: Stem
    stemmed = [stem(t) for t in no_stop]
    
    return [
        original,
        normalized,
        ", ".join(tokenized),
        ", ".join(no_stop),
        ", ".join(stemmed)
    ]


# ─────────────────────────────────────────
#  INDEX STATS
# ─────────────────────────────────────────
def get_index_stats():
    """Return index statistics"""
    avg_terms = round(sum(len(p) for p in INDEX.values()) / N, 2) if N > 0 else 0
    return {
        "total_movies": N,
        "unique_terms": len(INDEX),
        "avg_terms_per_doc": avg_terms,
    }


# ─────────────────────────────────────────
#  TERM LOOKUP
# ─────────────────────────────────────────
def lookup_term(term: str):
    """Look up a term in the inverted index"""
    if not term or not term.strip():
        return []
    
    term = term.lower().strip()
    term = stem(term)
    
    if term not in INDEX:
        return []
    
    results = []
    for doc_id, tf in INDEX[term].items():
        movie = MOVIES[doc_id]
        results.append({
            "id": doc_id + 1,
            "title": movie.get("title", ""),
            "year": movie.get("year", ""),
            "term_frequency": tf
        })
    
    return sorted(results, key=lambda x: x["term_frequency"], reverse=True)


# ─────────────────────────────────────────
#  EVALUATION
# ─────────────────────────────────────────
def evaluate(query: str, relevant_ids_str: str, top_k: int = 10):
    """Compute precision, recall, and F1 for a query"""
    if not query or not query.strip():
        return ["", "", "", "", "", "", []]
    
    # Parse relevant IDs
    try:
        relevant_ids = [int(x.strip()) - 1 for x in relevant_ids_str.split(",") if x.strip()]
    except:
        return ["Invalid IDs", "0", "0", "0", "0", "0", []]
    
    if not relevant_ids:
        return ["No relevant IDs", "0", "0", "0", "0", "0", []]
    
    # Get search results
    query_tokens = preprocess(query)
    scores = compute_tfidf_scores(query_tokens)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    retrieved_ids = [doc_id for doc_id, _ in ranked]
    
    # Calculate metrics
    retrieved_set = set(retrieved_ids)
    relevant_set = set(relevant_ids)
    
    tp = len(retrieved_set & relevant_set)
    precision = tp / len(retrieved_set) if retrieved_set else 0.0
    recall = tp / len(relevant_set) if relevant_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    # Format retrieved movies for display
    retrieved_movies = []
    for doc_id, score in ranked:
        movie = MOVIES[doc_id]
        retrieved_movies.append([
            doc_id + 1,
            movie.get("title", ""),
            round(score, 4)
        ])
    
    return [
        f"Query tokens: {query_tokens}",
        f"{precision:.4f}",
        f"{recall:.4f}",
        f"{f1:.4f}",
        str(tp),
        str(len(retrieved_set)),
        retrieved_movies
    ]


# ─────────────────────────────────────────
#  GRADIO INTERFACE
# ─────────────────────────────────────────

# Custom CSS for better styling
custom_css = """
.gradio-container { max-width: 1200px !important; margin: auto !important; }
footer { visibility: hidden }
"""

stats = get_index_stats()

with gr.Blocks(title="CineSearch - Movie IR System", css=custom_css) as demo:
    gr.Markdown("""
    # 🎬 CineSearch
    ### Movie Information Retrieval System with TF-IDF Ranking
    """)
    
    with gr.Tabs():
        # ──────────────────────────────────────
        # TAB 1: SEARCH
        # ──────────────────────────────────────
        with gr.TabItem("🔍 Search"):
            gr.Markdown("### Enter your search query")
            
            with gr.Row():
                query_input = gr.Textbox(
                    label="Query",
                    placeholder="e.g., prison, hope, love, crime, war, space",
                    lines=1,
                    scale=3
                )
                top_k_slider = gr.Slider(
                    minimum=1, maximum=30, value=10, step=1,
                    label="Number of results", scale=1
                )
            
            search_btn = gr.Button("Search", variant="primary")
            
            gr.Markdown("---")
            gr.Markdown("### Search Results")
            
            results_output = gr.Dataframe(
                headers=["ID", "Title", "Year", "Genres", "Director", "Cast", "Relevance Score", "Description"],
                label="Results",
                wrap=True,
                interactive=False
            )
            
            def format_results(query, top_k):
                results = search(query, top_k)
                if not results:
                    return []
                return [[
                    r["id"], r["title"], r["year"], r["genres"],
                    r["director"], r["cast"], r["score"], 
                    (r["description"][:150] + "...") if len(r["description"]) > 150 else r["description"]
                ] for r in results]
            
            search_btn.click(
                format_results,
                inputs=[query_input, top_k_slider],
                outputs=results_output
            )
            query_input.submit(
                format_results,
                inputs=[query_input, top_k_slider],
                outputs=results_output
            )
            
            # Examples
            gr.Markdown("---\n### Example Queries")
            gr.Examples(
                examples=["prison redemption", "hope friendship", "crime drama", "space adventure", "love romance", "war history"],
                inputs=query_input,
                label=None
            )
        
        # ──────────────────────────────────────
        # TAB 2: PREPROCESSING PIPELINE
        # ──────────────────────────────────────
        with gr.TabItem("⚙️ Preprocessing Pipeline"):
            gr.Markdown("""
            ### Text Preprocessing Steps
            
            | Step | Description |
            |------|-------------|
            | ① **Original** | Raw input text |
            | ② **Normalization** | Lowercase, remove punctuation and digits |
            | ③ **Tokenization** | Split into individual words |
            | ④ **Stop Word Removal** | Filter common words (the, and, of, etc.) |
            | ⑤ **Stemming** | Reduce words to root form |
            """)
            
            preprocess_input = gr.Textbox(
                label="Enter text to preprocess",
                placeholder="Example: The Shawshank Redemption is about two imprisoned men who find hope.",
                lines=3
            )
            preprocess_btn = gr.Button("Run Pipeline", variant="secondary")
            
            step1_output = gr.Textbox(label="① Original", interactive=False, lines=2)
            step2_output = gr.Textbox(label="② Normalized", interactive=False, lines=2)
            step3_output = gr.Textbox(label="③ Tokenized", interactive=False, lines=2)
            step4_output = gr.Textbox(label="④ Stop Words Removed", interactive=False, lines=2)
            step5_output = gr.Textbox(label="⑤ Stemmed", interactive=False, lines=2)
            
            preprocess_btn.click(
                preprocess_demo,
                inputs=preprocess_input,
                outputs=[step1_output, step2_output, step3_output, step4_output, step5_output]
            )
            
            gr.Examples(
                examples=[
                    "The Shawshank Redemption is about two imprisoned men who find hope.",
                    "A young boy learns he has extraordinary powers and must save the world.",
                    "Two imprisoned men bond over a number of years, finding solace."
                ],
                inputs=preprocess_input,
                label="Try these examples"
            )
        
        # ──────────────────────────────────────
        # TAB 3: INDEX EXPLORER
        # ──────────────────────────────────────
        with gr.TabItem("📊 Index Explorer"):
            gr.Markdown(f"""
            ### 📈 Index Statistics
            
            | Metric | Value |
            |--------|-------|
            | Total Movies | **{stats['total_movies']}** |
            | Unique Terms | **{stats['unique_terms']:,}** |
            | Avg Terms per Movie | **{stats['avg_terms_per_doc']}** |
            """)
            
            gr.Markdown("---")
            gr.Markdown("### 🔍 Look up a term in the inverted index")
            
            term_input = gr.Textbox(
                label="Term",
                placeholder="e.g., hope, prison, love, war, crime, space",
                lines=1
            )
            lookup_btn = gr.Button("Lookup", variant="secondary")
            
            postings_output = gr.Dataframe(
                headers=["Movie ID", "Title", "Year", "Term Frequency"],
                label="Postings List (documents containing this term)",
                interactive=False
            )
            
            lookup_btn.click(lookup_term, inputs=term_input, outputs=postings_output)
            term_input.submit(lookup_term, inputs=term_input, outputs=postings_output)
            
            # Show some sample terms
            sample_terms = list(INDEX.keys())[:20]
            gr.Markdown(f"**Sample terms in index:** {', '.join(sample_terms)}")
        
        # ──────────────────────────────────────
        # TAB 4: EVALUATION
        # ──────────────────────────────────────
        with gr.TabItem("📈 Evaluation"):
            gr.Markdown("""
            ### System Evaluation
            
            Enter a query and the IDs of movies you consider **relevant** for that query.
            The system will retrieve top-K results using TF-IDF scoring and compute:
            
            - **Precision** = Relevant Retrieved / Total Retrieved
            - **Recall** = Relevant Retrieved / Total Relevant  
            - **F1 Score** = 2 × (Precision × Recall) / (Precision + Recall)
            
            > **Note:** Movie IDs are shown in the Search Results tab (1-indexed).
            """)
            
            with gr.Row():
                eval_query = gr.Textbox(label="Query", placeholder="e.g., prison hope", lines=1, scale=2)
                eval_ids = gr.Textbox(label="Relevant Movie IDs (comma-separated)", placeholder="e.g., 1, 5, 8", lines=1, scale=1)
                eval_top_k = gr.Slider(minimum=1, maximum=30, value=10, step=1, label="Top-K", scale=1)
            
            eval_btn = gr.Button("Run Evaluation", variant="primary")
            
            gr.Markdown("### Results")
            
            with gr.Row():
                tokens_output = gr.Textbox(label="Query Tokens", interactive=False, scale=2)
            
            with gr.Row():
                precision_output = gr.Number(label="Precision", interactive=False)
                recall_output = gr.Number(label="Recall", interactive=False)
                f1_output = gr.Number(label="F1 Score", interactive=False)
            
            with gr.Row():
                tp_output = gr.Number(label="True Positives", interactive=False)
                retrieved_count_output = gr.Number(label="Retrieved Count", interactive=False)
                relevant_count_output = gr.Number(label="Relevant Count", interactive=False)
            
            eval_results_output = gr.Dataframe(
                headers=["ID", "Title", "Relevance Score"],
                label="Retrieved Movies",
                interactive=False
            )
            
            eval_btn.click(
                evaluate,
                inputs=[eval_query, eval_ids, eval_top_k],
                outputs=[tokens_output, precision_output, recall_output, f1_output, 
                        tp_output, retrieved_count_output, eval_results_output]
            )


if __name__ == "__main__":
    demo.launch(share=False)