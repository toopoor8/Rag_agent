import re
import json
from pathlib import Path
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from langchain_text_splitters import RecursiveCharacterTextSplitter

stop_words = {
    "the","and","for","with","that","this","from","are","was","were","been","into",
    "have","has","had","not","but","can","could","may","might","also","than","then",
    "such","its","their","our","they","we","you","your","these","those","over","under",
    "between","during","using","use","used", "of","in","to","a","is","as","by","be",
    "on","an","it","or","most","more","which"
}

def split_by_markers(text: str):

    sections = {"abstract": "", "introduction": "", "conclusion": ""}
    current = None
    buf = []

    for line in text.splitlines():
        mark = line.strip().upper()
        if mark in {"ABSTRACT", "INTRODUCTION", "CONCLUSION"}:
            if current is not None:
                sections[current] = "\n".join(buf).strip()
            current = mark.lower()
            buf = []
        else:
            if current is not None:
                buf.append(line)

    if current is not None:
        sections[current] = "\n".join(buf).strip()

    return sections

def basic_stats(text: str):
    toks = [t for t in text.lower().split() if t not in stop_words]
    uniq = len(set(toks))
    num = len(toks)
    return {
        "text_length": len(text),
        "num_words": num,
        "num_unique_words": uniq,
        "lexical_diversity": (uniq / num) if num else 0.0,
    }

def chunk_words(text: str, chunk_size: int, overlap: int):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""]
    )
    return text_splitter.split_text(text)

class ArticlesAnalyzer:
    def __init__(self, articles_dir="articles/Alzheimer drug targets"):
        self.articles_dir = Path(articles_dir)
        self.df = None

    def load(self):
        rows = []
        for article in sorted(self.articles_dir.glob("*.txt")):
            text = article.read_text(encoding="utf-8", errors="ignore")
            secs = split_by_markers(text)
            stats = basic_stats(text)

            rows.append({
                "pmcid": article.stem,
                "content": text,
                "abstract": secs["abstract"],
                "introduction": secs["introduction"],
                "conclusion": secs["conclusion"],
                **stats
            })

        self.df = pd.DataFrame(rows)
        return self.df

    def eda(self, out_dir="analysis_results"):
        if self.df is None or self.df.empty:
            print("Нет данных")
            return

        out_dir = Path(out_dir)
        viz = out_dir / "visualizations"
        viz.mkdir(parents=True, exist_ok=True)

        print(f"Статей: {len(self.df)}")
        print(f"С абстрактом: {(self.df['abstract'].str.len() > 0).sum()}")
        print(f"С введением: {(self.df['introduction'].str.len() > 0).sum()}")
        print(f"С заключением: {(self.df['conclusion'].str.len() > 0).sum()}\n")
        print(self.df[["text_length", "num_words", "lexical_diversity"]].describe())

        summary = self.df.copy()
        summary["abstract_words"] = summary["abstract"].map(lambda x: len(str(x).split()))
        summary["intro_words"] = summary["introduction"].map(lambda x: len(str(x).split()))
        summary["concl_words"] = summary["conclusion"].map(lambda x: len(str(x).split()))
        summary[[
            "pmcid","text_length","num_words","lexical_diversity",
            "abstract_words","intro_words","concl_words"
        ]].to_csv(out_dir / "articles_summary.csv", index=False, encoding="utf-8")

        plt.figure()
        self.df["num_words"].hist(bins=25)
        plt.title("Длина текста")
        plt.xlabel("Количество слов")
        plt.ylabel("Количество текстов")
        plt.tight_layout()
        plt.savefig(viz / "len_words_hist.png", dpi=200)
        plt.close()

        all_words = []
        for _, row in self.df.iterrows():
            words = re.findall(r'\b\w+\b', row['content'].lower())
            filtered = [w for w in words if w not in stop_words and len(w) > 2]
            all_words.extend(filtered)
        
        if all_words:
            freq = Counter(all_words)
            top_words = freq.most_common(30)
            pd.DataFrame(freq.most_common(200), columns=["слова", "частота"]).to_csv(out_dir / "word_frequency.csv", index=False, encoding="utf-8")
            
            plt.figure(figsize=(12, 8))
            words, counts = zip(*top_words)
            y_pos = range(len(words))
            
            plt.barh(y_pos, counts, color='lightcoral')
            plt.yticks(y_pos, words)
            plt.xlabel('Частота')
            plt.title('Топ-30 самых частых слов')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig(viz / 'top_words.png', dpi=300, bbox_inches='tight')
            plt.close()

        abs_text = " ".join(self.df["abstract"].dropna().astype(str))

        inro_text = " ".join(self.df["introduction"].dropna().astype(str))

        concl_text = " ".join(self.df["conclusion"].dropna().astype(str))
        
        general_text = abs_text+inro_text+concl_text
        if abs_text.strip():
            wc = WordCloud(width=1000, height=500, background_color="white", max_words=120)
            wc.generate(general_text)
            plt.figure(figsize=(12, 5))
            plt.imshow(wc, interpolation="bilinear")
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(viz / "general_wordcloud.png", dpi=200)
            plt.close()

        print(f"\nEDA результаты находятся в {out_dir}/")

    def export_rag_chunks(self, out_path="prepared_data/rag_chunks.jsonl",
                          chunk_size=500, overlap=50, min_words=50):
        if self.df is None or self.df.empty:
            print(" Нет данных")
            return

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        n_chunks = 0
        skipped = 0
        
        with out_path.open("w", encoding="utf-8") as f:
            for _, row in self.df.iterrows():
                parts = []
                if str(row["abstract"]).strip():
                    parts.append(row["abstract"].strip())
                if str(row["introduction"]).strip():
                    parts.append(row["introduction"].strip())
                if str(row["conclusion"]).strip():
                    parts.append(row["conclusion"].strip())

                if not parts:
                    skipped += 1
                    continue

                doc = "\n\n".join(parts)
                if len(doc.split()) < min_words:
                    skipped += 1
                    continue
                title = row["content"].split("TITLE")[1].splitlines()[1].strip()

                doc = doc.replace(row["pmcid"], "").replace("TITLE", "").replace(title, "")

                for j, ch in enumerate(chunk_words(doc, chunk_size, overlap)):
                    rec = {
                        "id": f"{row['pmcid']}__{j:04d}",
                        "doc_id": row["pmcid"],
                        "chunk_id": j,
                        "text": ch,
                        "title": title
                          }

                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_chunks += 1
        
        print(f"\nГотовые данные сохранены в {out_path}")
        print(f"\nКоличество чанков: {n_chunks}\n")

def main():
    data = ArticlesAnalyzer("articles/Alzheimer drug targets")
    df = data.load()
    if df.empty:
        print("Папка пуста")
        return
    data.eda()
    data.export_rag_chunks()

if __name__ == "__main__":
    main()
