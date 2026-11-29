import argparse
import json
import os
import re
import uuid
import zlib
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import onnxruntime as ort
import snowballstemmer
from docx import Document
from pypdf import PdfReader
from tokenizers import Tokenizer


COLLECTION = "rental_demo_v1"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL_URL = f"https://huggingface.co/intfloat/multilingual-e5-small/resolve/{MODEL_REVISION}/onnx"
QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:16333")
STOP_WORDS = set("а без в во для до за и из или к как какой когда ли на не но о об от по под при с со у что это я если где сколько нужно можно надо какой какая какое какие".split())
TOKEN_PATTERN = re.compile(r"[а-яёa-z]+(?:[-‐‑][а-яёa-z0-9]+)*|[0-9]+", re.IGNORECASE)
STEMMER = snowballstemmer.stemmer("russian")
TERM_GROUPS = [
    ("бронь", "бронирование"),
    ("перенос", "перенести", "сдвинуть", "сдвиг"),
    ("продление", "продлить"),
]
CANONICAL_STEMS = {
    STEMMER.stemWord(word): STEMMER.stemWord(group[0])
    for group in TERM_GROUPS
    for word in group
}


def api(method, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    request = Request(QDRANT_URL + path, data, {"Content-Type": "application/json"}, method=method)
    with urlopen(request, timeout=20) as response:
        return json.load(response).get("result")


def normalize_text(text):
    return " ".join(text.replace("\u00ad", "").split())


class Encoder:
    def __init__(self, model_dir):
        model_dir.mkdir(parents=True, exist_ok=True)
        for local, remote in {
            "model.onnx": "model_qint8_avx512_vnni.onnx",
            "tokenizer.json": "tokenizer.json",
        }.items():
            path = model_dir / local
            if not path.exists():
                temp = path.with_suffix(".part")
                with urlopen(f"{MODEL_URL}/{remote}", timeout=90) as response, temp.open("wb") as output:
                    while block := response.read(1024 * 1024):
                        output.write(block)
                temp.replace(path)
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts, role):
        encoded = self.tokenizer.encode_batch([f"{role}: {text}" for text in texts])
        mask = np.asarray([item.attention_mask for item in encoded], dtype=np.int64)
        inputs = {
            "input_ids": np.asarray([item.ids for item in encoded], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.asarray([item.type_ids for item in encoded], dtype=np.int64),
        }
        model_inputs = {item.name: inputs[item.name] for item in self.session.get_inputs()}
        sequence = self.session.run(["last_hidden_state"], model_inputs)[0]
        vectors = (sequence * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).tolist()


def sections(path):
    if path.suffix.lower() == ".pdf":
        for number, page in enumerate(PdfReader(path).pages, 1):
            text = normalize_text(page.extract_text() or "")
            if not text:
                raise ValueError(f"{path.name}, страница {number}: нужен OCR")
            yield f"стр. {number}", text
        return

    heading = "Введение"
    paragraphs = []
    for paragraph in Document(path).paragraphs:
        text = normalize_text(paragraph.text)
        if not text:
            continue
        if paragraph.style.name.startswith("Heading"):
            if paragraphs:
                yield heading, " ".join(paragraphs)
            heading, paragraphs = text, []
        else:
            paragraphs.append(text)
    if paragraphs:
        yield heading, " ".join(paragraphs)


def read_chunks(docs):
    for path in sorted(docs.iterdir()):
        if path.suffix.lower() not in {".pdf", ".docx"}:
            continue
        for section_number, (location, text) in enumerate(sections(path), 1):
            words = text.split()
            for number, start in enumerate(range(0, len(words), 110), 1):
                chunk = " ".join(words[start:start + 130])
                key = f"{path.name}:{section_number}:{number}"
                yield {
                    "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{COLLECTION}/{key}")),
                    "source": path.name,
                    "location": location,
                    "chunk": number,
                    "text": chunk,
                }
                if start + 130 >= len(words):
                    break


def terms(text):
    words = TOKEN_PATTERN.findall(text.casefold().translate(str.maketrans("ё‐‑", "е--")))
    stems = STEMMER.stemWords([word for word in words if word not in STOP_WORDS])
    return [CANONICAL_STEMS.get(stem, stem) for stem in stems]


def sparse(tokens, length_mean=None):
    counts = Counter(zlib.crc32(token.encode("utf-8")) for token in tokens)
    indices = sorted(counts)
    if length_mean is None:
        values = [1.0] * len(indices)
    else:
        k1, b = 1.2, 0.75
        norm = k1 * (1 - b + b * len(tokens) / length_mean)
        values = [counts[index] * (k1 + 1) / (counts[index] + norm) for index in indices]
    return {"indices": indices, "values": values}


def index(encoder, docs):
    chunks = list(read_chunks(docs))
    if not chunks:
        raise ValueError("В каталоге нет PDF/DOCX с текстом")
    path = f"/collections/{COLLECTION}"
    if not api("GET", f"{path}/exists")["exists"]:
        api("PUT", path, {
            "vectors": {"dense": {"size": 384, "distance": "Cosine"}},
            "sparse_vectors": {"bm25": {"modifier": "idf"}},
            "hnsw_config": {"m": 16, "ef_construct": 100},
        })

    indexed_texts = [
        f"{chunk['location']}. {chunk['text']}"
        if chunk["source"].endswith(".docx") else chunk["text"]
        for chunk in chunks
    ]
    tokens = [terms(text) for text in indexed_texts]
    length_mean = max(1, sum(map(len, tokens)) / len(tokens))
    dense = encoder.encode(indexed_texts, "passage")
    points = [
        {
            "id": chunk["id"],
            "vector": {"dense": vector, "bm25": sparse(words, length_mean)},
            "payload": {key: value for key, value in chunk.items() if key != "id"},
        }
        for chunk, vector, words in zip(chunks, dense, tokens)
    ]
    api("PUT", f"{path}/points?wait=true", {"points": points})
    print(f"В индекс записано {len(points)} фрагментов из {len({chunk['source'] for chunk in chunks})} документов.")


def search(encoder, question):
    path = f"/collections/{COLLECTION}/points/query"
    vector = encoder.encode([question], "query")[0]
    dense_query = {"query": vector, "using": "dense", "limit": 6}
    dense_hits = api("POST", path, {**dense_query, "with_payload": True})["points"]
    lexical = sparse(terms(question))
    if not lexical["indices"]:
        return dense_hits, dense_hits, set()
    sparse_query = {"query": lexical, "using": "bm25", "limit": 6}
    lexical_hits = api("POST", path, sparse_query)["points"]
    fused = api("POST", path, {
        "prefetch": [dense_query, sparse_query],
        "query": {"fusion": "rrf"},
        "limit": 6,
        "with_payload": True,
    })["points"]
    lexical_score = {hit["id"]: hit["score"] for hit in lexical_hits}
    fused.sort(key=lambda hit: (-round(hit["score"], 6), -lexical_score.get(hit["id"], 0), hit["id"]))
    return dense_hits, fused, set(lexical_score)


def answer(dense, fused, lexical_ids):
    if not fused or not dense:
        print("В регламентах нет достаточных данных для ответа.")
        return None
    best = fused[0]
    scores = {point["id"]: point["score"] for point in dense}
    similarity = scores.get(best["id"], 0)
    threshold = 0.80 if best["id"] in lexical_ids else 0.87
    if similarity < threshold:
        print("В регламентах нет достаточных данных для ответа.")
        return None
    payload = best["payload"]
    print(payload["text"])
    print(f"[{payload['source']} · {payload['location']}]")
    return payload["source"], payload["location"]


def reciprocal_rank(results, expected):
    for rank, point in enumerate(results[:3], 1):
        payload = point["payload"]
        if (payload["source"], payload["location"]) == expected:
            return 1 / rank
    return 0.0


def evaluate(encoder):
    cases = [
        ("До какого времени можно продлить аренду?", ("rental.pdf", "стр. 2")),
        ("Какой документ оформить по коду ЗП-17?", ("returns.pdf", "стр. 2")),
        ("На сколько заряжать батарею для длительного хранения?", ("battery.docx", "Хранение аккумуляторов")),
        ("За сколько часов можно сдвинуть бронь?", ("reservations.docx", "Перенос бронирования")),
        ("Что происходит с деньгами при неявке?", ("reservations.docx", "Неявка клиента")),
    ]
    dense_ranks, hybrid_ranks = [], []
    for question, target in cases:
        print(f"\n{question}")
        dense, fused, lexical_ids = search(encoder, question)
        dense_ranks.append(reciprocal_rank(dense, target))
        hybrid_ranks.append(reciprocal_rank(fused, target))
        actual = answer(dense, fused, lexical_ids)
        print(f"Проверка источника: {'OK' if actual == target else 'FAIL'}")
        if actual != target:
            raise AssertionError(f"Ожидалось {target}, получено {actual}")

    unknown = "Сколько стоит годовой абонемент в бассейн?"
    print(f"\n{unknown}")
    assert answer(*search(encoder, unknown)) is None, "Ожидался отказ"
    for label, ranks in [("Dense", dense_ranks), ("Hybrid", hybrid_ranks)]:
        print(f"{label}: Recall@3={sum(rank > 0 for rank in ranks) / len(ranks):.2f}, "
              f"MRR@3={sum(ranks) / len(ranks):.2f}")


def main():
    parser = argparse.ArgumentParser(description="Поиск по регламентам проката")
    parser.add_argument("command", choices=["index", "ask", "eval"])
    parser.add_argument("question", nargs="?")
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    parser.add_argument("--model-dir", type=Path, default=Path(".cache/e5"))
    args = parser.parse_args()
    if args.command == "ask" and not args.question:
        parser.error("для ask нужен вопрос")
    encoder = Encoder(args.model_dir)
    if args.command == "index":
        index(encoder, args.docs)
    elif args.command == "ask":
        answer(*search(encoder, args.question))
    else:
        evaluate(encoder)


if __name__ == "__main__":
    try:
        main()
    except HTTPError as error:
        raise SystemExit(f"Qdrant или загрузка модели: HTTP {error.code} ({error.url})") from error
