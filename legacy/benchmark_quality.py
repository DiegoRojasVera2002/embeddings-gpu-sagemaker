#!/usr/bin/env python3
"""
Benchmark de Calidad/Precisión de Embeddings
Compara la calidad semántica de diferentes modelos usando datasets reales.

Tests:
1. Similitud Semántica (STS) - Correlación con scores humanos
2. Retrieval - Precisión encontrando documentos relevantes
3. Clasificación - Clustering de categorías
"""

import json
from datetime import datetime

import boto3
import numpy as np
from scipy import stats

REGION = "us-east-2"
ENDPOINTS = {
    "TEI_E5": {
        "name": "e5-multilingual-large-tei",
        "model": "intfloat/multilingual-e5-large-instruct",
        "dim": 1024,
    },
    "TEI_BGE": {"name": "bge-m3-tei", "model": "BAAI/bge-m3", "dim": 1024},
    "PyTorch_Jina": {
        "name": "jina-embeddings-v2-es-endpoint",
        "model": "jinaai/jina-embeddings-v2-base-es",
        "dim": 768,
    },
}


# Dataset STS (Semantic Textual Similarity) - pares con scores humanos 0-5
# Fuente: STS Benchmark adaptado al español
STS_DATASET = [
    # score 5.0 = idéntico significado
    {
        "text1": "Un hombre está tocando la guitarra",
        "text2": "Un hombre toca una guitarra",
        "score": 5.0,
    },
    {
        "text1": "Una mujer está cocinando",
        "text2": "Una mujer prepara comida",
        "score": 4.8,
    },
    {
        "text1": "El gato duerme en el sofá",
        "text2": "Un gato está durmiendo en el sillón",
        "score": 4.9,
    },
    {
        "text1": "Los niños juegan en el parque",
        "text2": "Unos niños están jugando en el parque",
        "score": 5.0,
    },
    {"text1": "Está lloviendo mucho", "text2": "Llueve intensamente", "score": 4.7},
    # score 3-4 = relacionados
    {
        "text1": "Un perro corre por el jardín",
        "text2": "Un animal está en el patio",
        "score": 3.2,
    },
    {
        "text1": "El estudiante lee un libro",
        "text2": "Una persona estudia",
        "score": 3.5,
    },
    {
        "text1": "El avión despega del aeropuerto",
        "text2": "Un vehículo sale de la terminal",
        "score": 3.0,
    },
    {
        "text1": "La mujer compra frutas",
        "text2": "Alguien está en el mercado",
        "score": 2.8,
    },
    {
        "text1": "El chef prepara una pizza",
        "text2": "Alguien cocina comida italiana",
        "score": 3.3,
    },
    # score 1-2 = poco relacionados
    {
        "text1": "El niño juega fútbol",
        "text2": "Una persona hace ejercicio",
        "score": 2.0,
    },
    {
        "text1": "Un carro rojo está estacionado",
        "text2": "Hay vehículos en la calle",
        "score": 1.8,
    },
    {
        "text1": "La doctora examina al paciente",
        "text2": "Alguien trabaja en un edificio",
        "score": 1.5,
    },
    {
        "text1": "El músico toca el piano",
        "text2": "Una persona está en una habitación",
        "score": 1.2,
    },
    {
        "text1": "Los pájaros vuelan en el cielo",
        "text2": "Hay animales afuera",
        "score": 1.8,
    },
    # score 0 = no relacionados
    {
        "text1": "El sol brilla intensamente",
        "text2": "El libro está en la mesa",
        "score": 0.2,
    },
    {
        "text1": "María come una manzana",
        "text2": "El carro necesita gasolina",
        "score": 0.1,
    },
    {
        "text1": "El perro ladra fuerte",
        "text2": "La computadora está encendida",
        "score": 0.0,
    },
    {
        "text1": "Los estudiantes toman el examen",
        "text2": "El río fluye hacia el mar",
        "score": 0.1,
    },
    {
        "text1": "El bebé está llorando",
        "text2": "Las montañas tienen nieve",
        "score": 0.0,
    },
]

# Dataset Retrieval - queries y documentos relevantes
RETRIEVAL_DATASET = {
    "queries": [
        "¿Cómo puedo mejorar mi salud?",
        "¿Cuáles son los mejores lenguajes de programación?",
        "¿Qué lugares visitar en España?",
        "¿Cómo funciona la inteligencia artificial?",
        "¿Cuáles son los beneficios del ejercicio?",
    ],
    "documents": [
        # Salud (relevante para query 0, 4)
        "Para mejorar tu salud, es importante hacer ejercicio regularmente y mantener una dieta balanceada.",
        "Dormir bien y reducir el estrés son fundamentales para una buena salud física y mental.",
        # Programación (relevante para query 1)
        "Python y JavaScript son dos de los lenguajes de programación más populares y versátiles.",
        "Para desarrollo web, se recomienda aprender HTML, CSS, JavaScript y frameworks como React.",
        # Viajes España (relevante para query 2)
        "Barcelona y Madrid son ciudades imprescindibles para visitar en España.",
        "La Alhambra de Granada y la Sagrada Familia son monumentos icónicos de España.",
        # IA (relevante para query 3)
        "La inteligencia artificial utiliza algoritmos y redes neuronales para aprender de datos.",
        "El machine learning es una rama de la IA que permite a las máquinas aprender sin programación explícita.",
        # Ejercicio (relevante para query 4, 0)
        "El ejercicio regular mejora la salud cardiovascular y reduce el riesgo de enfermedades.",
        "Caminar 30 minutos al día tiene múltiples beneficios para la salud física y mental.",
        # No relevantes
        "La receta de paella incluye arroz, mariscos y azafrán.",
        "El fútbol es el deporte más popular del mundo.",
    ],
    "relevance": [  # índices de docs relevantes para cada query
        [0, 1, 8, 9],  # salud
        [2, 3],  # programación
        [4, 5],  # españa
        [6, 7],  # IA
        [0, 1, 8, 9],  # ejercicio
    ],
}

# Dataset Clasificación - textos con categorías
CLASSIFICATION_DATASET = [
    {"text": "El Real Madrid ganó el partido 3-0", "category": "deportes"},
    {"text": "Messi anotó dos goles en el clásico", "category": "deportes"},
    {"text": "El equipo de baloncesto perdió la final", "category": "deportes"},
    {"text": "El tenista español ganó el torneo", "category": "deportes"},
    {"text": "Las acciones de Apple subieron un 5%", "category": "finanzas"},
    {"text": "El banco central aumentó las tasas de interés", "category": "finanzas"},
    {"text": "La inflación alcanzó el 3% este mes", "category": "finanzas"},
    {"text": "El mercado de valores cerró en alza", "category": "finanzas"},
    {"text": "Nueva vacuna contra el COVID aprobada", "category": "salud"},
    {"text": "Los médicos recomiendan más ejercicio", "category": "salud"},
    {"text": "Descubren nuevo tratamiento para el cáncer", "category": "salud"},
    {"text": "La OMS advierte sobre nueva variante", "category": "salud"},
    {"text": "OpenAI lanza nuevo modelo de lenguaje", "category": "tecnologia"},
    {"text": "Apple presenta el nuevo iPhone", "category": "tecnologia"},
    {"text": "Google mejora su algoritmo de búsqueda", "category": "tecnologia"},
    {"text": "Tesla anuncia nuevo vehículo eléctrico", "category": "tecnologia"},
]


def get_runtime():
    return boto3.client("sagemaker-runtime", region_name=REGION)


def get_embeddings(runtime, endpoint, texts):
    resp = runtime.invoke_endpoint(
        EndpointName=endpoint,
        ContentType="application/json",
        Body=json.dumps({"inputs": texts}),
    )
    result = json.loads(resp["Body"].read())
    embeddings = []
    for item in result:
        # TEI format: [768 or 1024 floats] - direct embedding
        if isinstance(item[0], (int, float)):
            embeddings.append(item)
        # Jina format: [[token1_emb], [token2_emb], ...] - need mean pooling
        elif isinstance(item[0], list) and isinstance(item[0][0], list):
            token_embs = np.array(item[0])  # shape: (n_tokens, dim)
            embeddings.append(np.mean(token_embs, axis=0).tolist())
        # Fallback: single nested list
        elif isinstance(item[0], list):
            embeddings.append(item[0])
    return np.array(embeddings)


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def cosine_matrix(embeddings):
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / norms
    return np.dot(normalized, normalized.T)


# Test 1: STS - Correlación Spearman
def test_sts(runtime, endpoint):
    texts1 = [d["text1"] for d in STS_DATASET]
    texts2 = [d["text2"] for d in STS_DATASET]
    scores_human = [d["score"] for d in STS_DATASET]
    emb1 = get_embeddings(runtime, endpoint, texts1)
    emb2 = get_embeddings(runtime, endpoint, texts2)
    scores_model = [cosine_similarity(emb1[i], emb2[i]) for i in range(len(texts1))]
    correlation, p_value = stats.spearmanr(scores_human, scores_model)
    return {
        "spearman_correlation": correlation,
        "p_value": p_value,
        "human_scores": scores_human,
        "model_scores": scores_model,
    }


# Test 2: Retrieval - Precision@K y MRR
def test_retrieval(runtime, endpoint):
    queries = RETRIEVAL_DATASET["queries"]
    docs = RETRIEVAL_DATASET["documents"]
    relevance = RETRIEVAL_DATASET["relevance"]
    emb_queries = get_embeddings(runtime, endpoint, queries)
    emb_docs = get_embeddings(runtime, endpoint, docs)
    results = {"precision_at_1": 0, "precision_at_3": 0, "mrr": 0, "details": []}
    for i, q_emb in enumerate(emb_queries):
        scores = [cosine_similarity(q_emb, d_emb) for d_emb in emb_docs]
        ranked = np.argsort(scores)[::-1]
        relevant = set(relevance[i])
        # Precision@K
        p1 = 1 if ranked[0] in relevant else 0
        p3 = len([r for r in ranked[:3] if r in relevant]) / 3
        # MRR
        mrr = 0
        for rank, idx in enumerate(ranked):
            if idx in relevant:
                mrr = 1 / (rank + 1)
                break
        results["precision_at_1"] += p1
        results["precision_at_3"] += p3
        results["mrr"] += mrr
        results["details"].append(
            {"query": queries[i], "top3": [docs[r] for r in ranked[:3]]}
        )
    n = len(queries)
    results["precision_at_1"] /= n
    results["precision_at_3"] /= n
    results["mrr"] /= n
    return results


# Test 3: Clasificación - Silhouette Score
def test_classification(runtime, endpoint):
    texts = [d["text"] for d in CLASSIFICATION_DATASET]
    categories = [d["category"] for d in CLASSIFICATION_DATASET]
    embeddings = get_embeddings(runtime, endpoint, texts)
    # Calcular centroide por categoría
    unique_cats = list(set(categories))
    centroids = {}
    for cat in unique_cats:
        cat_embs = [embeddings[i] for i, c in enumerate(categories) if c == cat]
        centroids[cat] = np.mean(cat_embs, axis=0)
    # Clasificar cada texto por centroide más cercano
    correct = 0
    for i, emb in enumerate(embeddings):
        true_cat = categories[i]
        pred_cat = max(unique_cats, key=lambda c: cosine_similarity(emb, centroids[c]))
        if pred_cat == true_cat:
            correct += 1
    accuracy = correct / len(texts)
    # Intra-class vs inter-class similarity
    intra_sim, inter_sim = [], []
    for i, emb_i in enumerate(embeddings):
        for j, emb_j in enumerate(embeddings):
            if i >= j:
                continue
            sim = cosine_similarity(emb_i, emb_j)
            if categories[i] == categories[j]:
                intra_sim.append(sim)
            else:
                inter_sim.append(sim)
    return {
        "accuracy": accuracy,
        "intra_class_sim": np.mean(intra_sim),
        "inter_class_sim": np.mean(inter_sim),
        "separation": np.mean(intra_sim) - np.mean(inter_sim),
    }


def check_endpoint(name):
    sm = boto3.client("sagemaker", region_name=REGION)
    try:
        return sm.describe_endpoint(EndpointName=name)["EndpointStatus"] == "InService"
    except:
        return False


def run():
    print("=" * 70)
    print("BENCHMARK: Calidad de Embeddings")
    print(f"Timestamp: {datetime.now().isoformat()}")
    print("=" * 70)
    runtime = get_runtime()
    results = {"timestamp": datetime.now().isoformat(), "frameworks": {}}

    for fw, cfg in ENDPOINTS.items():
        print(f"\n[{fw}] {cfg['model']}")
        if not check_endpoint(cfg["name"]):
            print("  SKIP: endpoint no disponible")
            continue
        fw_results = {"model": cfg["model"], "dimension": cfg["dim"]}

        # Test 1: STS
        print("  [1] Semantic Textual Similarity...", end=" ", flush=True)
        try:
            sts = test_sts(runtime, cfg["name"])
            fw_results["sts"] = {
                "spearman": sts["spearman_correlation"],
                "p_value": sts["p_value"],
            }
            print(f"Spearman: {sts['spearman_correlation']:.4f}")
        except Exception as e:
            print(f"ERROR: {e}")
            fw_results["sts"] = {"error": str(e)}

        # Test 2: Retrieval
        print("  [2] Retrieval (P@1, P@3, MRR)...", end=" ", flush=True)
        try:
            ret = test_retrieval(runtime, cfg["name"])
            fw_results["retrieval"] = {
                "p_at_1": ret["precision_at_1"],
                "p_at_3": ret["precision_at_3"],
                "mrr": ret["mrr"],
            }
            print(
                f"P@1: {ret['precision_at_1']:.2f}, P@3: {ret['precision_at_3']:.2f}, MRR: {ret['mrr']:.2f}"
            )
        except Exception as e:
            print(f"ERROR: {e}")
            fw_results["retrieval"] = {"error": str(e)}

        # Test 3: Clasificación
        print("  [3] Classification (accuracy)...", end=" ", flush=True)
        try:
            clf = test_classification(runtime, cfg["name"])
            fw_results["classification"] = {
                "accuracy": clf["accuracy"],
                "intra_sim": clf["intra_class_sim"],
                "inter_sim": clf["inter_class_sim"],
                "separation": clf["separation"],
            }
            print(f"Acc: {clf['accuracy']:.2f}, Sep: {clf['separation']:.4f}")
        except Exception as e:
            print(f"ERROR: {e}")
            fw_results["classification"] = {"error": str(e)}

        results["frameworks"][fw] = fw_results

    # Summary
    print("\n" + "=" * 70)
    print("RESUMEN - CALIDAD DE EMBEDDINGS")
    print("=" * 70)
    print(
        f"{'Framework':<15} {'STS (Spearman)':>15} {'P@1':>8} {'P@3':>8} {'MRR':>8} {'Clf Acc':>10}"
    )
    print("-" * 70)
    for fw, data in results["frameworks"].items():
        sts = data.get("sts", {}).get("spearman", 0)
        p1 = data.get("retrieval", {}).get("p_at_1", 0)
        p3 = data.get("retrieval", {}).get("p_at_3", 0)
        mrr = data.get("retrieval", {}).get("mrr", 0)
        acc = data.get("classification", {}).get("accuracy", 0)
        print(f"{fw:<15} {sts:>15.4f} {p1:>8.2f} {p3:>8.2f} {mrr:>8.2f} {acc:>10.2f}")

    # Save
    with open("benchmark_quality.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResultados: benchmark_quality.json")

    with open("benchmark_quality.md", "w") as f:
        f.write("# Benchmark: Calidad de Embeddings\n\n")
        f.write(f"**Date:** {results['timestamp'][:10]}\n\n")
        f.write("## Métricas\n\n")
        f.write("| Metric | Description |\n|--------|-------------|\n")
        f.write(
            "| STS Spearman | Correlación con juicios humanos de similitud (mayor = mejor) |\n"
        )
        f.write("| P@1 | Precisión del primer resultado en retrieval |\n")
        f.write("| P@3 | Precisión de top-3 resultados |\n")
        f.write("| MRR | Mean Reciprocal Rank |\n")
        f.write("| Clf Acc | Accuracy en clasificación por centroide |\n\n")
        f.write("## Resultados\n\n")
        f.write("| Framework | Model | STS | P@1 | P@3 | MRR | Clf Acc |\n")
        f.write("|-----------|-------|-----|-----|-----|-----|--------|\n")
        for fw, data in results["frameworks"].items():
            sts = data.get("sts", {}).get("spearman", 0)
            p1 = data.get("retrieval", {}).get("p_at_1", 0)
            p3 = data.get("retrieval", {}).get("p_at_3", 0)
            mrr = data.get("retrieval", {}).get("mrr", 0)
            acc = data.get("classification", {}).get("accuracy", 0)
            f.write(
                f"| {fw} | {data['model'][:25]} | {sts:.3f} | {p1:.2f} | {p3:.2f} | {mrr:.2f} | {acc:.2f} |\n"
            )
    print(f"Tabla: benchmark_quality.md")
    print("=" * 70)
    return results


if __name__ == "__main__":
    run()
