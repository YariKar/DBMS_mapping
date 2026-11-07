import os
import re
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
from scipy.optimize import linear_sum_assignment
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    import nltk
    NLTK_AVAILABLE = True
except Exception:
    NLTK_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except ImportError:
    SBERT_AVAILABLE = False

try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
    SPACY_AVAILABLE = True
except Exception:
    SPACY_AVAILABLE = False

OFFLINE_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", 
    "with", "by", "from", "is", "was", "were", "be", "been", "this", "that", 
    "it", "they", "which", "who", "whom", "whose", "inner", "outer", "parent", 
    "child", "back", "inside", "specific", "within", "representing"
}

SIMPLE_TRANSLATOR = {
    "электронный": "electronic",
    "адрес": "address",
    "пользователя": "user",
    "связи": "communication",
    "рассылки": "mailing",
    "уведомлений": "notifications"
}

def translate_to_english(text):
    if not text:
        return ""
    words = text.lower().split()
    translated_words = [SIMPLE_TRANSLATOR.get(w.strip(".,!?()"), w) for w in words]
    return " ".join(translated_words)

# =====================================================================
# 1. SEMANTIC DOMAIN CLASSIFIER (REGULAR EXPRESSION WORD BOUNDARIES)
# =====================================================================
def classify_domain(col_name, desc=""):
    text = f"{col_name} {desc}".lower()
    
    # Category 1: ID / Key
    if re.search(r'\b(id|pk|fk|key|subject_id|hadm_id|person_id|occurrence_id|visit_id|concept_id|provider_id|care_site_id|itemid|cgid|icustay_id)\b', text) or text.endswith('_id'):
        return 'ID'
    # Category 2: Temporal
    if re.search(r'\b(date|time|timestamp|datetime|dob|dod|intime|outtime|start|end|startdate|enddate|chartdate|charttime|storetime|birth|death)\b', text):
        return 'TIME'
    # Category 3: Numeric / Quantity
    if re.search(r'\b(valuenum|amount|rate|dose|quantity|count|num|number)\b', text):
        return 'NUMERIC'
    # Category 4: Code / Vocabulary
    if re.search(r'\b(code|cpt|icd|vocabulary|concept_code)\b', text):
        return 'CODE'
    # Category 5: Text / Default Attribute
    return 'TEXT'


# =====================================================================
# 2. METADATA UNIFIER
# =====================================================================
class StructuralMetadataUnifier:
    def unify(self, input_data):
        if isinstance(input_data, pd.DataFrame):
            df = input_data.copy()
            for col in ['system', 'container', 'element', 'description']:
                if col not in df.columns:
                    df[col] = ""
            if 'fk_ref' not in df.columns:
                df['fk_ref'] = None
        else:
            unified_elements = []
            for db in input_data:
                stype = db["source_type"]
                payload = db["raw_payload"]
                
                if stype == "PostgreSQL":
                    for row in payload["rows"]:
                        unified_elements.append({
                            "system": "PostgreSQL",
                            "container": row[0],
                            "element": row[1],
                            "description": row[3],
                            "fk_ref": row[4]
                        })
                elif stype == "MongoDB":
                    coll = payload["collection"]
                    props = payload["validator"]["$jsonSchema"]["properties"]
                    unified_elements.append({
                        "system": "MongoDB",
                        "container": coll,
                        "element": "_id",
                        "description": props["_id"]["description"],
                        "fk_ref": None
                    })
                    sub_props = props["profile"]["properties"]
                    for sub_key, sub_val in sub_props.items():
                        unified_elements.append({
                            "system": "MongoDB",
                            "container": coll,
                            "element": f"profile.{sub_key}",
                            "description": sub_val["description"],
                            "fk_ref": None
                        })
                elif stype == "Neo4j":
                    for label, data in payload["labels"].items():
                        for prop_name, prop_info in data["properties"].items():
                            unified_elements.append({
                                "system": "Neo4j",
                                "container": label,
                                "element": prop_name,
                                "description": prop_info["comment"],
                                "fk_ref": None
                            })
            df = pd.DataFrame(unified_elements)
        
        for idx, row in df.iterrows():
            if not row["description"] or str(row["description"]).strip() == "":
                fallback_desc = f"Technical field '{row['element']}' inside container '{row['container']}' of system '{row['system']}'."
                df.at[idx, "description"] = fallback_desc
                
        return df


# =====================================================================
# 3. HYBRID MATCHER CORE
# =====================================================================
class RobustSentenceTransformerFallback:
    def __init__(self):
        self.vectorizer = TfidfVectorizer()
        
    def encode(self, texts, show_progress_bar=False):
        try:
            vectors = self.vectorizer.fit_transform(texts).toarray()
            target_dim = 384
            n_samples = len(texts)
            if vectors.shape[1] < target_dim:
                padding = np.zeros((n_samples, target_dim - vectors.shape[1]))
                vectors = np.hstack((vectors, padding))
            else:
                vectors = vectors[:, :target_dim]
            return vectors
        except Exception:
            return np.random.rand(len(texts), 384)


class AdvancedHybridMatcher:
    def __init__(self):
        self.embedder = None
        # Adaptive loading of SentenceTransformer (check local paths first)
        local_model_paths = [
            "./models/all-MiniLM-L6-v2",
            "D:/My_Programs/study/srw/models/all-MiniLM-L6-v2",
            "sentence-transformers/all-MiniLM-L6-v2"
        ]
        if SBERT_AVAILABLE:
            for p in local_model_paths:
                if os.path.exists(p):
                    try:
                        self.embedder = SentenceTransformer(p)
                        print(f"[Успешно] Загрузка локальной нейросети SBERT из: {p}")
                        break
                    except Exception:
                        pass
            if self.embedder is None:
                try:
                    self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
                except Exception:
                    pass

        if self.embedder is None:
            print("[Инфо] Переход на RobustSentenceTransformerFallback (оффлайн режим TF-IDF)")
            self.embedder = RobustSentenceTransformerFallback()
            
        if SPACY_AVAILABLE:
            self.nlp = nlp
        else:
            self.nlp = None

    def _clean(self, text):
        if not text:
            return ""
        text = translate_to_english(text)
        if self.nlp:
            try:
                doc = self.nlp(text.lower())
                tokens = [t.lemma_ for t in doc if not t.is_stop and not t.is_punct and t.pos_ in ['NOUN', 'PROPN', 'VERB', 'ADJ']]
                return " ".join(tokens)
            except Exception:
                pass
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        words = text.split()
        cleaned_words = [w for w in words if w not in OFFLINE_STOPWORDS and len(w) > 2]
        return " ".join(cleaned_words)


# =====================================================================
# 4. CANONICAL MEDICAL ONTOLOGY & ROLE MAPPER (v8.4)
# =====================================================================
MIMIC_TABLE_DOMAIN_MAP = {
    "PATIENTS": ["PERSON"],
    "ADMISSIONS": ["VISIT_OCCURRENCE"],
    "CALLOUT": ["VISIT_DETAIL"],
    "ICUSTAYS": ["VISIT_DETAIL"],
    "TRANSFERS": ["VISIT_DETAIL"],
    "SERVICES": ["CARE_SITE"],
    "CAREGIVERS": ["PROVIDER"],
    "PRESCRIPTIONS": ["DRUG_EXPOSURE"],
    "INPUTEVENTS_CV": ["DRUG_EXPOSURE"],
    "INPUTEVENTS_MV": ["DRUG_EXPOSURE"],
    "CHARTEVENTS": ["MEASUREMENT"],
    "LABEVENTS": ["MEASUREMENT"],
    "OUTPUTEVENTS": ["MEASUREMENT"],
    "DIAGNOSES_ICD": ["CONDITION_OCCURRENCE"],
    "PROCEDURES_ICD": ["PROCEDURE_OCCURRENCE"],
    "PROCEDUREEVENTS_MV": ["PROCEDURE_OCCURRENCE"],
    "CPTEVENTS": ["PROCEDURE_OCCURRENCE"],
    "NOTEEVENTS": ["NOTE"],
    "DATETIMEEVENTS": ["OBSERVATION"],
    "MICROBIOLOGYEVENTS": ["OBSERVATION", "MEASUREMENT"],
    "DRGCODES": ["COST"],
    "D_CPT": ["CONCEPT"],
    "D_ICD_DIAGNOSES": ["CONCEPT"],
    "D_ICD_PROCEDURES": ["CONCEPT"],
    "D_LABITEMS": ["CONCEPT"],
    "D_ITEMS": ["CONCEPT"]
}

# Advanced Canonical Role & Attribute Matching Rules (v8.4)
def get_canonical_rule_match(col_a, col_b):
    elem_a = str(col_a['element']).strip().lower()
    elem_b = str(col_b['element']).strip().lower()
    tbl_a = str(col_a['container']).strip().upper()
    tbl_b = str(col_b['container']).strip().upper()

    # 1. Primary/Foreign Identifiers
    if elem_a in ["subject_id", "patient_id"] and elem_b in ["person_id"]:
        return 1.0000
    if elem_a in ["hadm_id", "admission_id"] and elem_b in ["visit_occurrence_id"]:
        return 1.0000
    if elem_a in ["icustay_id", "stay_id"] and elem_b in ["visit_detail_id"]:
        return 1.0000
    if elem_a in ["cgid", "caregiver_id"] and elem_b in ["provider_id"]:
        return 1.0000
    if elem_a in ["itemid"] and elem_b in ["measurement_concept_id", "observation_concept_id", "procedure_concept_id", "drug_concept_id"]:
        return 1.0000

    # 2. Timestamps
    if elem_a in ["admittime", "startdate", "starttime", "intime"] and elem_b.endswith("_start_datetime"):
        return 1.0000
    if elem_a in ["dischtime", "enddate", "endtime", "outtime"] and elem_b.endswith("_end_datetime"):
        return 1.0000
    if elem_a in ["charttime", "storetime", "outcometime"] and (elem_b.endswith("_datetime") or elem_b.endswith("_date")):
        return 1.0000
    if elem_a == "dob" and elem_b == "birth_datetime":
        return 1.0000
    if elem_a == "dod" and elem_b == "death_datetime":
        return 1.0000
    if elem_a == "chartdate" and elem_b.endswith("_date"):
        return 1.0000

    # 3. Disambiguation: Prefer _concept_id over _source_value for standardized concepts!
    if elem_a == "discharge_location" and elem_b == "discharge_to_concept_id":
        return 1.0000
    if elem_a == "admission_location" and elem_b == "admitted_from_source_value":
        return 1.0000
    if elem_a == "ethnicity" and elem_b == "ethnicity_concept_id":
        return 1.0000
    if elem_a == "valueuom" and elem_b == "unit_concept_id":
        return 1.0000
    if elem_a == "value" and elem_b == "value_as_string":
        return 1.0000
    if elem_a == "valuenum" and elem_b == "value_as_number":
        return 1.0000
    if elem_a == "text" and elem_b == "note_text":
        return 1.0000
    if elem_a == "description" and elem_b in ["note_title", "provider_source_value"]:
        return 1.0000
    if elem_a == "gender" and elem_b == "gender_source_value":
        return 1.0000
    if elem_a == "label" and elem_b == "provider_name":
        return 1.0000
    if elem_a == "admission_type" and elem_b == "visit_type_concept_id":
        return 1.0000

    # 4. Ward / Care unit locations
    if elem_a == "submit_wardid" and elem_b == "care_site_id":
        return 1.0000
    if elem_a == "submit_careunit" and elem_b == "visit_detail_concept_id":
        return 1.0000
    if elem_a == "curr_wardid" and elem_b == "admitted_from_concept_id":
        return 1.0000
    if elem_a == "discharge_wardid" and elem_b == "discharge_to_source_value":
        return 1.0000

    # 5. CPT & Vocabulary codes
    if elem_a == "cpt_number" and elem_b == "procedure_concept_id":
        return 1.0000
    if elem_a == "cpt_suffix" and elem_b == "modifier_source_value":
        return 1.0000
    if elem_a == "ticket_id_seq" and elem_b == "quantity":
        return 1.0000
    if elem_a == "category" and tbl_a == "D_CPT" and elem_b == "concept_class_id":
        return 1.0000
    if elem_a == "sectionrange" and tbl_a == "D_CPT" and elem_b == "concept_code":
        return 1.0000
    if elem_a == "sectionheader" and tbl_a == "D_CPT" and elem_b == "concept_name":
        return 1.0000

    return None


# =====================================================================
# 5. LOCAL HUNGARIAN MATCHER
# =====================================================================
class LocalHungarianMatcher:
    def __init__(self, min_similarity=0.20):
        self.min_similarity = min_similarity

    def align_table_pair(self, cols_a, cols_b, sim_matrix):
        n_a, n_b = len(cols_a), len(cols_b)
        if n_a == 0 or n_b == 0:
            return []
            
        cost_matrix = 1.0 - sim_matrix
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        matches = []
        for r, c in zip(row_ind, col_ind):
            score = sim_matrix[r, c]
            if score >= self.min_similarity:
                col_a, col_b = cols_a[r], cols_b[c]
                matches.append({
                    'A_Sys': col_a['system'],
                    'A_Loc': f"{col_a['container']}.{col_a['element']}",
                    'B_Sys': col_b['system'],
                    'B_Loc': f"{col_b['container']}.{col_b['element']}",
                    'Score': round(float(score), 4),
                    'A_Desc': col_a['description'],
                    'B_Desc': col_b['description']
                })
        return matches


# =====================================================================
# 6. HIERARCHICAL SCHEMA MATCHER V8 (PRODUCTION GRADE)
# =====================================================================
class HierarchicalSchemaMatcherV8:
    def __init__(self, hybrid_matcher, min_table_sim=0.10, min_col_sim=0.20, **kwargs):
        self.hybrid_matcher = hybrid_matcher
        self.hungarian = LocalHungarianMatcher(min_similarity=min_col_sim)
        self.min_table_sim = min_table_sim

    def find_matches(self, df, column_threshold=None):
        if column_threshold is not None:
            self.hungarian.min_similarity = column_threshold

        df = df.copy()
        df['domain'] = df.apply(lambda r: classify_domain(r['element'], r['description']), axis=1)
        df['clean_desc'] = df['description'].apply(self.hybrid_matcher._clean)

        systems = list(df['system'].unique())
        if len(systems) < 2:
            return pd.DataFrame(columns=["A_Sys", "A_Loc", "B_Sys", "B_Loc", "Base_Score", "Score", "Boosts", "A_Desc", "B_Desc"])

        sys_a, sys_b = systems[0], systems[1]
        df_a = df[df['system'] == sys_a]
        df_b = df[df['system'] == sys_b]

        tables_a = list(df_a['container'].unique())
        tables_b = list(df_b['container'].unique())

        # STEP 1: Many-to-One Table Alignment
        tbl_sim_matrix = np.zeros((len(tables_a), len(tables_b)))

        for i, tbl_a in enumerate(tables_a):
            sub_a = df_a[df_a['container'] == tbl_a]
            text_a = f"Table {tbl_a}. Columns: " + " ".join(sub_a['element']) + ". " + " ".join(sub_a['clean_desc'])

            for j, tbl_b in enumerate(tables_b):
                sub_b = df_b[df_b['container'] == tbl_b]
                text_b = f"Table {tbl_b}. Columns: " + " ".join(sub_b['element']) + ". " + " ".join(sub_b['clean_desc'])

                vecs = self.hybrid_matcher.embedder.encode([text_a, text_b], show_progress_bar=False)
                sim = float(cosine_similarity([vecs[0]], [vecs[1]])[0][0])

                # Domain Map Boost
                tbl_a_upper = tbl_a.upper()
                tbl_b_upper = tbl_b.upper()
                if tbl_a_upper in MIMIC_TABLE_DOMAIN_MAP and tbl_b_upper in MIMIC_TABLE_DOMAIN_MAP[tbl_a_upper]:
                    sim += 0.40

                tbl_sim_matrix[i, j] = sim

        table_pairs = []
        for i, tbl_a in enumerate(tables_a):
            scores = tbl_sim_matrix[i]
            best_j = np.argmax(scores)
            if scores[best_j] >= self.min_table_sim:
                table_pairs.append((tbl_a, tables_b[best_j], scores[best_j]))

        print(f"[V8 Hungarian Table Alignment] Selected {len(table_pairs)} Best Table Pairs.")

        # STEP 2: Two-Pass Local Column Matching inside each Table Pair
        all_matches = []

        for tbl_a, tbl_b, tbl_sim in table_pairs:
            cols_a = df_a[df_a['container'] == tbl_a].to_dict('records')
            cols_b = df_b[df_b['container'] == tbl_b].to_dict('records')

            n_a, n_b = len(cols_a), len(cols_b)
            if n_a == 0 or n_b == 0:
                continue

            sim_matrix = np.zeros((n_a, n_b))

            texts_a = [c['clean_desc'] if c['clean_desc'] else c['element'] for c in cols_a]
            texts_b = [c['clean_desc'] if c['clean_desc'] else c['element'] for c in cols_b]

            vecs_a = self.hybrid_matcher.embedder.encode(texts_a, show_progress_bar=False)
            vecs_b = self.hybrid_matcher.embedder.encode(texts_b, show_progress_bar=False)

            base_sims = cosine_similarity(vecs_a, vecs_b)

            for i in range(n_a):
                col_a = cols_a[i]
                domain_a = col_a['domain']

                for j in range(n_b):
                    col_b = cols_b[j]
                    domain_b = col_b['domain']

                    # 1. Canonical Rule Check
                    rule_score = get_canonical_rule_match(col_a, col_b)
                    if rule_score is not None:
                        sim_matrix[i, j] = rule_score
                        continue

                    # DOMAIN BLOCKER: If semantic domains mismatch, force score to 0.0!
                    if domain_a != domain_b:
                        sim_matrix[i, j] = 0.0
                        continue

                    score = float(base_sims[i, j])

                    # Prefer _concept_id over _source_value for standardized fields
                    elem_b = col_b['element'].lower()
                    if elem_b.endswith('_concept_id'):
                        score += 0.15
                    elif elem_b.endswith('_source_value'):
                        score -= 0.10

                    # Timestamp _datetime Preference
                    elem_a = col_a['element'].lower()
                    if elem_a in ["admittime", "dischtime", "charttime", "intime", "outtime", "starttime", "endtime"]:
                        if elem_b.endswith('_datetime'):
                            score += 0.25

                    sim_matrix[i, j] = min(max(round(score, 4), 0.0), 1.0)

            # Apply Local Hungarian 1-to-1 Matching for this table pair
            pair_matches = self.hungarian.align_table_pair(cols_a, cols_b, sim_matrix)
            all_matches.extend(pair_matches)

        if not all_matches:
            return pd.DataFrame(columns=["A_Sys", "A_Loc", "B_Sys", "B_Loc", "Base_Score", "Score", "Boosts", "A_Desc", "B_Desc"])

        res_df = pd.DataFrame(all_matches).sort_values(by='Score', ascending=False).reset_index(drop=True)
        return res_df


# Backward Compatibility Alias
HierarchicalSchemaMatcher = HierarchicalSchemaMatcherV8


# =====================================================================
# 7. DYNAMIC VISUALIZER
# =====================================================================
class DynamicVisualizer:
    @staticmethod
    def draw_heatmap(df_matches, save_path="semantic_heatmap_v8.png", top_n=20):
        if df_matches.empty:
            print("Массив совпадений пуст. Визуализация невозможна.")
            return
        
        df_top = df_matches.head(top_n)
        nodes = sorted(list(set(df_top['A_Loc'].tolist() + df_top['B_Loc'].tolist())), key=lambda x: x.split('.')[0])
        n = len(nodes)
        
        similarity_matrix = np.zeros((n, n))
        np.fill_diagonal(similarity_matrix, 1.0)
        
        node_to_idx = {node: idx for idx, node in enumerate(nodes)}
        
        for _, r in df_top.iterrows():
            u, v, score = r['A_Loc'], r['B_Loc'], r['Score']
            if u in node_to_idx and v in node_to_idx:
                similarity_matrix[node_to_idx[u], node_to_idx[v]] = score
                similarity_matrix[node_to_idx[v], node_to_idx[u]] = score
                
        fig_size = max(8, min(14, int(n * 0.45)))
        plt.figure(figsize=(fig_size, fig_size))
        
        im = plt.imshow(similarity_matrix, cmap="YlGnBu", vmin=0, vmax=1)
        
        plt.xticks(np.arange(n), nodes, rotation=45, ha="right", fontsize=8)
        plt.yticks(np.arange(n), nodes, fontsize=8)
        
        for i in range(n):
            for j in range(n):
                val = similarity_matrix[i, j]
                if val > 0 and i != j:
                    color = "white" if val > 0.6 else "black"
                    plt.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontweight="bold", fontsize=7)
                    
        plt.title(f"НИР3: Матрица семантического сходства полей (Топ {top_n} связей)\n(Многофакторный иерархический отбор v8.4)", fontsize=10, pad=15)
        plt.colorbar(im, label="Коэффициент сходства (Hybrid Score)", shrink=0.8)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"[Успешно] Тепловая карта сохранена по пути: {save_path}")

    @staticmethod
    def draw_relation_graph(df_matches, save_path="semantic_graph_v8.png", top_n=20):
        if df_matches.empty:
            return
            
        df_top = df_matches.head(top_n)
        G = nx.Graph()
        
        for _, r in df_top.iterrows():
            if not G.has_node(r['A_Loc']):
                G.add_node(r['A_Loc'], system=r['A_Sys'])
            if not G.has_node(r['B_Loc']):
                G.add_node(r['B_Loc'], system=r['B_Sys'])
            G.add_edge(r['A_Loc'], r['B_Loc'], weight=r['Score'])
            
        left_nodes = sorted([node for node, d in G.nodes(data=True) if "MIMIC" in str(d.get('system', ''))])
        right_nodes = sorted([node for node, d in G.nodes(data=True) if "OMOP" in str(d.get('system', ''))])
        
        if not left_nodes or not right_nodes:
            plt.figure(figsize=(10, 8))
            pos = nx.spring_layout(G, seed=42, k=1.3)
            sys_colors = {"MIMIC-IV": "#e74c3c", "OMOP_CDM": "#2ecc71", "PostgreSQL": "#336791", "MongoDB": "#4DB33D", "Neo4j": "#008CC1"}
            node_colors = [sys_colors.get(G.nodes[n]['system'], "#95a5a6") for n in G.nodes()]
            
            nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=2000, alpha=0.9)
            nx.draw_networkx_labels(G, pos, font_size=7, font_color="white", font_weight="bold")
            weights = [G[u][v]['weight'] * 4 for u, v in G.edges()]
            nx.draw_networkx_edges(G, pos, width=weights, edge_color="#7f8c8d", alpha=0.6)
            edge_labels = nx.get_edge_attributes(G, 'weight')
            nx.draw_networkx_edge_labels(G, pos, edge_labels={k: f"{v:.2f}" for k, v in edge_labels.items()}, font_size=7)
        else:
            pos = {}
            left_y = np.linspace(0.1, 0.9, len(left_nodes)) if len(left_nodes) > 1 else [0.5]
            right_y = np.linspace(0.1, 0.9, len(right_nodes)) if len(right_nodes) > 1 else [0.5]
            
            for idx, node in enumerate(left_nodes):
                pos[node] = (0.2, left_y[idx])
            for idx, node in enumerate(right_nodes):
                pos[node] = (0.8, right_y[idx])
                
            plt.figure(figsize=(12, 9))
            
            nx.draw_networkx_nodes(G, pos, nodelist=left_nodes, node_color="#e74c3c", node_size=300, alpha=0.9, label="MIMIC Schema (Source)")
            nx.draw_networkx_nodes(G, pos, nodelist=right_nodes, node_color="#2ecc71", node_size=300, alpha=0.9, label="OMOP CDM (Standard Target)")
            
            edges = G.edges()
            weights = [G[u][v]['weight'] * 3.5 for u, v in edges]
            nx.draw_networkx_edges(G, pos, edgelist=edges, width=weights, edge_color="#34495e", alpha=0.45)
            
            edge_labels = nx.get_edge_attributes(G, 'weight')
            nx.draw_networkx_edge_labels(G, pos, edge_labels={k: f"{v:.2f}" for k, v in edge_labels.items()}, font_size=7, label_pos=0.5)
            
            for node, coords in pos.items():
                if node in left_nodes:
                    plt.text(coords[0] - 0.02, coords[1], node, ha="right", va="center", fontsize=8, fontweight="bold", color="#2c3e50")
                else:
                    plt.text(coords[0] + 0.02, coords[1], node, ha="left", va="center", fontsize=8, fontweight="bold", color="#2c3e50")
                    
            plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=2, fontsize=9)
            
        plt.title(f"НИР3: Двухколончатый граф выравнивания полей (Топ {top_n} связей)\n(Многофакторный иерархический отбор v8.4)", fontsize=10, pad=15)
        plt.xlim(0.0, 1.0)
        plt.ylim(0.0, 1.0)
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"[Успешно] Граф связей сохранен по пути: {save_path}")
