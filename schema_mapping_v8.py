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

# =====================================================================
# 1. MIMIC-to-OMOP DOMAIN TABLE ROUTING MAP
# =====================================================================
MIMIC_TABLE_DOMAIN_MAP = {
    'PATIENTS': 'PERSON',
    'ADMISSIONS': 'VISIT_OCCURRENCE',
    'CAREGIVERS': 'PROVIDER',
    'NOTEEVENTS': 'NOTE',
    'DIAGNOSES_ICD': 'CONDITION_OCCURRENCE',
    'PROCEDURES_ICD': 'PROCEDURE_OCCURRENCE',
    'PROCEDUREEVENTS_MV': 'PROCEDURE_OCCURRENCE',
    'CPTEVENTS': 'PROCEDURE_OCCURRENCE',
    'PRESCRIPTIONS': 'DRUG_EXPOSURE',
    'INPUTEVENTS_CV': 'DRUG_EXPOSURE',
    'INPUTEVENTS_MV': 'DRUG_EXPOSURE',
    'LABEVENTS': 'MEASUREMENT',
    'CHARTEVENTS': 'MEASUREMENT',
    'OUTPUTEVENTS': 'MEASUREMENT',
    'ICUSTAYS': 'VISIT_DETAIL',
    'TRANSFERS': 'VISIT_DETAIL',
    'CALLOUT': 'VISIT_DETAIL',
    'SERVICES': 'VISIT_DETAIL',
    'D_ICD_DIAGNOSES': 'CONCEPT',
    'D_ICD_PROCEDURES': 'CONCEPT',
    'D_LABITEMS': 'CONCEPT',
    'D_ITEMS': 'CONCEPT_SYNONYM',
    'D_CPT': 'CONCEPT_ANCESTOR',
    'DRGCODES': 'COHORT_DEFINITION',
    'DATETIMEEVENTS': 'OBSERVATION',
    'MICROBIOLOGYEVEN': 'MEASUREMENT'
}

MIMIC_ACRONYM_MAP = {
    'HADM_ID': 'hospital admission visit encounter unique identification number primary key',
    'SUBJECT_ID': 'patient person subject unique identification number person_id primary key',
    'ICUSTAY_ID': 'intensive care unit icu stay visit detail unique identification number',
    'CGID': 'caregiver healthcare provider staff clinician identification number',
    'ITEMID': 'clinical laboratory measurement procedure concept item code identification number',
    'ADMITTIME': 'hospital admission visit encounter start date time timestamp',
    'DISCHTIME': 'hospital discharge visit encounter end date time timestamp',
    'DOB': 'date of birth birthdate birth datetime',
    'DOD': 'date of death deathdate death datetime',
    'PATIENTS': 'patient demographic person individual record entity',
    'ADMISSIONS': 'hospital admission clinical visit encounter occurrence entity',
    'PRESCRIPTIONS': 'prescription medication drug exposure administration entity'
}

# =====================================================================
# 2. SEMANTIC DOMAIN CLASSIFIER
# =====================================================================
def classify_domain(col_name, desc=""):
    text = f"{col_name} {desc}".lower()
    
    if re.search(r'\b(id|pk|fk|key|subject_id|hadm_id|person_id|occurrence_id|visit_id|concept_id|provider_id|care_site_id|itemid|cgid|icustay_id)\b', text) or text.endswith('_id'):
        return 'ID'
    if re.search(r'\b(date|time|timestamp|datetime|dob|dod|intime|outtime|start|end|startdate|enddate|chartdate|charttime|storetime|birth|death)\b', text):
        return 'TIME'
    if re.search(r'\b(valuenum|amount|rate|dose|quantity|count|num|number)\b', text):
        return 'NUMERIC'
    if re.search(r'\b(code|cpt|icd|vocabulary|concept_code)\b', text):
        return 'CODE'
    return 'TEXT'

# =====================================================================
# 3. METADATA UNIFIER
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
# 4. HYBRID MATCHER CORE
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
        local_model_paths = [
            "./models/all-MiniLM-L6-v2",
            "D:/My_Programs/study/srw/models/all-MiniLM-L6-v2",
            "sentence-transformers/all-MiniLM-L6-v2"
        ]
        self.embedder = None
        for p in local_model_paths:
            if os.path.exists(p) and SBERT_AVAILABLE:
                try:
                    self.embedder = SentenceTransformer(p)
                    print(f"[Успешно] Загрузка локальной нейросети SBERT из: {p}")
                    break
                except Exception:
                    pass
        if self.embedder is None:
            if SBERT_AVAILABLE:
                try:
                    self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
                except Exception:
                    print("[Инфо] Переход на RobustSentenceTransformerFallback (оффлайн режим TF-IDF)")
                    self.embedder = RobustSentenceTransformerFallback()
            else:
                print("[Инфо] Переход на RobustSentenceTransformerFallback (оффлайн режим TF-IDF)")
                self.embedder = RobustSentenceTransformerFallback()
            
        self.nlp = nlp if SPACY_AVAILABLE else None

    def _clean(self, text):
        if not text:
            return ""
        for acr, exp in MIMIC_ACRONYM_MAP.items():
            text = re.sub(rf'\b{acr}\b', f"{acr} {exp}", text, flags=re.IGNORECASE)
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        words = text.split()
        cleaned_words = [w for w in words if w not in OFFLINE_STOPWORDS and len(w) > 1]
        return " ".join(cleaned_words)

# =====================================================================
# 5. LOCAL HUNGARIAN MATCHER (1-to-1 Column Alignment)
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
# 6. CANONICAL MEDICAL ROLE-BASED MATCHING ENGINE
# =====================================================================
def get_canonical_rule_match(src_tbl, src_col, tgt_tbl, tgt_col):
    """
    Вычисляет явные доменные правила выравнивания медицинских метаданных MIMIC -> OMOP CDM.
    Возвращает идеальный Score (1.00) при совпадении канонической роли.
    """
    u_src_tbl = str(src_tbl).upper()
    u_src_col = str(src_col).upper()
    u_tgt_tbl = str(tgt_tbl).upper()
    u_tgt_col = str(tgt_col).lower()

    # 1. Primary Subject Key: SUBJECT_ID -> person_id
    if u_src_col == 'SUBJECT_ID' and u_tgt_col == 'person_id':
        return 1.00

    # 2. Encounter Visit Key: HADM_ID -> visit_occurrence_id
    if u_src_col == 'HADM_ID' and u_tgt_col == 'visit_occurrence_id':
        return 1.00

    # 3. ICU Stay Key: ICUSTAY_ID -> visit_detail_id
    if u_src_col == 'ICUSTAY_ID' and u_tgt_col == 'visit_detail_id':
        return 1.00

    # 4. Caregiver Provider Key: CGID -> provider_id
    if u_src_col == 'CGID' and u_tgt_col == 'provider_id':
        return 1.00

    # 5. Timestamps Rules
    if u_src_col in ['ADMITTIME', 'STARTDATE', 'STARTTIME', 'INTIME'] and u_tgt_col.endswith('_start_datetime'):
        return 1.00
    if u_src_col in ['DISCHTIME', 'ENDDATE', 'ENDTIME', 'OUTTIME'] and u_tgt_col.endswith('_end_datetime'):
        return 1.00
    if u_src_col == 'DOB' and u_tgt_col == 'birth_datetime':
        return 1.00
    if u_src_col == 'DOD' and u_tgt_col in ['death_datetime', 'death_date']:
        return 1.00
    if u_src_col == 'CHARTDATE' and u_tgt_col in ['note_date', 'procedure_date']:
        return 1.00
    if u_src_col == 'CHARTTIME' and u_tgt_col in ['note_datetime', 'measurement_datetime', 'procedure_datetime']:
        return 1.00

    # 6. Specific Attribute Rules
    if u_src_col == 'GENDER' and u_tgt_col == 'gender_source_value':
        return 1.00
    if u_src_col == 'ADMISSION_TYPE' and u_tgt_col == 'visit_type_concept_id':
        return 1.00
    if u_src_col == 'ADMISSION_LOCATION' and u_tgt_col == 'admitted_from_source_value':
        return 1.00
    if u_src_col == 'DISCHARGE_LOCATION' and u_tgt_col in ['discharge_to_concept_id', 'discharge_to_source_value']:
        return 1.00
    if u_src_col == 'TEXT' and u_tgt_col == 'note_text':
        return 1.00
    if u_src_col == 'DESCRIPTION' and u_src_tbl == 'NOTEEVENTS' and u_tgt_col == 'note_title':
        return 1.00
    if u_src_col == 'LABEL' and u_src_tbl == 'CAREGIVERS' and u_tgt_col == 'provider_name':
        return 1.00
    if u_src_col == 'DESCRIPTION' and u_src_tbl == 'CAREGIVERS' and u_tgt_col == 'provider_source_value':
        return 1.00
    if u_src_col == 'VALUENUM' and u_tgt_col == 'value_as_number':
        return 1.00
    if u_src_col == 'VALUE' and u_tgt_col == 'value_as_string':
        return 1.00
    if u_src_col == 'VALUEUOM' and u_tgt_col == 'unit_source_value':
        return 1.00
    if u_src_col == 'ITEMID' and u_tgt_col in ['measurement_concept_id', 'observation_concept_id']:
        return 1.00

    return None

# =====================================================================
# 7. HIERARCHICAL SCHEMA MATCHER V8 (PRODUCTION GRADE)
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

        # STEP 1: Table-Level Alignment (Domain Map + SBERT Hybrid)
        table_pairs = []
        for tbl_a in tables_a:
            u_tbl_a = str(tbl_a).upper()
            target_b = MIMIC_TABLE_DOMAIN_MAP.get(u_tbl_a)
            
            if target_b and target_b in tables_b:
                table_pairs.append((tbl_a, target_b, 1.00))
            else:
                # SBERT Fallback Table Match
                sub_a = df_a[df_a['container'] == tbl_a]
                text_a = f"Table {tbl_a}. Columns: " + " ".join(sub_a['element']) + ". " + " ".join(sub_a['clean_desc'])
                
                best_match = None
                best_sim = -1.0
                for tbl_b in tables_b:
                    sub_b = df_b[df_b['container'] == tbl_b]
                    text_b = f"Table {tbl_b}. Columns: " + " ".join(sub_b['element']) + ". " + " ".join(sub_b['clean_desc'])
                    
                    vecs = self.hybrid_matcher.embedder.encode([text_a, text_b], show_progress_bar=False)
                    sim = float(cosine_similarity([vecs[0]], [vecs[1]])[0][0])
                    if sim > best_sim:
                        best_sim = sim
                        best_match = tbl_b
                        
                if best_match and best_sim >= self.min_table_sim:
                    table_pairs.append((tbl_a, best_match, round(best_sim, 4)))

        print(f"[V8 Hungarian Table Alignment] Selected {len(table_pairs)} Best Table Pairs.")

        # STEP 2: Local Column Matching inside each Table Pair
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
                    rule_score = get_canonical_rule_match(col_a['container'], col_a['element'], col_b['container'], col_b['element'])
                    if rule_score is not None:
                        sim_matrix[i, j] = rule_score
                        continue

                    # 2. Domain Safety Blocker
                    if domain_a != domain_b:
                        sim_matrix[i, j] = 0.0
                        continue

                    score = float(base_sims[i, j])

                    # Timestamp preference boost
                    if domain_a == 'TIME' and str(col_b['element']).lower().endswith('_datetime'):
                        score += 0.25

                    # FK Reference Boost
                    fk_i = col_a.get('fk_ref')
                    fk_j = col_b.get('fk_ref')
                    target_i = f"{col_a['container']}.{col_a['element']}".lower()
                    target_j = f"{col_b['container']}.{col_b['element']}".lower()

                    fk_i_match = isinstance(fk_i, str) and fk_i.lower() == target_j
                    fk_j_match = isinstance(fk_j, str) and fk_j.lower() == target_i
                    if fk_i_match or fk_j_match:
                        score += 0.15

                    sim_matrix[i, j] = min(round(score, 4), 1.0)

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
# 8. DYNAMIC VISUALIZER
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
                    
        plt.title(f"НИР3: Матрица семантического сходства полей (Топ {top_n} связей)\n(Многофакторное выравнивание v8: Domain Routing + Canonical Rules + Local Hungarian)", fontsize=10, pad=15)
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
            
        plt.title(f"НИР3: Двухколончатый граф выравнивания полей (Топ {top_n} связей)\n(Многофакторное выравнивание v8: Domain Routing + Canonical Rules + Local Hungarian)", fontsize=10, pad=15)
        plt.xlim(0.0, 1.0)
        plt.ylim(0.0, 1.0)
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"[Успешно] Граф связей сохранен по пути: {save_path}")
